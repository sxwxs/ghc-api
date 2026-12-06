"""
OpenAI-compatible API routes

Copilot requests omit the unsupported OpenAI service_tier parameter.
"""

import copy
import json
import queue
import time
import uuid
from datetime import datetime
from typing import Dict, Generator

import requests
from flask import Blueprint, Response, g, jsonify, request, stream_with_context

from ..api_helpers import (
    decisions_upstream_path,
    ensure_copilot_token,
    get_model_max_prompt_images,
    get_copilot_base_url,
    get_copilot_headers,
    is_configured_chat_completions_support_added,
    is_non_chat_model,
    supported_reasoning_efforts,
    supports_embeddings_api,
    supports_responses_api,
    systemone_upstream_path,
)
from .. import gemini_responses_bridge
from ..auth import redact_auth_headers
from ..cache import cache
from ..counters import counters
from ..config import chat_completions_model_support
from ..model_metadata import normalize_model_metadata
from ..perf_stats import is_output_event
from ..sse import OpenAIResponsesStreamHandler, RetryingResponsesResponse
from ..sse.keepalive import (
    BackgroundResult,
    KEEPALIVE,
    iter_lines_with_keepalive,
    wait_result_with_keepalive,
)
from ..state import state
from ..streaming import reconstruct_openai_response_from_chunks
from ..translator import translate_model_name
from ..utils import (
    get_client_ip,
    is_encrypted_content_error,
    is_encrypted_content_parse_error,
    log_connection_retry,
    log_error_request,
    remove_encrypted_content_items,
    trim_excess_chat_images,
    trim_excess_responses_images,
    responses_usage_counts,
)
from ..webiq import LEGACY_OPTION_MESSAGE, pop_legacy_option

openai_bp = Blueprint('openai', __name__)


def _current_user_id() -> str:
    """Read user_id from flask.g; falls back to anonymous outside a request
    context (defensive — should never happen in production)."""
    return getattr(g, "user_id", "anonymous") or "anonymous"


def _post_responses_request(headers: Dict, payload: Dict, stream: bool):
    """POST to native Responses, or through the experimental Gemini bridge."""
    if gemini_responses_bridge.applies(payload.get("model")):
        return gemini_responses_bridge.post(
            get_copilot_base_url(), headers, payload, stream, state.upstream_read_timeout,
        )
    return requests.post(
        f"{get_copilot_base_url()}/v1/responses",
        headers=headers,
        json=payload,
        stream=stream,
        timeout=state.upstream_read_timeout,
    )


def _start_responses_post(headers: Dict, payload: Dict) -> BackgroundResult:
    """Start a streaming Responses request without blocking the client route."""
    return BackgroundResult(lambda: _post_responses_request(headers, payload, True), label="responses")


def _responses_keepalive() -> str:
    # An SSE comment is protocol-neutral and ignored by Responses API clients.
    return ": keepalive\n\n"


def _wait_responses_response_with_keepalive(pending_response):
    result_iter = wait_result_with_keepalive(
        pending_response,
        state.sse_keepalive_interval,
    )
    while True:
        try:
            item = next(result_iter)
        except StopIteration as stop:
            return stop.value
        if item is KEEPALIVE:
            counters.incr("ping_sent")
            yield _responses_keepalive()


def _responses_error_event(
    message: str,
    code: str = "upstream_error",
    param=None,
    sequence_number: int = 0,
) -> str:
    """Standard Responses streaming ``error`` event, documented flat shape.

    Deliberately not ``response.failed``: ``RetryingResponsesResponse`` treats an
    early ``response.failed`` as a transient upstream failure that is safe to
    replay, so using it for permanent errors makes a downstream ghc-api replay a
    request that can never succeed (4 upstream calls for one client request).

    The flat shape is what the API reference documents; the live service sends a
    nested ``error`` object instead, which breaks SDK deserialization
    (openai/openai-dotnet#881), so it is not imitated here.

    ``sequence_number`` is 0 because this event is only ever emitted before any
    upstream SSE event has been forwarded.
    """
    event = {
        "type": "error",
        "code": code,
        "message": message,
        "param": param,
        "sequence_number": sequence_number,
    }
    return f"event: error\ndata: {json.dumps(event)}\n\n"


def _complete_responses_stream_error(
    request_id: str,
    payload: Dict,
    response_body,
    status_code: int,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    user_id: str,
) -> None:
    cache.complete_request(request_id, {
        "request_body": payload,
        "response_body": response_body,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/responses",
        "status_code": status_code,
        "request_size": request_size,
        "response_size": len(json.dumps(response_body)),
        "input_tokens": 0,
        "output_tokens": 0,
        "duration": round(time.time() - start_time, 2),
        "user_id": user_id,
    })


def _build_responses_stream_handler(
    response,
    payload: Dict,
    request_id: str,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict,
    request_headers: Dict,
    client_ip: str,
    user_id: str,
    enable_vision: bool,
    encrypted_content_retry_attempted: bool = False,
) -> OpenAIResponsesStreamHandler:
    upstream_response = response
    recover_encrypted_content = (
        state.auto_remove_encrypted_content_on_parse_error
        and not encrypted_content_retry_attempted
    )
    if state.enable_responses_early_failure_retry or recover_encrypted_content:
        def retry_streaming_response():
            ensure_copilot_token()
            retry_headers = get_copilot_headers(enable_vision)
            return _post_responses_request(retry_headers, payload, True)

        def retry_encrypted_content(error):
            nonlocal payload, encrypted_content_retry_attempted
            if encrypted_content_retry_attempted or not is_encrypted_content_error(error):
                return None
            cleaned_input, removed_count = remove_encrypted_content_items(payload.get("input"))
            if not removed_count:
                return None

            encrypted_content_retry_attempted = True
            payload = {**payload, "input": cleaned_input}
            handler.request_body_for_cache = payload
            handler.request_size = len(json.dumps(payload))
            cache.update_request_state(
                request_id, cache.STATE_SENDING,
                request_body=payload, request_size=handler.request_size,
            )
            counters.incr("mod.encrypted_content_removal")
            print(
                f"[Stream Responses] Retrying request {request_id} after removing "
                f"encrypted content from {removed_count} input items; "
                "encrypted context is lost."
            )
            return retry_streaming_response()

        upstream_response = RetryingResponsesResponse(
            response=response,
            response_factory=retry_streaming_response,
            max_retries=state.max_connection_retries if state.enable_responses_early_failure_retry else 0,
            request_id=request_id,
            error_response_factory=retry_encrypted_content if recover_encrypted_content else None,
        )

    handler = OpenAIResponsesStreamHandler(
        response=upstream_response,
        request_id=request_id,
        request_size=request_size,
        start_time=start_time,
        original_model=original_model,
        translated_model=translated_model,
        request_body_for_cache=payload,
        original_request_body=original_request_body,
        request_headers=request_headers,
        client_ip=client_ip,
        user_id=user_id,
    )
    return handler


def _stream_pending_responses_request(
    pending_response,
    payload: Dict,
    request_id: str,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict,
    request_headers: Dict,
    client_ip: str,
    user_id: str,
    enable_vision: bool,
) -> Response:
    """Keep the downstream SSE connection alive while upstream headers pend.

    ``requests.post`` normally blocks the Flask route until Copilot returns
    response headers. During that gap the downstream client receives no HTTP
    bytes and may cancel/retry the request. Commit the SSE response immediately
    with a harmless comment, then continue the upstream wait in the generator.
    """
    cache.start_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": payload,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/responses",
        "request_size": request_size,
        "user_id": user_id,
        "started_at": start_time,
    })

    def generate() -> Generator[str, None, None]:
        active_payload = payload
        active_request_size = request_size
        active_pending = pending_response
        response = None
        connection_retries = max(0, state.max_connection_retries)
        conn_attempt = 0
        encrypted_content_retry_attempted = False

        try:
            cache.update_request_state(request_id, cache.STATE_SENDING)

            # Yield before waiting for Copilot at all. This sends downstream
            # response headers immediately and closes the pre-response idle gap.
            counters.incr("ping_sent")
            yield _responses_keepalive()

            while conn_attempt <= connection_retries:
                try:
                    if active_pending is None:
                        headers = get_copilot_headers(enable_vision)
                        active_pending = _start_responses_post(headers, active_payload)
                    response = yield from _wait_responses_response_with_keepalive(active_pending)
                    active_pending = None
                except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                    active_pending = None
                    log_connection_retry(
                        request_id,
                        "/v1/responses",
                        conn_attempt,
                        connection_retries,
                        exc,
                    )
                    ensure_copilot_token()
                    if conn_attempt < connection_retries:
                        print(
                            f"[Responses API] Connection error (attempt {conn_attempt + 1}/"
                            f"{connection_retries + 1}) for request {request_id}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        conn_attempt += 1
                        time.sleep(min(2 ** (conn_attempt - 1), 8))
                        continue

                    print(
                        f"[Responses API] Connection error (final attempt) for request "
                        f"{request_id}: {type(exc).__name__}: {exc}"
                    )
                    message = (
                        f"Upstream connection error after {connection_retries + 1} "
                        f"attempts: {type(exc).__name__}"
                    )
                    body = {"error": message}
                    _complete_responses_stream_error(
                        request_id, active_payload, body, 504, active_request_size,
                        start_time, original_model, translated_model, user_id,
                    )
                    yield _responses_error_event(message, "upstream_connection_error")
                    return

                if response.ok:
                    handler = _build_responses_stream_handler(
                        response, active_payload, request_id, active_request_size,
                        start_time, original_model, translated_model,
                        original_request_body, request_headers, client_ip, user_id,
                        enable_vision,
                        encrypted_content_retry_attempted=encrypted_content_retry_attempted,
                    )
                    response = None  # ownership transferred to the stream handler
                    handler._cache_seeded = True
                    yield from handler._generate()
                    return

                response_text = response.text
                response.close()
                log_error_request(
                    "/v1/responses", active_payload, response_text,
                    response.status_code, client_ip,
                )
                if (
                    state.auto_remove_encrypted_content_on_parse_error
                    and not encrypted_content_retry_attempted
                    and is_encrypted_content_parse_error(response.status_code, response_text)
                ):
                    encrypted_content_retry_attempted = True
                    request_input = active_payload.get("input")
                    if isinstance(request_input, list):
                        cleaned_input, removed_count = remove_encrypted_content_items(request_input)
                        if removed_count > 0:
                            counters.incr("mod.encrypted_content_removal")
                            active_payload = dict(active_payload)
                            active_payload["input"] = cleaned_input
                            active_request_size = len(json.dumps(active_payload))
                            cache.update_request_state(
                                request_id,
                                cache.STATE_SENDING,
                                request_body=active_payload,
                                request_size=active_request_size,
                            )
                            response = None
                            active_pending = None
                            continue

                try:
                    response_body = response.json()
                except Exception:
                    response_body = response_text
                message = response_text or f"Upstream returned HTTP {response.status_code}"
                _complete_responses_stream_error(
                    request_id, active_payload, response_body, response.status_code,
                    active_request_size, start_time, original_model, translated_model,
                    user_id,
                )
                yield _responses_error_event(message)
                return

        except GeneratorExit:
            cache.cancel_request(request_id)
            return
        except Exception as exc:
            print(
                f"[Responses API] Error while waiting for upstream stream for request "
                f"{request_id}: {type(exc).__name__}: {exc}"
            )
            body = {"error": str(exc)}
            _complete_responses_stream_error(
                request_id, active_payload, body, 500, active_request_size,
                start_time, original_model, translated_model, user_id,
            )
            try:
                yield _responses_error_event(str(exc), "proxy_error")
            except GeneratorExit:
                cache.cancel_request(request_id)
                return
        finally:
            if active_pending is not None:
                active_pending.cancel()
            if response is not None:
                response.close()

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _is_gpt_model(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.lower().startswith("gpt-")


def _model_supported_endpoints(model_id: str) -> list:
    if not state.models or not state.models.get("data"):
        return []
    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if not model:
        return []
    endpoints = model.get("supported_endpoints", [])
    return endpoints if isinstance(endpoints, list) else []


def _has_native_chat_completions_endpoint(model_id: str) -> bool:
    endpoints = _model_supported_endpoints(model_id)
    if "/chat/completions" in endpoints:
        return True
    return (
        "/v1/chat/completions" in endpoints
        and not is_configured_chat_completions_support_added(state.models, model_id)
    )


def _should_route_chat_completions_via_responses(model_id: str) -> bool:
    """Use Responses API as a compatibility backend for configured models.

    Copilot metadata uses /responses for newer models and /chat/completions for
    older native chat models. The local endpoint remains /v1/chat/completions.
    """
    if not chat_completions_model_support.matches(model_id):
        return False
    if not supports_responses_api(model_id):
        return False
    return not _has_native_chat_completions_endpoint(model_id)


def _message_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in ("text", "input_text", "output_text"):
                parts.append(part.get("text", ""))
            elif part_type == "image_url":
                image_url = part.get("image_url", {})
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if url:
                    parts.append(f"[image: {url}]")
        return "\n".join(part for part in parts if part)
    return str(content)


def _chat_content_to_responses_content(content, role: str = "user"):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts = []
    text_parts = []
    has_structured_part = False
    for part in content:
        if not isinstance(part, dict):
            continue

        part_type = part.get("type")
        if part_type in ("text", "input_text", "output_text"):
            text = part.get("text", "")
            if text:
                text_parts.append(text)
                parts.append({
                    "type": "output_text" if role == "assistant" else "input_text",
                    "text": text,
                })
        elif part_type == "image_url":
            image_url = part.get("image_url", {})
            if isinstance(image_url, dict):
                url = image_url.get("url")
                detail = image_url.get("detail")
            else:
                url = image_url
                detail = None
            if url:
                image_part = {
                    "type": "input_image",
                    "image_url": url,
                }
                if detail:
                    image_part["detail"] = detail
                parts.append(image_part)
                has_structured_part = True
        elif part_type == "input_image":
            parts.append(part)
            has_structured_part = True

    if has_structured_part:
        return parts
    return "\n".join(text_parts)


def _tool_arguments_to_string(arguments) -> str:
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments)
    except Exception:
        return str(arguments)


def _chat_tool_call_to_responses_item(tool_call: Dict) -> Dict | None:
    if not isinstance(tool_call, dict):
        return None
    if tool_call.get("type") != "function":
        return None

    function = tool_call.get("function")
    if not isinstance(function, dict) or not function.get("name"):
        return None

    return {
        "type": "function_call",
        "call_id": tool_call.get("id") or f"call_{uuid.uuid4().hex}",
        "name": function.get("name", ""),
        "arguments": _tool_arguments_to_string(function.get("arguments", "")),
    }


def _model_reasoning_effort(model_id: str, effort):
    """Use low for models that cannot turn reasoning off."""
    if effort == "none":
        supported = supported_reasoning_efforts(model_id)
        if "none" not in supported and "low" in supported:
            return "low"
    return effort


def _chat_completions_to_responses_payload(payload: Dict) -> Dict:
    responses_payload = {
        "model": payload.get("model"),
        "input": [],
        "stream": bool(payload.get("stream")),
    }

    instructions = []
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            continue

        role = message.get("role", "user")
        content = message.get("content")
        if role in ("system", "developer"):
            text = _message_text(content)
            if text:
                instructions.append(text)
            continue

        if role in ("tool", "function"):
            call_id = message.get("tool_call_id") or message.get("call_id") or message.get("name")
            if call_id:
                responses_payload["input"].append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _message_text(content),
                })
            continue

        if role == "assistant":
            assistant_content = _chat_content_to_responses_content(content, role="assistant")
            if assistant_content:
                responses_payload["input"].append({
                    "role": "assistant",
                    "content": assistant_content,
                })
            for tool_call in message.get("tool_calls", []) or []:
                responses_item = _chat_tool_call_to_responses_item(tool_call)
                if responses_item:
                    responses_payload["input"].append(responses_item)
            continue

        if role not in ("user",):
            role = "user"

        responses_content = _chat_content_to_responses_content(content, role=role)

        responses_payload["input"].append({
            "role": role,
            "content": responses_content,
        })

    if instructions:
        responses_payload["instructions"] = "\n\n".join(instructions)

    field_map = {
        "temperature": "temperature",
        "top_p": "top_p",
        "parallel_tool_calls": "parallel_tool_calls",
        "reasoning": "reasoning",
    }
    for source, target in field_map.items():
        if source in payload:
            responses_payload[target] = payload[source]

    reasoning = responses_payload.get("reasoning", {})
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort", payload.get("reasoning_effort"))
        if effort is not None:
            responses_payload["reasoning"] = {
                **reasoning, "effort": _model_reasoning_effort(responses_payload["model"], effort),
            }

    if payload.get("max_completion_tokens") is not None:
        responses_payload["max_output_tokens"] = payload["max_completion_tokens"]
    elif payload.get("max_tokens") is not None:
        responses_payload["max_output_tokens"] = payload["max_tokens"]

    # Copilot rejects output limits below 16 for Astra on the Responses endpoint.
    limit = responses_payload.get("max_output_tokens")
    if responses_payload["model"] == "gpt-6.2-astra" and type(limit) is int and 0 < limit < 16:
        responses_payload["max_output_tokens"] = 16

    if payload.get("stop") is not None:
        responses_payload["stop"] = payload["stop"]

    if payload.get("tools") is not None:
        responses_payload["tools"] = _chat_tools_to_responses_tools(payload["tools"])

    if payload.get("tool_choice") is not None:
        responses_payload["tool_choice"] = _chat_tool_choice_to_responses_tool_choice(payload["tool_choice"])

    return responses_payload


def _chat_tools_to_responses_tools(tools) -> list:
    if not isinstance(tools, list):
        return []

    translated_tools = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue

        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            function = tool["function"]
            if function.get("name"):
                translated_tools.append({
                    "type": "function",
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                })
        else:
            translated_tools.append(tool)

    return translated_tools


def _chat_tool_choice_to_responses_tool_choice(tool_choice):
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        if isinstance(function, dict) and function.get("name"):
            return {"type": "function", "name": function["name"]}
    return tool_choice


def _extract_responses_text(response_body: Dict) -> str:
    output_text = response_body.get("output_text")
    if isinstance(output_text, str):
        return output_text

    parts = []
    for item in response_body.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("output_text", "text"):
                parts.append(block.get("text", ""))
    return "".join(parts)


def _responses_usage_to_chat_usage(usage: Dict) -> Dict:
    input_tokens = usage.get("input_tokens", 0) if isinstance(usage, dict) else 0
    output_tokens = usage.get("output_tokens", 0) if isinstance(usage, dict) else 0
    result = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens", input_tokens + output_tokens) if isinstance(usage, dict) else input_tokens + output_tokens,
    }
    if isinstance(usage, dict) and usage.get("input_tokens_details"):
        result["prompt_tokens_details"] = usage["input_tokens_details"]
    return result


def _responses_to_chat_completion(response_body: Dict, original_model: str) -> Dict:
    usage = response_body.get("usage", {}) if isinstance(response_body, dict) else {}
    content = _extract_responses_text(response_body) if isinstance(response_body, dict) else ""
    tool_calls = _extract_responses_tool_calls(response_body) if isinstance(response_body, dict) else []
    message = {
        "role": "assistant",
        "content": content if content or not tool_calls else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": response_body.get("id", str(uuid.uuid4())) if isinstance(response_body, dict) else str(uuid.uuid4()),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": original_model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": _responses_usage_to_chat_usage(usage),
    }


def _extract_responses_tool_calls(response_body: Dict) -> list:
    tool_calls = []
    for item in response_body.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        tool_calls.append({
            "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {
                "name": item.get("name", ""),
                "arguments": item.get("arguments", ""),
            },
        })
    return tool_calls


def _chat_completion_chunk(chunk_id: str, model: str, delta: Dict = None,
                           finish_reason: str = None, usage: Dict = None) -> Dict:
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta or {},
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _normalize_stream_tool_calls(chunk: Dict, tool_index_map: Dict[int, int]) -> Dict:
    """Normalize native Copilot chat tool-call chunks to OpenAI client expectations."""
    for choice in chunk.get("choices", []) or []:
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue

        tool_calls = delta.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue

        if "content" not in delta:
            delta["content"] = None

        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue

            upstream_index = tool_call.get("index", 0)
            if not isinstance(upstream_index, int):
                upstream_index = 0
            if upstream_index not in tool_index_map:
                tool_index_map[upstream_index] = len(tool_index_map)
            tool_call["index"] = tool_index_map[upstream_index]

            function = tool_call.get("function")
            if isinstance(function, dict) and "name" in function and "arguments" not in function:
                function["arguments"] = ""

    return chunk


def stream_chat_completions_via_responses(response: requests.Response, request_id: str,
                                          request_body: str, request_size: int, start_time: float,
                                          original_model: str, translated_model: str, chat_payload: Dict,
                                          responses_payload: Dict, original_request_body: Dict = None,
                                          request_headers: Dict = None, client_ip: str = None,
                                          user_id: str = "anonymous") -> Response:
    """Translate a streaming Responses API result back to Chat Completions SSE."""
    cache.start_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": chat_payload,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/chat/completions",
        "request_size": request_size,
        "user_id": user_id,
        "started_at": start_time,
    })

    def generate() -> Generator[str, None, None]:
        response_chunks = []
        accumulated_text = []
        response_data = {}
        total_input_tokens = 0
        total_output_tokens = 0
        total_cache_creation_input_tokens = 0
        total_cache_read_input_tokens = 0
        status_code = response.status_code
        error_occurred = False
        output_started = False
        chunk_id = f"chatcmpl-{request_id}"
        tool_index_by_output_index = {}
        saw_tool_call = False
        role_sent = False

        try:
            cache.update_request_state(request_id, cache.STATE_SENDING)

            if not response.ok:
                error_occurred = True
                error_text = response.text
                if error_text:
                    try:
                        response_data = response.json()
                    except Exception:
                        response_data = {"error": error_text}
            else:
                for line in iter_lines_with_keepalive(response, state.sse_keepalive_interval):
                    if line is KEEPALIVE:
                        counters.incr("ping_sent")
                        yield ": keepalive\n\n"
                        continue

                    if not line:
                        continue

                    line = line.decode("utf-8")
                    if not line.startswith("data: "):
                        continue

                    data = line[6:].strip()
                    if data == "[DONE]":
                        continue

                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if not output_started and is_output_event(event):
                        output_started = True
                        cache.update_request_state(request_id, cache.STATE_RECEIVING)

                    event_type = event.get("type", "")
                    if "ping" in event_type:
                        counters.incr("ping_received")
                    if event_type == "response.output_text.delta":
                        text_delta = event.get("delta", "")
                        if text_delta:
                            if not role_sent:
                                role_chunk = _chat_completion_chunk(
                                    chunk_id,
                                    original_model,
                                    delta={"content": None, "role": "assistant"},
                                )
                                response_chunks.append(role_chunk)
                                role_sent = True
                                yield f"data: {json.dumps(role_chunk)}\n\n"
                            accumulated_text.append(text_delta)
                            chunk = _chat_completion_chunk(chunk_id, original_model, delta={"content": text_delta})
                            response_chunks.append(chunk)
                            yield f"data: {json.dumps(chunk)}\n\n"
                    elif event_type == "response.output_item.added":
                        item = event.get("item", {}) or {}
                        if item.get("type") == "function_call":
                            output_index = event.get("output_index", len(tool_index_by_output_index))
                            tool_index = len(tool_index_by_output_index)
                            tool_index_by_output_index[output_index] = tool_index
                            saw_tool_call = True
                            tool_delta = {
                                "content": None,
                                "tool_calls": [{
                                    "index": tool_index,
                                    "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}",
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name", ""),
                                        "arguments": "",
                                    },
                                }]
                            }
                            if not role_sent:
                                tool_delta["role"] = "assistant"
                                role_sent = True
                            chunk = _chat_completion_chunk(
                                chunk_id,
                                original_model,
                                delta=tool_delta,
                            )
                            response_chunks.append(chunk)
                            yield f"data: {json.dumps(chunk)}\n\n"
                    elif event_type == "response.function_call_arguments.delta":
                        output_index = event.get("output_index")
                        if output_index in tool_index_by_output_index:
                            chunk = _chat_completion_chunk(
                                chunk_id,
                                original_model,
                                delta={
                                    "content": None,
                                    "tool_calls": [{
                                        "index": tool_index_by_output_index[output_index],
                                        "function": {
                                            "arguments": event.get("delta", ""),
                                        },
                                    }]
                                },
                            )
                            response_chunks.append(chunk)
                            yield f"data: {json.dumps(chunk)}\n\n"
                    elif event_type == "response.completed":
                        response_data = event.get("response", {}) or {}
                        usage = response_data.get("usage", {})
                        chat_usage = _responses_usage_to_chat_usage(usage)
                        counts = responses_usage_counts(usage)
                        total_input_tokens = counts["input_tokens"]
                        total_output_tokens = counts["output_tokens"]
                        total_cache_creation_input_tokens = counts["cache_creation_input_tokens"]
                        total_cache_read_input_tokens = counts["cache_read_input_tokens"]
                        if not role_sent:
                            role_chunk = _chat_completion_chunk(
                                chunk_id,
                                original_model,
                                delta={"content": None, "role": "assistant"},
                            )
                            response_chunks.append(role_chunk)
                            role_sent = True
                            yield f"data: {json.dumps(role_chunk)}\n\n"
                        finish_chunk = _chat_completion_chunk(
                            chunk_id,
                            original_model,
                            delta={"content": None},
                            finish_reason="tool_calls" if saw_tool_call else "stop",
                            usage=chat_usage,
                        )
                        response_chunks.append(finish_chunk)
                        yield f"data: {json.dumps(finish_chunk)}\n\n"
                    elif event_type == "response.failed":
                        error_occurred = True
                        status_code = 500
                        response_data = event.get("response", {}) or event
                        error_payload = response_data.get("error") if isinstance(response_data, dict) else None
                        if not error_payload:
                            error_payload = {"message": "Responses API stream failed"}
                        yield f"data: {json.dumps({'error': error_payload})}\n\n"
                        break

                if not error_occurred:
                    yield "data: [DONE]\n\n"

        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            error_occurred = True
            status_code = 504
            response_data = {"error": f"Upstream connection error: {type(e).__name__}"}
            print(f"[Stream Chat via Responses] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
        except GeneratorExit:
            # Client disconnected: fall through and record what we have.
            error_occurred = True
            status_code = 499
        except Exception as e:
            error_occurred = True
            status_code = 500
            response_data = {"error": str(e)}
            print(f"[Stream Chat via Responses] Error for request {request_id}: {type(e).__name__}: {e}")
            try:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            except GeneratorExit:
                status_code = 499

        duration = round(time.time() - start_time, 2)
        if not response_data and accumulated_text:
            response_data = _responses_to_chat_completion({
                "id": chunk_id,
                "output_text": "".join(accumulated_text),
                "usage": {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                },
            }, original_model)
        elif response_data and not error_occurred and response_data.get("object") != "chat.completion":
            response_data = _responses_to_chat_completion(response_data, original_model)
        elif error_occurred and not response_data:
            response_data = {"error": "Stream interrupted"}

        cache.complete_request(request_id, {
            "request_body": chat_payload,
            "response_body": response_data,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": status_code,
            "request_size": request_size,
            "response_size": sum(len(json.dumps(c)) for c in response_chunks),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "cache_creation_input_tokens": total_cache_creation_input_tokens,
            "cache_read_input_tokens": total_cache_read_input_tokens,
            "duration": duration,
            "user_id": user_id,
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def chat_completions_via_responses(payload: Dict, headers: Dict, request_id: str,
                                   request_body: str, request_size: int, start_time: float,
                                   original_model: str, translated_model: str,
                                   original_request_body: Dict = None,
                                   request_headers: Dict = None,
                                   client_ip: str = None,
                                   user_id: str = "anonymous") -> Response:
    """Handle Chat Completions compatibility through Copilot's Responses API."""
    responses_payload = _chat_completions_to_responses_payload(payload)
    if payload.get("stream"):
        responses_payload["stream"] = True

    _normalize_responses_tool_descriptions(responses_payload)
    _filter_responses_web_search_tools(responses_payload, translated_model, request_id)

    connection_retries = state.max_connection_retries
    last_connection_error = None
    for conn_attempt in range(connection_retries + 1):
        try:
            response = requests.post(
                f"{get_copilot_base_url()}/v1/responses",
                headers=headers,
                json=responses_payload,
                stream=bool(payload.get("stream")),
                timeout=state.upstream_read_timeout,
            )
            last_connection_error = None
            break
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            last_connection_error = e
            log_connection_retry(request_id, "/v1/chat/completions (responses compat)", conn_attempt, connection_retries, e)
            ensure_copilot_token()
            if conn_attempt < connection_retries:
                print(f"[OpenAI Compat] Connection error (attempt {conn_attempt + 1}/{connection_retries + 1}) for request {request_id}: {type(e).__name__}: {e}")
                time.sleep(min(2 ** conn_attempt, 8))
                continue
            print(f"[OpenAI Compat] Connection error (final attempt) for request {request_id}: {type(e).__name__}: {e}")

    if last_connection_error is not None:
        return jsonify({"error": f"Upstream connection error after {connection_retries + 1} attempts: {type(last_connection_error).__name__}"}), 504

    if payload.get("stream"):
        if not response.ok:
            duration = round(time.time() - start_time, 2)
            response_size = len(response.text)
            log_error_request("/v1/chat/completions", responses_payload, response.text, response.status_code, client_ip)
            try:
                result = response.json()
            except Exception:
                result = response.text
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": result,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/chat/completions",
                "status_code": response.status_code,
                "request_size": request_size,
                "response_size": response_size,
                "input_tokens": 0,
                "output_tokens": 0,
                "duration": duration,
                "user_id": user_id,
            })
            return Response(response.text, status=response.status_code, mimetype="application/json")

        return stream_chat_completions_via_responses(
            response, request_id, request_body, request_size, start_time,
            original_model, translated_model, payload, responses_payload,
            original_request_body, request_headers, client_ip, user_id,
        )

    duration = round(time.time() - start_time, 2)
    response_size = len(response.text)
    if response.ok:
        responses_body = response.json()
        result = _responses_to_chat_completion(responses_body, original_model)
        usage_counts = responses_usage_counts(
            responses_body.get("usage") if isinstance(responses_body, dict) else None
        )
        cache.add_request(request_id, {
            "request_headers": request_headers,
            "client_ip": client_ip,
            "original_request_body": original_request_body,
            "request_body": payload,
            "response_body": result,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": response.status_code,
            "request_size": request_size,
            "response_size": len(json.dumps(result)),
            **usage_counts,
            "duration": duration,
            "user_id": user_id,
        })
        return jsonify(result)

    log_error_request("/v1/chat/completions", responses_payload, response.text, response.status_code, client_ip)
    try:
        result = response.json()
    except Exception:
        result = response.text
    cache.add_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": payload,
        "response_body": result,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/chat/completions",
        "status_code": response.status_code,
        "request_size": request_size,
        "response_size": response_size,
        "input_tokens": 0,
        "output_tokens": 0,
        "duration": duration,
        "user_id": user_id,
    })
    return Response(response.text, status=response.status_code, mimetype="application/json")


def _filter_responses_web_search_tools(payload: Dict, model_id: str, request_id: str) -> None:
    """Remove unsupported Responses tools before forwarding to Copilot."""
    is_gpt_model = _is_gpt_model(model_id)

    tools = payload.get("tools")
    if not isinstance(tools, list):
        return

    filtered_tools = []
    removed_counts = {}
    for tool in tools:
        tool_type = tool.get("type") if isinstance(tool, dict) else None
        if tool_type == "image_generation" or (tool_type == "web_search" and not is_gpt_model):
            removed_counts[tool_type] = removed_counts.get(tool_type, 0) + 1
            continue
        filtered_tools.append(tool)

    if removed_counts:
        payload["tools"] = filtered_tools
        removed_tools = ", ".join(f"{count} '{tool_type}'" for tool_type, count in sorted(removed_counts.items()))
        print(f"Removed unsupported tool(s) {removed_tools} from payload for request {request_id}")


def _normalize_responses_tool_descriptions(payload: Dict) -> int:
    """Replace blank descriptions in Responses API tool declarations.

    Codex can include incremental ``additional_tools`` input items whose
    namespace description is an empty string.  The Copilot Responses endpoint
    rejects an explicitly empty description, including in historical input
    items, so give only those blank fields a small, deterministic fallback.
    Descriptions that are absent or already contain text are left untouched.
    """
    normalized_count = 0

    def normalize_tools(tools) -> None:
        nonlocal normalized_count
        if not isinstance(tools, list):
            return

        for tool in tools:
            if not isinstance(tool, dict):
                continue

            description = tool.get("description")
            if isinstance(description, str) and not description.strip():
                name = tool.get("name")
                if not isinstance(name, str) or not name.strip():
                    name = "unnamed"
                if tool.get("type") == "namespace":
                    tool["description"] = f"Tools in the {name} namespace."
                else:
                    tool["description"] = f"Tool: {name}."
                normalized_count += 1

            normalize_tools(tool.get("tools"))

    normalize_tools(payload.get("tools"))
    input_items = payload.get("input")
    if isinstance(input_items, list):
        for item in input_items:
            if isinstance(item, dict):
                normalize_tools(item.get("tools"))

    return normalized_count


def _public_model_data(model: Dict) -> Dict:
    return {
        "id": model["id"],
        "object": "model",
        "type": "model",
        "created": 0,
        "created_at": datetime.utcfromtimestamp(0).isoformat() + "Z",
        "owned_by": model.get("vendor", "unknown"),
        "display_name": model.get("name", model["id"]),
        **normalize_model_metadata(model),
    }


def _load_model_catalog():
    """Use the cached catalog; only contact Copilot when it has not loaded."""
    from ..api_helpers import fetch_models

    if state.models is None and not fetch_models():
        raise RuntimeError("Failed to fetch models from the Copilot API")
    if not isinstance(state.models, dict) or not isinstance(state.models.get("data"), list):
        raise RuntimeError("Invalid model catalog from the Copilot API")
    return state.models["data"]


def _model_catalog_error(error):
    return jsonify({"error": {
        "message": str(error),
        "type": "upstream_error",
        "code": "model_catalog_unavailable",
    }}), 502


@openai_bp.route("/v1/models", methods=["GET"])
@openai_bp.route("/models", methods=["GET"])
def list_models():
    """List available models with limits and capabilities."""
    try:
        return jsonify({
            "object": "list",
            "data": [_public_model_data(model) for model in _load_model_catalog()],
            "has_more": False,
        })
    except Exception as e:
        return _model_catalog_error(e)


@openai_bp.route("/v1/models/<path:model_id>", methods=["GET"])
@openai_bp.route("/models/<path:model_id>", methods=["GET"])
def retrieve_model(model_id: str):
    """Return the same public metadata as the list for an exact model id."""
    try:
        model = next((model for model in _load_model_catalog() if model.get("id") == model_id), None)
        if model is None:
            return jsonify({"error": {
                "message": f"Model '{model_id}' not found.",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }}), 404
        return jsonify(_public_model_data(model))
    except Exception as e:
        return _model_catalog_error(e)


@openai_bp.route("/v1/models/full/", methods=["GET"], strict_slashes=False)
@openai_bp.route("/models/full/", methods=["GET"], strict_slashes=False)
def list_models_full():
    try:
        _load_model_catalog()
        return jsonify(state.models)
    except Exception as e:
        return _model_catalog_error(e)


@openai_bp.route("/v1/models/full/refresh", methods=["POST"])
@openai_bp.route("/models/full/refresh", methods=["POST"])
def refresh_models_full():
    """Refresh the in-memory model cache and return the updated full listing."""
    from ..api_helpers import fetch_models

    try:
        if not fetch_models():
            return jsonify({"error": "Failed to fetch models from the Copilot API"}), 502
        return jsonify(state.models)
    except Exception as e:
        return jsonify({"error": str(e)}), 502

@openai_bp.route("/v1/embeddings", methods=["POST"])
@openai_bp.route("/embeddings", methods=["POST"])
def embeddings():
    """Handle OpenAI-compatible embeddings via Copilot's /embeddings API."""
    try:
        start_time = time.time()
        ensure_copilot_token()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({
                "error": {
                    "message": "Request body must be a JSON object.",
                    "type": "invalid_request_error",
                    "code": "invalid_json",
                }
            }), 400

        original_request_body = copy.deepcopy(payload)
        request_id = str(uuid.uuid4())
        request_headers = redact_auth_headers(dict(request.headers))
        client_ip = get_client_ip(request)
        user_id = _current_user_id()

        original_model = payload.get("model")
        if not isinstance(original_model, str) or not original_model:
            return jsonify({
                "error": {
                    "message": "The 'model' field is required.",
                    "type": "invalid_request_error",
                    "code": "missing_model",
                    "param": "model",
                }
            }), 400

        translated_model = translate_model_name(original_model)
        if not supports_embeddings_api(translated_model):
            return jsonify({
                "error": {
                    "message": f"Model '{original_model}' does not support embeddings.",
                    "type": "invalid_request_error",
                    "code": "unsupported_model",
                    "param": "model",
                }
            }), 400

        input_value = payload.get("input")
        if isinstance(input_value, str):
            if not input_value:
                return jsonify({
                    "error": {
                        "message": "The 'input' field must not be empty.",
                        "type": "invalid_request_error",
                        "code": "invalid_input",
                        "param": "input",
                    }
                }), 400
            normalized_input = [input_value]
        elif isinstance(input_value, list) and input_value:
            # OpenAI also permits one pre-tokenized input as a flat integer
            # array. Preserve that meaning while satisfying Copilot's batch-only
            # request shape.
            normalized_input = [input_value] if all(isinstance(item, int) for item in input_value) else input_value
        else:
            return jsonify({
                "error": {
                    "message": "The 'input' field must be a non-empty string or array.",
                    "type": "invalid_request_error",
                    "code": "invalid_input",
                    "param": "input",
                }
            }), 400

        upstream_payload = dict(payload)
        upstream_payload["model"] = translated_model
        upstream_payload["input"] = normalized_input
        request_size = len(json.dumps(upstream_payload))
        headers = get_copilot_headers()
        headers["X-Initiator"] = "user"

        connection_retries = state.max_connection_retries
        last_connection_error = None
        for conn_attempt in range(connection_retries + 1):
            try:
                response = requests.post(
                    f"{get_copilot_base_url()}/embeddings",
                    headers=headers,
                    json=upstream_payload,
                    timeout=state.upstream_read_timeout,
                )
                last_connection_error = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                last_connection_error = exc
                log_connection_retry(request_id, "/v1/embeddings", conn_attempt, connection_retries, exc)
                ensure_copilot_token()
                if conn_attempt < connection_retries:
                    time.sleep(min(2 ** conn_attempt, 8))

        if last_connection_error is not None:
            return jsonify({
                "error": f"Upstream connection error after {connection_retries + 1} attempts: "
                         f"{type(last_connection_error).__name__}"
            }), 504

        duration = round(time.time() - start_time, 2)
        response_size = len(response.content)
        result_is_json = True
        try:
            result = response.json()
        except ValueError:
            result_is_json = False
            result = response.text

        if response.ok and isinstance(result, dict):
            # Copilot currently omits fields that OpenAI clients commonly expect.
            result.setdefault("object", "list")
            result.setdefault("model", original_model)
            for item in result.get("data", []):
                if isinstance(item, dict):
                    item.setdefault("object", "embedding")

        usage = result.get("usage", {}) if isinstance(result, dict) else {}
        cache.add_request(request_id, {
            "request_headers": request_headers,
            "client_ip": client_ip,
            "original_request_body": original_request_body,
            "request_body": upstream_payload,
            "response_body": result,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/embeddings",
            "status_code": response.status_code,
            "request_size": request_size,
            "response_size": response_size,
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": 0,
            "duration": duration,
            "user_id": user_id,
        })

        if response.ok and result_is_json:
            return jsonify(result)

        upstream_content_type = response.headers.get("Content-Type", "application/json")
        if response.ok:
            return Response(response.content, status=response.status_code, content_type=upstream_content_type)

        log_error_request("/v1/embeddings", upstream_payload, response.text, response.status_code, client_ip)
        return Response(response.content, status=response.status_code, content_type=upstream_content_type)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


def _invalid_request(message: str, code: str, param: str = None, status: int = 400):
    error = {"message": message, "type": "invalid_request_error", "code": code}
    if param:
        error["param"] = param
    return jsonify({"error": error}), status


# Copilot serves two decision APIs whose request schemas differ, so each local
# route forwards only to models that advertise its own upstream API.
_DECISION_APIS = {
    "systemone": ("/v1/systemone", systemone_upstream_path, "System One decision API"),
    "decisions": ("/v1/decisions", decisions_upstream_path, "OpenAI Decisions API"),
}


@openai_bp.route("/v1/systemone", methods=["POST"])
@openai_bp.route("/systemone", methods=["POST"])
def systemone():
    """System One decision API passthrough to Copilot (Microsoft-Decision-1)."""
    return _decision_passthrough("systemone")


@openai_bp.route("/v1/decisions", methods=["POST"])
@openai_bp.route("/decisions", methods=["POST"])
def decisions():
    """OpenAI Decisions API passthrough to Copilot (GPT-6 Luna Decisions)."""
    return _decision_passthrough("decisions")


def _decision_passthrough(api: str):
    """Forward a decision request to the Copilot API serving the model.

    Decision models score a closed set of options and return calibrated
    probabilities. The body is forwarded unchanged apart from model-name
    translation; question/answer shapes are not inspected so upstream
    validation errors reach the client as-is.
    """
    endpoint_label, resolve_upstream_path, api_label = _DECISION_APIS[api]
    try:
        start_time = time.time()
        ensure_copilot_token()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _invalid_request("Request body must be a JSON object.", "invalid_json")

        original_request_body = copy.deepcopy(payload)
        request_id = str(uuid.uuid4())
        request_headers = redact_auth_headers(dict(request.headers))
        client_ip = get_client_ip(request)
        user_id = _current_user_id()

        original_model = payload.get("model")
        if not isinstance(original_model, str) or not original_model:
            return _invalid_request("The 'model' field is required.", "missing_model", "model")

        if payload.get("stream"):
            # The decision API only answers with a single JSON body.
            return _invalid_request(
                "This API does not support streaming responses.", "unsupported_stream", "stream"
            )

        translated_model = translate_model_name(original_model)
        if not state.models:
            from ..api_helpers import fetch_models
            fetch_models()
        upstream_path = resolve_upstream_path(translated_model)
        if upstream_path is None:
            message = f"Model '{original_model}' does not support the {api_label}."
            for other_label, other_resolver, other_api_label in _DECISION_APIS.values():
                if other_label != endpoint_label and other_resolver(translated_model):
                    message = (f"Model '{original_model}' uses the {other_api_label}; "
                               f"send the request to {other_label}.")
            return _invalid_request(message, "unsupported_model", "model")

        upstream_payload = dict(payload)
        upstream_payload["model"] = translated_model
        request_size = len(json.dumps(upstream_payload))
        headers = get_copilot_headers()
        headers["X-Initiator"] = "user"

        connection_retries = state.max_connection_retries
        last_connection_error = None
        for conn_attempt in range(connection_retries + 1):
            try:
                response = requests.post(
                    f"{get_copilot_base_url()}{upstream_path}",
                    headers=headers,
                    json=upstream_payload,
                    timeout=state.upstream_read_timeout,
                )
                last_connection_error = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                last_connection_error = exc
                log_connection_retry(request_id, endpoint_label, conn_attempt, connection_retries, exc)
                ensure_copilot_token()
                if conn_attempt < connection_retries:
                    time.sleep(min(2 ** conn_attempt, 8))

        if last_connection_error is not None:
            return jsonify({
                "error": f"Upstream connection error after {connection_retries + 1} attempts: "
                         f"{type(last_connection_error).__name__}"
            }), 504

        duration = round(time.time() - start_time, 2)
        response_size = len(response.content)
        try:
            result = response.json()
        except ValueError:
            result = response.text

        # System One reports flat token counts; the Decisions API uses the
        # Responses usage shape, including cached and cache-write tokens.
        usage_counts = responses_usage_counts(result.get("usage") if isinstance(result, dict) else None)
        cache.add_request(request_id, {
            "request_headers": request_headers,
            "client_ip": client_ip,
            "original_request_body": original_request_body,
            "request_body": upstream_payload,
            "response_body": result,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": endpoint_label,
            "status_code": response.status_code,
            "request_size": request_size,
            "response_size": response_size,
            **usage_counts,
            "duration": duration,
            "user_id": user_id,
        })

        if not response.ok:
            log_error_request(endpoint_label, upstream_payload, response.text, response.status_code, client_ip)
        # Return the upstream body byte-for-byte so probabilities and
        # validation errors are not re-serialized.
        return Response(
            response.content,
            status=response.status_code,
            content_type=response.headers.get("Content-Type", "application/json"),
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@openai_bp.route("/v1/chat/completions", methods=["POST"])
@openai_bp.route("/chat/completions", methods=["POST"])
def chat_completions():
    """Handle chat completions (OpenAI format)"""
    try:
        start_time = time.time()
        payload = request.get_json()
        original_request_body = copy.deepcopy(payload)
        payload.pop("service_tier", None)
        request_id = str(uuid.uuid4())

        # Capture incoming request headers (auth values redacted before caching).
        request_headers = redact_auth_headers(dict(request.headers))
        client_ip = get_client_ip(request)
        user_id = _current_user_id()

        # Get the original and translated model names
        original_model = payload.get("model", "unknown")
        translated_model = translate_model_name(original_model)

        # Update payload with translated model if different
        if translated_model != original_model:
            payload = dict(payload)
            payload["model"] = translated_model

        if is_non_chat_model(translated_model):
            return _invalid_request(
                f"Model '{original_model}' is not a chat model. Use its advertised endpoints.",
                "unsupported_model", "model",
            )

        # Web IQ is no longer applied inside the proxy path. Strip the retired
        # option so it can never reach Copilot as an unknown parameter, and
        # tell callers that still send it where the feature moved.
        if pop_legacy_option(payload):
            return jsonify({"error": {
                "message": LEGACY_OPTION_MESSAGE,
                "type": "invalid_request_error",
                "code": "webiq_search_options_removed",
            }}), 400

        if getattr(state, "auto_trim_excess_prompt_images", False):
            max_prompt_images = get_model_max_prompt_images(translated_model)
            if max_prompt_images is not None:
                payload, trimmed_images = trim_excess_chat_images(payload, max_prompt_images)
                if trimmed_images > 0:
                    counters.incr("mod.excess_prompt_images_trimmed", trimmed_images)
                    print(
                        f"[OpenAI API] Trimmed {trimmed_images} oldest image(s) for model "
                        f"{translated_model} (limit: {max_prompt_images}) on request {request_id}"
                    )

        # Check for vision content
        enable_vision = False
        for msg in payload.get("messages", []):
            content = msg.get("content")
            if isinstance(content, list):
                if any(p.get("type") == "image_url" for p in content):
                    enable_vision = True
                    break

        # Detect agent vs user call
        is_agent_call = any(
            msg.get("role") in ("assistant", "tool")
            for msg in payload.get("messages", [])
        )

        via_responses = _should_route_chat_completions_via_responses(translated_model)
        if not via_responses and "reasoning_effort" in payload:
            payload["reasoning_effort"] = _model_reasoning_effort(translated_model, payload["reasoning_effort"])

        request_body = _compact_json_dumps(payload)
        request_size = len(request_body.encode("utf-8"))

        # Return a real HTTP error before starting SSE. Compatible clients such
        # as Pi can compact and retry when they see request_too_large / 413.
        max_body_bytes = state.chat_completions_max_body_bytes
        if not via_responses and max_body_bytes and request_size > max_body_bytes:
            error_body = {"error": {
                "message": (
                    f"Chat Completions request body is {request_size} bytes, exceeding "
                    f"the configured limit of {max_body_bytes} bytes. "
                    "Compact the conversation or reduce the input and retry."
                ),
                "type": "invalid_request_error",
                "code": "request_too_large",
            }}
            error_response = jsonify(error_body)
            error_response.status_code = 413
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": error_body,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/chat/completions",
                "status_code": 413,
                "request_size": request_size,
                "response_size": len(error_response.get_data()),
                "upstream_request_sent": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "duration": round(time.time() - start_time, 2),
                "user_id": user_id,
            })
            return error_response

        ensure_copilot_token()
        headers = get_copilot_headers(enable_vision)
        headers["X-Initiator"] = "agent" if is_agent_call else "user"

        if via_responses:
            return chat_completions_via_responses(
                payload, headers, request_id, request_body, request_size, start_time,
                original_model, translated_model, original_request_body, request_headers,
                client_ip=client_ip, user_id=user_id,
            )

        if payload.get("stream"):
            return stream_chat_completions(payload, headers, request_id, request_body, request_size, start_time,
                                           original_model, translated_model, original_request_body, request_headers,
                                           client_ip=client_ip, user_id=user_id)

        # Non-streaming request
        connection_retries = state.max_connection_retries
        last_connection_error = None
        for conn_attempt in range(connection_retries + 1):
            try:
                response = _post_chat_completions(
                    headers=headers,
                    payload=payload,
                    stream=False,
                    timeout=state.upstream_read_timeout,
                )
                last_connection_error = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
                last_connection_error = e
                log_connection_retry(request_id, "/v1/chat/completions", conn_attempt, connection_retries, e)
                ensure_copilot_token()  # Refresh token in case it's a token expiration issue
                if conn_attempt < connection_retries:
                    print(f"[OpenAI API] Connection error (attempt {conn_attempt + 1}/{connection_retries + 1}) for request {request_id}: {type(e).__name__}: {e}")
                    time.sleep(min(2 ** conn_attempt, 8))
                    continue
                else:
                    print(f"[OpenAI API] Connection error (final attempt) for request {request_id}: {type(e).__name__}: {e}")

        if last_connection_error is not None:
            return jsonify({"error": f"Upstream connection error after {connection_retries + 1} attempts: {type(last_connection_error).__name__}"}), 504

        duration = round(time.time() - start_time, 2)
        response_body = response.text
        response_size = len(response_body)

        if response.ok:
            result = response.json()

            # Cache the request/response
            usage = result.get("usage", {})
            cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": result,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/chat/completions",
                "status_code": response.status_code,
                "request_size": request_size,
                "response_size": response_size,
                "input_tokens": usage.get("prompt_tokens", 0) - cached_tokens,
                "output_tokens": usage.get("completion_tokens", 0),
                "cache_read_input_tokens": cached_tokens,
                "duration": duration,
                "user_id": user_id,
            })

            return jsonify(result)
        else:
            log_error_request("/v1/chat/completions", payload, response.text, response.status_code, client_ip)
            try:
                result = response.json()
            except:
                result = response.text
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": result,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/chat/completions",
                "status_code": response.status_code,
                "request_size": request_size,
                "response_size": response_size,
                "input_tokens": 0,
                "output_tokens": 0,
                "duration": duration,
                "user_id": user_id,
            })
            _, _, content_type = _read_upstream_error_response(response)
            return Response(response.text, status=response.status_code, content_type=content_type)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _is_empty_gemini_chat_chunk(chunk: Dict) -> bool:
    """Whether a chunk contains only role/usage metadata, with no model output."""
    if not isinstance(chunk, dict) or chunk.get("error"):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("finish_reason"):
            return False
        if any(value for key, value in choice.items() if key not in ("index", "delta", "finish_reason")):
            return False
        delta = choice.get("delta")
        if delta is not None and not isinstance(delta, dict):
            return False
        delta = delta or {}
        if any(value for key, value in delta.items() if key != "role"):
            return False
        if delta.get("role") not in (None, "assistant"):
            return False
    return True


def _compact_json_dumps(payload: Dict) -> str:
    """Serialize JSON compactly in UTF-8 without ASCII-escaping non-ASCII text.

    Copilot enforces a strict 5 MiB (5,242,880-byte) request body limit on
    ``/chat/completions``. Using ``requests.post(..., json=payload)`` defaults to
    ``ensure_ascii=True`` with spaces after separators, which doubles the byte
    size of CJK/non-ASCII characters and can push large prompts over the limit.
    """
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _post_chat_completions(headers: Dict, payload: Dict, stream: bool, timeout: float):
    """POST a compact UTF-8 JSON body to Copilot's ``/chat/completions``."""
    post_headers = dict(headers)
    if not any(k.lower() == "content-type" for k in post_headers):
        post_headers["Content-Type"] = "application/json"
    body = _compact_json_dumps(payload).encode("utf-8")
    return requests.post(
        f"{get_copilot_base_url()}/chat/completions",
        headers=post_headers,
        data=body,
        stream=stream,
        timeout=timeout,
    )


def _read_upstream_error_response(response) -> tuple:
    """Extract text, parsed body, and content-type from an upstream error response."""
    text = getattr(response, "text", None)
    if text is None:
        raw_lines = []
        iter_lines = getattr(response, "iter_lines", None)
        if callable(iter_lines):
            for line in iter_lines():
                raw_lines.append(line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line))
        text = "\n".join(raw_lines)

    parsed_body = text
    if text:
        try:
            parsed_body = json.loads(text)
        except Exception:
            parsed_body = text

    headers = getattr(response, "headers", None)
    content_type = headers.get("Content-Type") if hasattr(headers, "get") else None
    if not content_type:
        content_type = "application/json" if isinstance(parsed_body, (dict, list)) else "text/plain; charset=utf-8"

    return text, parsed_body, content_type


def stream_chat_completions(payload: Dict, headers: Dict, request_id: str,
                            request_body: str, request_size: int, start_time: float,
                            original_model: str, translated_model: str,
                            original_request_body: Dict = None,
                            request_headers: Dict = None,
                            client_ip: str = None,
                            user_id: str = "anonymous") -> Response:
    """Handle streaming chat completions"""
    # Start tracking request immediately
    cache.start_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": payload,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/chat/completions",
        "request_size": request_size,
        "user_id": user_id,
        "started_at": start_time,
    })

    # Establish the initial upstream response before committing HTTP 200 SSE
    # headers so upstream HTTP errors (e.g. 400, 413, 429, 5xx) are returned
    # with their real status code and body rather than an empty 200 SSE stream.
    cache.update_request_state(request_id, cache.STATE_SENDING)
    try:
        initial_response = _post_chat_completions(
            headers=headers,
            payload=payload,
            stream=True,
            timeout=state.upstream_read_timeout,
        )
    except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
        duration = round(time.time() - start_time, 2)
        print(f"[Stream] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
        error_body = {"error": f"Upstream connection error: {type(e).__name__}"}
        cache.complete_request(request_id, {
            "request_body": payload,
            "response_body": error_body,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": 504,
            "request_size": request_size,
            "response_size": len(json.dumps(error_body)),
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "duration": duration,
            "user_id": user_id,
        })
        return jsonify(error_body), 504

    if initial_response.status_code >= 400:
        try:
            error_text, parsed_body, content_type = _read_upstream_error_response(initial_response)
        finally:
            close = getattr(initial_response, "close", None)
            if callable(close):
                close()
        duration = round(time.time() - start_time, 2)
        log_error_request("/v1/chat/completions", payload, error_text, initial_response.status_code, client_ip)
        cache.complete_request(request_id, {
            "request_body": payload,
            "response_body": parsed_body,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": initial_response.status_code,
            "request_size": request_size,
            "response_size": len(error_text),
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "duration": duration,
            "user_id": user_id,
        })
        return Response(error_text, status=initial_response.status_code, content_type=content_type)

    def generate() -> Generator[str, None, None]:
        response_chunks = []
        total_output_tokens = 0
        total_input_tokens = 0
        total_cache_read_input_tokens = 0
        error_occurred = False
        status_code = initial_response.status_code
        output_started = False
        tool_index_map = {}
        failed_input_tokens = failed_output_tokens = failed_cache_read_tokens = 0

        try:
            is_gemini = translated_model.lower().startswith("gemini-")
            # Copilot can terminate Gemini with a usage-only chunk and [DONE],
            # but neither output nor a finish reason. Buffer metadata until we
            # know whether replay is safe; never replay once output is visible.
            max_empty_retries = 1 if is_gemini and state.max_connection_retries > 0 else 0

            for attempt in range(max_empty_retries + 1):
                total_input_tokens = total_output_tokens = total_cache_read_input_tokens = 0
                if attempt == 0:
                    response = initial_response
                else:
                    response = _post_chat_completions(
                        headers=headers,
                        payload=payload,
                        stream=True,
                        timeout=state.upstream_read_timeout,
                    )
                status_code = response.status_code
                if status_code >= 400:
                    try:
                        error_text, parsed_body, _ = _read_upstream_error_response(response)
                    finally:
                        close = getattr(response, "close", None)
                        if callable(close):
                            close()
                    log_error_request("/v1/chat/completions", payload, error_text, status_code, client_ip)
                    error_occurred = True
                    error_payload = (
                        parsed_body
                        if isinstance(parsed_body, dict) and "error" in parsed_body
                        else {"error": {
                            "message": error_text or f"Upstream returned HTTP {status_code}",
                            "type": "upstream_error",
                            "code": f"http_{status_code}",
                        }}
                    )
                    response_chunks = [error_payload]
                    yield f"data: {json.dumps(error_payload)}\n\n"
                    break

                pending_chunks = []
                buffering = is_gemini and response.status_code < 400
                saw_usage = False
                saw_done = False
                malformed_data = False

                for line in iter_lines_with_keepalive(response, state.sse_keepalive_interval):
                    if line is KEEPALIVE:
                        counters.incr("ping_sent")
                        yield ": keepalive\n\n"
                        continue

                    if not line:
                        continue
                    line = line.decode("utf-8")
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        malformed_data = True
                        continue
                    chunk = _normalize_stream_tool_calls(chunk, tool_index_map)
                    if chunk.get("usage"):
                        saw_usage = True
                        total_output_tokens = chunk["usage"].get("completion_tokens", 0)
                        total_cache_read_input_tokens = chunk["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                        total_input_tokens = chunk["usage"].get("prompt_tokens", 0) - total_cache_read_input_tokens

                    if buffering:
                        pending_chunks.append(chunk)
                        if _is_empty_gemini_chat_chunk(chunk) and len(pending_chunks) < 16:
                            continue
                        buffering = False
                        chunks_to_send = pending_chunks
                        pending_chunks = []
                    else:
                        chunks_to_send = [chunk]
                    for outgoing in chunks_to_send:
                        response_chunks.append(outgoing)
                        if not output_started and is_output_event(outgoing):
                            output_started = True
                            cache.update_request_state(request_id, cache.STATE_RECEIVING)
                        yield f"data: {json.dumps(outgoing)}\n\n"

                empty_finished_stream = buffering and saw_usage and saw_done and not malformed_data
                if empty_finished_stream and attempt < max_empty_retries:
                    failed_input_tokens += total_input_tokens
                    failed_output_tokens += total_output_tokens
                    failed_cache_read_tokens += total_cache_read_input_tokens
                    continue
                if empty_finished_stream:
                    error_occurred = True
                    status_code = 502
                    response_chunks = [{"error": {
                        "message": "Upstream Gemini stream ended without output or a finish reason.",
                        "type": "upstream_error",
                        "code": "empty_stream",
                    }}]
                    yield f"data: {json.dumps(response_chunks[0])}\n\n"
                    break
                for outgoing in pending_chunks:
                    response_chunks.append(outgoing)
                    yield f"data: {json.dumps(outgoing)}\n\n"
                if saw_done:
                    yield "data: [DONE]\n\n"
                break

        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            # Timeout or connection error from upstream - log but don't try to yield after client disconnect
            error_occurred = True
            status_code = 504
            print(f"[Stream] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
        except GeneratorExit:
            # Client disconnected: fall through and record what we have.
            error_occurred = True
            status_code = 499
            print(f"[Stream] Client disconnected for request {request_id}")
        except Exception as e:
            error_occurred = True
            status_code = 500
            print(f"[Stream] Error for request {request_id}: {type(e).__name__}: {e}")
            try:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            except GeneratorExit:
                status_code = 499

        total_input_tokens += failed_input_tokens
        total_output_tokens += failed_output_tokens
        total_cache_read_input_tokens += failed_cache_read_tokens
        duration = round(time.time() - start_time, 2)

        # Reconstruct the full response from chunks
        reconstructed_response = (
            response_chunks[-1] if error_occurred and response_chunks and response_chunks[-1].get("error")
            else reconstruct_openai_response_from_chunks(response_chunks)
        )
        if error_occurred and not reconstructed_response:
            reconstructed_response = {"error": "Stream interrupted"}

        # Complete the request in cache
        cache.complete_request(request_id, {
            "request_body": payload,
            "response_body": reconstructed_response,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": status_code,
            "request_size": request_size,
            "response_size": sum(len(json.dumps(c)) for c in response_chunks),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "cache_read_input_tokens": total_cache_read_input_tokens,
            "duration": duration,
            "user_id": user_id,
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@openai_bp.route("/v1/responses", methods=["POST"])
@openai_bp.route("/responses", methods=["POST"])
def responses():
    """Handle native Responses and Gemini's Chat Completions compatibility path."""
    try:
        start_time = time.time()
        ensure_copilot_token()
        try:
            payload = request.get_json()
        except Exception as e:
            print(f"Get json parse error {e}, try to remove \\r \\n in the request body")
            raw = request.get_data()
            raw = raw.replace(b'\n', b'')
            raw = raw.replace(b'\r', b'')
            payload = json.loads(raw.decode('utf8'))
            print("after remove \\r \\n the json can be parsed")
        original_request_body = copy.deepcopy(payload)
        payload.pop("service_tier", None)
        request_id = str(uuid.uuid4())

        # Capture incoming request headers (auth values redacted before caching).
        request_headers = redact_auth_headers(dict(request.headers))
        client_ip = get_client_ip(request)
        user_id = _current_user_id()

        original_model = payload.get("model", "unknown")
        translated_model = translate_model_name(original_model)

        # Update payload with translated model if different
        if translated_model != original_model:
            payload = dict(payload)
            payload["model"] = translated_model

        if pop_legacy_option(payload):
            return jsonify({"error": {
                "message": LEGACY_OPTION_MESSAGE,
                "type": "invalid_request_error",
                "code": "webiq_search_options_removed",
            }}), 400

        # Check if this model supports the Responses API
        use_gemini_bridge = gemini_responses_bridge.applies(translated_model)
        if not (supports_responses_api(translated_model) or use_gemini_bridge):
            return jsonify({
                "error": {
                    "message": f"Model '{original_model}' does not support the /v1/responses endpoint.",
                    "type": "invalid_request_error",
                    "code": "unsupported_model",
                }
            }), 400

        reasoning = payload.get("reasoning")
        if isinstance(reasoning, dict) and "effort" in reasoning:
            reasoning["effort"] = _model_reasoning_effort(translated_model, reasoning["effort"])

        if getattr(state, "auto_trim_excess_prompt_images", False):
            max_prompt_images = get_model_max_prompt_images(translated_model)
            if max_prompt_images is not None:
                payload, trimmed_images = trim_excess_responses_images(payload, max_prompt_images)
                if trimmed_images > 0:
                    counters.incr("mod.excess_prompt_images_trimmed", trimmed_images)
                    print(
                        f"[Responses API] Trimmed {trimmed_images} oldest image(s) for model "
                        f"{translated_model} (limit: {max_prompt_images}) on request {request_id}"
                    )

        # Check for vision content in input
        enable_vision = False
        input_content = payload.get("input")
        if isinstance(input_content, list):
            for item in input_content:
                if isinstance(item, dict):
                    content = item.get("content")
                    if isinstance(content, list):
                        if any(p.get("type") == "input_image" for p in content):
                            enable_vision = True
                            break
                    elif item.get("type") == "input_image":
                        enable_vision = True
                        break

        headers = get_copilot_headers(enable_vision)

        _normalize_responses_tool_descriptions(payload)

        # Experimental Gemini bridge: reject unsupported input before any
        # streaming headers are committed.
        if use_gemini_bridge:
            bridge_error = gemini_responses_bridge.validation_error(payload)
            if bridge_error:
                return jsonify(bridge_error), 400

        _filter_responses_web_search_tools(payload, translated_model, request_id)

        # Non-streaming request
        connection_retries = max(0, state.max_connection_retries)
        last_connection_error = None
        use_streaming = payload.get("stream", False)
        response = None
        conn_attempt = 0
        encrypted_content_retry_attempted = False

        if use_streaming and state.sse_keepalive_interval > 0:
            request_size = len(json.dumps(payload))
            pending_response = _start_responses_post(headers, payload)
            # Preserve the old direct-handler path for responses that are
            # already available. Besides avoiding an unnecessary SSE comment,
            # this keeps the early-failure wrapper a strict no-op when disabled.
            # The grace has to be long enough to cover normal upstream latency,
            # or every error response ends up on the streaming path and loses
            # its HTTP status; it must stay below the shortest client read
            # timeout, or we recreate the stall this path exists to avoid.
            grace = min(state.responses_pre_header_grace, state.sse_keepalive_interval)
            try:
                immediate_response = pending_response.get(timeout=grace)
            except queue.Empty:
                immediate_response = None
            except Exception as exc:
                immediate_response = None

                def raise_immediate_error(error=exc):
                    raise error

                # ``get`` consumed the failed background result. Re-wrap it so
                # fast and slow failures enter the same streaming error path.
                pending_response = BackgroundResult(raise_immediate_error)

            if immediate_response is not None and immediate_response.ok:
                return _build_responses_stream_handler(
                    immediate_response, payload, request_id, request_size,
                    start_time, original_model, translated_model,
                    original_request_body, request_headers, client_ip, user_id,
                    enable_vision,
                ).stream()

            if immediate_response is None:
                return _stream_pending_responses_request(
                    pending_response=pending_response,
                    payload=payload,
                    request_id=request_id,
                    request_size=request_size,
                    start_time=start_time,
                    original_model=original_model,
                    translated_model=translated_model,
                    original_request_body=original_request_body,
                    request_headers=request_headers,
                    client_ip=client_ip,
                    user_id=user_id,
                    enable_vision=enable_vision,
                )

            # An immediate non-success response has not committed downstream
            # SSE headers. Preserve the original HTTP status/body and the
            # existing encrypted-content retry behavior below.
            response = immediate_response

        while conn_attempt <= connection_retries:
            request_size = len(json.dumps(payload))
            try:
                if response is None:
                    response = _post_responses_request(headers, payload, use_streaming)
                if use_streaming and response.ok:
                    return _build_responses_stream_handler(
                        response, payload, request_id, request_size,
                        start_time, original_model, translated_model,
                        original_request_body, request_headers, client_ip, user_id,
                        enable_vision,
                        encrypted_content_retry_attempted=encrypted_content_retry_attempted,
                    ).stream()
                if not response.ok:
                    print(f"Received error response for request {request_id}: {response.status_code} - {response.text}")
                    log_error_request("/v1/responses", payload, response.text, response.status_code, client_ip)
                    if (
                        state.auto_remove_encrypted_content_on_parse_error
                        and not encrypted_content_retry_attempted
                        and is_encrypted_content_parse_error(response.status_code, response.text)
                    ):
                        encrypted_content_retry_attempted = True
                        request_input = payload.get("input")
                        if isinstance(request_input, list):
                            cleaned_input, removed_count = remove_encrypted_content_items(request_input)
                            print("Warning: Detected possible encrypted content parse error in response. auto_remove_encrypted_content_on_parse_error is enabled, so will remove encrypted content and retry the request. May cause loss of information.")
                            print("Try to remove encrypted content and retry", f"Cleaned {removed_count} encrypted content items from input for request {request_id}")
                            if removed_count > 0:
                                counters.incr("mod.encrypted_content_removal")
                                retry_payload = dict(payload)
                                retry_payload["input"] = cleaned_input
                                payload = retry_payload
                                # The error body was already consumed; release the
                                # upstream connection before issuing the retry.
                                response.close()
                                response = None
                                continue
                last_connection_error = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
                response = None
                last_connection_error = e
                log_connection_retry(request_id, "/v1/responses", conn_attempt, connection_retries, e)
                ensure_copilot_token()  # Refresh token in case it's a token expiration issue
                if conn_attempt < connection_retries:
                    print(f"[Responses API] Connection error (attempt {conn_attempt + 1}/{connection_retries + 1}) for request {request_id}: {type(e).__name__}: {e}")
                    time.sleep(min(2 ** conn_attempt, 8))
                    conn_attempt += 1
                    continue
                else:
                    print(f"[Responses API] Connection error (final attempt) for request {request_id}: {type(e).__name__}: {e}")
                    break

        if last_connection_error is not None:
            return jsonify({"error": f"Upstream connection error after {connection_retries + 1} attempts: {type(last_connection_error).__name__}"}), 504

        if response is None:
            return jsonify({"error": "Upstream request was never attempted"}), 502

        duration = round(time.time() - start_time, 2)
        response_size = len(response.text)
        if response.ok:
            result = response.json()

            usage_counts = responses_usage_counts(result.get("usage") if isinstance(result, dict) else None)
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": result,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/responses",
                "status_code": response.status_code,
                "request_size": request_size,
                "response_size": response_size,
                **usage_counts,
                "duration": duration,
                "user_id": user_id,
            })

            return jsonify(result)
        else:
            log_error_request("/v1/responses", payload, response.text, response.status_code, client_ip)
            usage = {}
            try:
                result = response.json()
            except:
                result = response.text
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": payload,
                "response_body": result,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/responses",
                "status_code": response.status_code,
                "request_size": request_size,
                "response_size": response_size,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "duration": duration,
                "user_id": user_id,
            })
            return Response(response.text, status=response.status_code, mimetype="application/json")

    except Exception as e:
        return jsonify({"error": str(e)}), 500
