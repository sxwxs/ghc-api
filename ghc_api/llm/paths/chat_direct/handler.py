"""OpenAI Chat Completions direct path handler.

Serves ``POST /v1/chat/completions`` directly against Copilot's
``/chat/completions`` backend. Inherits non-streaming orchestration, retries,
and recording from :class:`ghc_api.llm.common.handler.PathHandler`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Generator, Optional, Tuple, Union

import requests
from flask import Response, jsonify, stream_with_context

from ....analytics.counters import counters
from ....analytics.live_stats import is_output_event
from ....copilot import upstream
from ....state import state
from ....storage.cache import cache
from ....storage.diagnostics import log_error_request
from ...common.handler import PathHandler, PreparedRequest, RequestContext
from ...common.keepalive import KEEPALIVE, iter_lines_with_keepalive
from ..messages_via_chat.bridge import reconstruct_openai_response_from_chunks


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


def encode_compact_json(payload: Dict) -> bytes:
    """Serialize JSON compactly in UTF-8 without ASCII-escaping non-ASCII text.

    Copilot enforces a strict 5 MiB request body limit on ``/chat/completions``.
    Lone UTF-16 surrogates are escaped via ``backslashreplace`` so a single
    truncated emoji never breaks the whole conversation.
    """
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8", errors="backslashreplace",
    )


def _post_chat_completions(
    headers: Dict,
    payload: Dict,
    stream: bool,
    timeout: float,
    body: Optional[bytes] = None,
):
    """POST a compact UTF-8 JSON body to Copilot's ``/chat/completions``."""
    post_headers = dict(headers)
    if not any(k.lower() == "content-type" for k in post_headers):
        post_headers["Content-Type"] = "application/json"
    if body is None:
        body = encode_compact_json(payload)
    return upstream.post(
        f"{upstream.get_copilot_base_url()}/chat/completions",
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
                raw_lines.append(
                    line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)
                )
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
        content_type = (
            "application/json" if isinstance(parsed_body, (dict, list)) else "text/plain; charset=utf-8"
        )

    return text, parsed_body, content_type


class ChatDirectHandler(PathHandler):
    """Serve ``/v1/chat/completions`` directly against Copilot's ``/chat/completions``."""

    endpoint = "/v1/chat/completions"
    log_prefix = "[OpenAI API]"
    max_recovery_attempts = 0

    def prepare_upstream(self, ctx: RequestContext) -> PreparedRequest:
        headers = ctx.extra["upstream_headers"]
        request_body = ctx.extra["request_body"]
        request_size = ctx.extra["request_size"]
        return PreparedRequest(
            body_for_cache=ctx.payload,
            request_size=request_size,
            send=lambda stream, h=headers, p=ctx.payload, b=request_body: _post_chat_completions(
                headers=h,
                payload=p,
                stream=stream,
                timeout=state.upstream_read_timeout,
                body=b if isinstance(b, bytes) else None,
            ),
            headers=headers,
            meta={"request_body": request_body},
        )

    def format_success(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        result = response.json()
        usage = result.get("usage", {})
        cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return jsonify(result), {
            "response_body": result,
            "response_size": len(response.text),
            "input_tokens": usage.get("prompt_tokens", 0) - cached_tokens,
            "output_tokens": usage.get("completion_tokens", 0),
            "cache_read_input_tokens": cached_tokens,
        }

    def format_upstream_error(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        log_error_request(
            "/v1/chat/completions", ctx.payload, response.text, response.status_code, ctx.client_ip
        )
        try:
            result = response.json()
        except Exception:
            result = response.text
        _, _, content_type = _read_upstream_error_response(response)
        return (
            Response(response.text, status=response.status_code, content_type=content_type),
            {
                "response_body": result,
                "response_size": len(response.text),
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )

    def handle_stream(self, ctx: RequestContext) -> Response:
        return stream_chat_completions(
            payload=ctx.payload,
            headers=ctx.extra["upstream_headers"],
            request_id=ctx.request_id,
            request_body=ctx.extra["request_body"],
            request_size=ctx.extra["request_size"],
            start_time=ctx.start_time,
            original_model=ctx.original_model,
            translated_model=ctx.translated_model,
            original_request_body=ctx.original_request_body,
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            user_id=ctx.user_id,
        )


def stream_chat_completions(
    payload: Dict,
    headers: Dict,
    request_id: str,
    request_body: Union[str, bytes],
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
) -> Response:
    """Handle streaming chat completions."""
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

    encoded_body = request_body if isinstance(request_body, bytes) else None
    cache.update_request_state(request_id, cache.STATE_SENDING)
    try:
        initial_response = _post_chat_completions(
            headers=headers,
            payload=payload,
            stream=True,
            timeout=state.upstream_read_timeout,
            body=encoded_body,
        )
        if initial_response.status_code >= 400:
            try:
                error_text, parsed_body, content_type = _read_upstream_error_response(initial_response)
            finally:
                close = getattr(initial_response, "close", None)
                if callable(close):
                    close()
            duration = round(time.time() - start_time, 2)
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
            try:
                log_error_request("/v1/chat/completions", payload, error_text, initial_response.status_code, client_ip)
            except Exception as exc:
                print(f"[Stream] Failed to write error log for request {request_id}: {exc}")
            return Response(error_text, status=initial_response.status_code, content_type=content_type)
    except requests.exceptions.RequestException as e:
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

    def generate() -> Generator[str, None, None]:
        response_chunks = []
        total_output_tokens = 0
        total_input_tokens = 0
        total_cache_read_input_tokens = 0
        error_occurred = False
        status_code = initial_response.status_code
        output_started = False
        tool_index_map: Dict[int, int] = {}
        failed_input_tokens = failed_output_tokens = failed_cache_read_tokens = 0

        try:
            is_gemini = translated_model.lower().startswith("gemini-")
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
                        body=encoded_body,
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
            error_occurred = True
            status_code = 504
            print(f"[Stream] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
        except GeneratorExit:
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

        reconstructed_response = (
            response_chunks[-1] if error_occurred and response_chunks and response_chunks[-1].get("error")
            else reconstruct_openai_response_from_chunks(response_chunks)
        )
        if error_occurred and not reconstructed_response:
            reconstructed_response = {"error": "Stream interrupted"}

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


handler = ChatDirectHandler()
