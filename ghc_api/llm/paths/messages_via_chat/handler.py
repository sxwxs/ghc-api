"""Anthropic Messages -> OpenAI Chat Completions path handler.

Serves ``POST /v1/messages`` for models without native Messages or Responses
support by translating through Copilot's ``/chat/completions`` backend.
Inherits non-streaming orchestration, retries, and recovery from
:class:`ghc_api.llm.common.handler.PathHandler`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests
from flask import Response, jsonify, stream_with_context

from ....analytics.counters import counters
from ....analytics.live_stats import is_output_event
from ....copilot import upstream
from ....copilot.chat_conventions import (
    add_cache_breakpoints,
    interaction_headers,
    is_empty_gemini_chat_chunk,
)
from ....state import state
from ....storage.cache import cache
from ....storage.diagnostics import (
    log_connection_retry,
    log_error_request,
    log_tool_result_cleanup,
    log_upstream_error,
)
from ...common import messages_recovery as web_search_fallback
from ...common.handler import PathHandler, PreparedRequest, RequestContext
from ...common.keepalive import (
    BackgroundResult,
    KEEPALIVE,
    iter_lines_with_keepalive,
    wait_result_with_keepalive,
)
from ...common.messages_recovery import (
    extract_orphaned_tool_use_ids,
    find_orphaned_tool_use_ids,
    is_invalid_tool_call_format_error,
    is_orphaned_tool_result_error,
    remove_orphaned_tool_results,
)
from ..messages_via_responses.request_bridge import anthropic_error_from_responses
from .bridge import (
    AnthropicStreamState,
    reconstruct_openai_response_from_chunks,
    translate_anthropic_to_openai,
    translate_chunk_to_anthropic_events,
    translate_openai_to_anthropic,
)


def _anthropic_messages_have_vision(messages: Any, include_document: bool = False) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "image" or (include_document and block_type == "document"):
                return True
            if block_type == "tool_result":
                nested = block.get("content")
                if isinstance(nested, list):
                    for part in nested:
                        if not isinstance(part, dict):
                            continue
                        part_type = part.get("type")
                        if part_type == "image" or (include_document and part_type == "document"):
                            return True
    return False


def _extract_session_id(
    request_headers: Optional[Dict[str, Any]],
    request_body: Optional[Dict[str, Any]],
) -> Optional[str]:
    if isinstance(request_headers, dict):
        for key, value in request_headers.items():
            if str(key).lower() == "x-claude-code-session-id" and isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(request_body, dict):
        metadata = request_body.get("metadata")
        if isinstance(metadata, dict):
            user_id = metadata.get("user_id")
            if isinstance(user_id, str) and user_id.strip():
                return user_id.strip()
    return None


def _count_user_turns(payload: Dict) -> int:
    turns = 0
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list) and content and all(
            isinstance(block, dict) and block.get("type") == "tool_result"
            for block in content
        ):
            continue
        turns += 1
    return turns


def _translated_openai_payload(anthropic_payload: Dict) -> Dict:
    """Chat Completions body for the translated path, with the Copilot client's cache breakpoints."""
    openai_payload = translate_anthropic_to_openai(anthropic_payload)
    added = add_cache_breakpoints(openai_payload.get("messages") or [])
    if added:
        counters.incr("mod.copilot_cache_breakpoints", added)
    return openai_payload


def _translated_chat_body(payload: Dict) -> bytes:
    """Avoid inflating large multilingual conversations with JSON escapes."""
    return json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
    ).encode("utf-8", errors="backslashreplace")


def _translated_chat_error(error: Any, status_code: int) -> Dict:
    if isinstance(error, dict):
        value = error.get("error", error)
        if isinstance(value, dict):
            message = value.get("message") or value.get("code") or value.get("detail")
            if message is None and value:
                message = value
        else:
            message = value
        if message is not None:
            if not isinstance(message, str):
                message = json.dumps(message, ensure_ascii=False)
            error = {"message": message}
    return anthropic_error_from_responses(error, status_code)


def _post_translated_chat(headers: Dict, body: bytes, stream: bool):
    post_headers = dict(headers)
    if not any(key.lower() == "content-type" for key in post_headers):
        post_headers["Content-Type"] = "application/json"
    return upstream.post(
        f"{upstream.get_copilot_base_url()}/chat/completions",
        headers=post_headers,
        data=body,
        stream=stream,
        timeout=state.upstream_read_timeout,
    )


def _find_recoverable_orphaned_ids(
    status_code: int,
    response_text: str,
    messages: Any,
) -> List[str]:
    if is_orphaned_tool_result_error(status_code, response_text):
        return extract_orphaned_tool_use_ids(response_text)
    if is_invalid_tool_call_format_error(status_code, response_text):
        return find_orphaned_tool_use_ids(messages or [])
    return []


def _extract_safe_error_code(parsed_error: Any) -> Optional[str]:
    if not isinstance(parsed_error, dict):
        return None
    inner = parsed_error.get("error")
    raw_code = inner.get("code") if isinstance(inner, dict) else None
    if raw_code is None:
        raw_code = parsed_error.get("code")
    if (
        isinstance(raw_code, str)
        and 0 < len(raw_code) <= 64
        and raw_code.isascii()
        and all(32 < ord(ch) < 127 for ch in raw_code)
    ):
        return raw_code
    return None


def _parse_response_body(response: requests.Response):
    try:
        return response.json()
    except Exception:
        return response.text


def _anthropic_ping_event() -> str:
    return 'event: ping\ndata: {"type": "ping"}\n\n'


def _anthropic_error_event(response_body, status_code: int) -> str:
    if isinstance(response_body, dict) and response_body.get("type") == "error" and isinstance(response_body.get("error"), dict):
        payload = response_body
    else:
        if isinstance(response_body, dict):
            inner = response_body.get("error")
            if isinstance(inner, dict):
                message = inner.get("message") or json.dumps(response_body)
            elif isinstance(inner, str):
                message = inner
            else:
                message = response_body.get("message") or json.dumps(response_body)
        else:
            message = str(response_body or f"Upstream returned HTTP {status_code}")
        payload = {
            "type": "error",
            "error": {
                "type": "api_error" if status_code >= 500 else "invalid_request_error",
                "message": message,
            },
        }
    return f"event: error\ndata: {json.dumps(payload)}\n\n"


def _wait_anthropic_response_with_ping(pending_response, emit_initial_ping: bool = False):
    if emit_initial_ping:
        counters.incr("ping_sent")
        yield _anthropic_ping_event()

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
            yield _anthropic_ping_event()


class MessagesViaChatHandler(PathHandler):
    """Serve Anthropic ``/v1/messages`` through Copilot's ``/chat/completions``."""

    endpoint = "/v1/messages"
    retry_endpoint = "/v1/messages (translated)"
    log_prefix = "[Translated API]"
    max_recovery_attempts = 3

    def _build_prepared(self, ctx: RequestContext, anthropic_payload: Dict[str, Any]) -> PreparedRequest:
        enable_vision = _anthropic_messages_have_vision(anthropic_payload.get("messages", []))
        openai_payload = _translated_openai_payload(anthropic_payload)
        body_bytes = _translated_chat_body(openai_payload)
        is_agent_call = any(
            msg.get("role") in ("assistant", "tool")
            for msg in openai_payload.get("messages", [])
        )
        headers = upstream.get_copilot_headers(enable_vision)
        headers["X-Initiator"] = "agent" if is_agent_call else "user"
        headers.update(interaction_headers(
            _extract_session_id(ctx.request_headers, ctx.original_request_body or anthropic_payload),
            _count_user_turns(anthropic_payload),
            headers.get("X-Request-Id"),
        ))
        return PreparedRequest(
            body_for_cache=openai_payload,
            request_size=len(body_bytes),
            send=lambda stream, h=headers, b=body_bytes: _post_translated_chat(h, b, stream=stream),
            headers=headers,
            meta={"anthropic_payload": anthropic_payload, "body_bytes": body_bytes},
        )

    def prepare_upstream(self, ctx: RequestContext) -> PreparedRequest:
        ctx.extra.setdefault("cleanup_log_entry", None)
        return self._build_prepared(ctx, ctx.payload)

    def recover(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
        attempt: int,
    ) -> Optional[PreparedRequest]:
        log_error_request("/v1/messages", ctx.payload, response.text, response.status_code, ctx.client_ip)
        current_payload = prepared.meta["anthropic_payload"]

        if (
            state.enable_web_search_proxy
            and web_search_fallback.has_web_search_tool(current_payload)
            and web_search_fallback.is_web_search_unsupported_error(response.status_code, response.text)
        ):
            print(f"[Translated API] Web search unsupported, applying search proxy fallback for request {ctx.request_id}")
            next_payload = web_search_fallback.apply_web_search_fallback(
                current_payload, state.web_search_proxy_endpoint
            )
            response.close()
            return self._build_prepared(ctx, next_payload)

        orphaned_ids = _find_recoverable_orphaned_ids(
            response.status_code, response.text, current_payload.get("messages", [])
        )
        if orphaned_ids:
            original_messages = current_payload.get("messages", [])
            cleaned_messages = remove_orphaned_tool_results(original_messages, orphaned_ids)
            if cleaned_messages != original_messages:
                print(f"[Anthropic API] Attempt {attempt + 1}: Found orphaned tool_result IDs: {orphaned_ids}")
                cleanup = ctx.extra.get("cleanup_log_entry")
                if cleanup is None:
                    ctx.extra["cleanup_log_entry"] = {
                        "request_id": ctx.request_id,
                        "original_request": ctx.payload,
                        "error_response": response.text,
                        "error_status_code": response.status_code,
                        "orphaned_ids": list(orphaned_ids),
                    }
                else:
                    cleanup["orphaned_ids"].extend(orphaned_ids)
                cleaned = dict(current_payload)
                cleaned["messages"] = cleaned_messages
                print("[Anthropic API] Retrying with cleaned messages...")
                response.close()
                return self._build_prepared(ctx, cleaned)

        return None

    def format_transport_error(self, ctx, prepared, error, attempts):
        error_body = json.dumps({
            "type": "error",
            "error": {
                "type": "api_error",
                "message": f"Upstream connection error after {attempts} attempts: {type(error).__name__}",
            },
        })
        return Response(error_body, status=504, mimetype="application/json")

    def format_success(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        openai_payload = prepared.body_for_cache
        openai_response = response.json()
        anthropic_response = translate_openai_to_anthropic(openai_response, openai_payload.get("model"))
        usage = openai_response.get("usage", {})
        cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return jsonify(anthropic_response), {
            "response_body": anthropic_response,
            "response_size": len(json.dumps(anthropic_response)),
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
        # Log if we hit the final non-recoverable attempt without recover() having logged it.
        if self.max_recovery_attempts == 0 or ctx.extra.get("_logged_last_error") is False:
            log_error_request("/v1/messages", ctx.payload, response.text, response.status_code, ctx.client_ip)

        cleanup = ctx.extra.get("cleanup_log_entry")
        if cleanup is not None:
            cleanup["modified_request"] = prepared.meta["anthropic_payload"]
            cleanup["final_status_code"] = response.status_code
            cleanup["final_response"] = response.text
            log_tool_result_cleanup(cleanup)

        upstream_error = _parse_response_body(response)
        error_body = _translated_chat_error(upstream_error, response.status_code)
        resp_size = len(response.text.encode("utf-8"))
        response.close()
        return (jsonify(error_body), response.status_code), {
            "response_body": error_body,
            "response_size": resp_size,
            "input_tokens": 0,
            "output_tokens": 0,
            "extra": {"upstream_response_body": upstream_error},
        }

    def handle_stream(self, ctx: RequestContext) -> Response:
        prepared = self.prepare_upstream(ctx)
        return stream_messages_via_chat(
            openai_payload=prepared.body_for_cache,
            headers=prepared.headers,
            request_id=ctx.request_id,
            anthropic_payload=ctx.payload,
            request_size=prepared.request_size,
            start_time=ctx.start_time,
            original_model=ctx.original_model,
            translated_model=ctx.translated_model,
            original_request_body=ctx.original_request_body,
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            user_id=ctx.user_id,
            request_body_bytes=prepared.meta["body_bytes"],
        )


def stream_messages_via_chat(
    openai_payload: Dict,
    headers: Dict,
    request_id: str,
    anthropic_payload: Dict,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
    request_body_bytes: bytes = None,
) -> Response:
    """Handle streaming Anthropic messages translated through Chat Completions."""
    cache.start_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": openai_payload,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/messages",
        "request_size": request_size,
        "user_id": user_id,
        "started_at": start_time,
    })

    def generate() -> Generator[str, None, None]:
        stream_state = AnthropicStreamState(openai_payload.get("model", ""))
        response_chunks = []
        total_output_tokens = 0
        total_input_tokens = 0
        total_cache_read_input_tokens = 0
        failed_input_tokens = failed_output_tokens = failed_cache_read_tokens = 0
        error_occurred = False
        status_code = 200
        output_started = False
        current_anthropic_payload = anthropic_payload
        final_openai_payload = openai_payload
        current_body_bytes = (
            request_body_bytes if request_body_bytes is not None
            else _translated_chat_body(openai_payload)
        )
        final_request_size = request_size
        upstream_error = None
        anthropic_error = None
        upstream_error_size = 0
        cleanup_log_entry = None
        pending_response = None
        response = None
        outgoing_headers = dict(headers)

        def safe_log_stream_upstream_error(parsed_error: Any, error_type: str, code: int) -> None:
            try:
                parts = [
                    f"request_id={request_id}",
                    f"model={translated_model or original_model}",
                    f"error_type={error_type}",
                ]
                error_code = _extract_safe_error_code(parsed_error)
                if error_code:
                    parts.append(f"error_code={error_code}")
                log_upstream_error(
                    operation="stream_messages_via_chat",
                    endpoint="/v1/messages",
                    status_code=code,
                    response_body="",
                    error=" ".join(parts),
                )
            except Exception as exc:
                print(f"[Stream Anthropic] Failed to write upstream error log for request {request_id}: {exc}")

        def send_with_connection_retries(body_bytes: bytes) -> Generator[str, None, requests.Response]:
            nonlocal pending_response
            connection_retries = max(0, state.max_connection_retries)
            for conn_attempt in range(connection_retries + 1):
                try:
                    pending_response = BackgroundResult(
                        lambda b=body_bytes, h=dict(outgoing_headers): _post_translated_chat(h, b, stream=True),
                        label="messages_translated",
                    )
                    resp = yield from _wait_anthropic_response_with_ping(pending_response)
                    pending_response = None
                    return resp
                except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                    pending_response = None
                    log_connection_retry(
                        request_id, "/v1/messages (translated)", conn_attempt, connection_retries, exc
                    )
                    if conn_attempt < connection_retries:
                        print(
                            f"[Stream Anthropic] Connection error (attempt {conn_attempt + 1}/{connection_retries + 1}) "
                            f"for request {request_id}: {type(exc).__name__}: {exc}"
                        )
                        backoff = min(2 ** conn_attempt, 8)

                        def _prepare_retry(delay: float = backoff) -> None:
                            upstream.ensure_copilot_token()
                            time.sleep(delay)

                        pending_response = BackgroundResult(_prepare_retry, label="messages_translated_retry")
                        yield from _wait_anthropic_response_with_ping(pending_response)
                        pending_response = None
                        if state.copilot_token:
                            outgoing_headers["Authorization"] = f"Bearer {state.copilot_token}"
                        continue
                    raise

        def read_error_text(resp: requests.Response) -> Generator[str, None, str]:
            nonlocal pending_response
            pending_response = BackgroundResult(lambda: resp.text, label="messages_translated")
            text = yield from _wait_anthropic_response_with_ping(pending_response)
            pending_response = None
            return text

        try:
            cache.update_request_state(request_id, cache.STATE_SENDING)

            response_text = None
            for recovery_attempt in range(MessagesViaChatHandler.max_recovery_attempts + 1):
                response = yield from send_with_connection_retries(current_body_bytes)
                status_code = response.status_code
                if response.ok:
                    break

                response_text = yield from read_error_text(response)

                if recovery_attempt >= MessagesViaChatHandler.max_recovery_attempts:
                    break

                next_payload = None
                if (
                    state.enable_web_search_proxy
                    and web_search_fallback.has_web_search_tool(current_anthropic_payload)
                    and web_search_fallback.is_web_search_unsupported_error(status_code, response_text)
                ):
                    print(f"[Stream Anthropic] Web search unsupported, applying search proxy fallback for request {request_id}")
                    next_payload = web_search_fallback.apply_web_search_fallback(
                        current_anthropic_payload, state.web_search_proxy_endpoint
                    )
                else:
                    orphaned_ids = _find_recoverable_orphaned_ids(
                        status_code, response_text, current_anthropic_payload.get("messages", [])
                    )
                    if orphaned_ids:
                        original_messages = current_anthropic_payload.get("messages", [])
                        cleaned_messages = remove_orphaned_tool_results(original_messages, orphaned_ids)
                        if cleaned_messages != original_messages:
                            print(f"[Stream Anthropic] Attempt {recovery_attempt + 1}: Found orphaned tool_result IDs: {orphaned_ids}")
                            if cleanup_log_entry is None:
                                cleanup_log_entry = {
                                    "request_id": request_id,
                                    "model": translated_model or original_model,
                                    "error_status_code": status_code,
                                    "orphaned_ids": list(orphaned_ids),
                                }
                            else:
                                cleanup_log_entry["orphaned_ids"].extend(orphaned_ids)
                            next_payload = dict(current_anthropic_payload)
                            next_payload["messages"] = cleaned_messages
                            print("[Stream Anthropic] Retrying with cleaned messages...")

                if next_payload is None:
                    break

                current_anthropic_payload = next_payload
                final_openai_payload = _translated_openai_payload(current_anthropic_payload)
                current_body_bytes = _translated_chat_body(final_openai_payload)
                final_request_size = len(current_body_bytes)
                cache.update_request_state(
                    request_id,
                    cache.STATE_SENDING,
                    request_body=final_openai_payload,
                    request_size=final_request_size,
                )
                response.close()
                response = None

            if not response.ok:
                try:
                    upstream_error_size = len(response_text.encode("utf-8"))
                    upstream_error = _parse_response_body(response)
                    anthropic_error = _translated_chat_error(upstream_error, status_code)
                finally:
                    response.close()
                    response = None
                final_error_type = (
                    anthropic_error.get("error", {}).get("type", "api_error")
                    if isinstance(anthropic_error, dict) and isinstance(anthropic_error.get("error"), dict)
                    else "api_error"
                )
                safe_log_stream_upstream_error(upstream_error, final_error_type, status_code)
                if cleanup_log_entry is not None:
                    cleanup_log_entry["orphaned_id_count"] = len(cleanup_log_entry["orphaned_ids"])
                    cleanup_log_entry["final_status_code"] = status_code
                    cleanup_log_entry["final_error_type"] = final_error_type
                    try:
                        log_tool_result_cleanup(cleanup_log_entry)
                    except Exception as exc:
                        print(f"[Stream Anthropic] Failed to write tool cleanup log for request {request_id}: {exc}")
                yield _anthropic_error_event(anthropic_error, status_code)
            else:
                is_gemini = translated_model.lower().startswith("gemini-")
                max_empty_retries = 1 if is_gemini and state.max_connection_retries > 0 else 0

                for empty_attempt in range(max_empty_retries + 1):
                    if empty_attempt > 0:
                        stream_state = AnthropicStreamState(final_openai_payload.get("model", ""))
                        response_chunks = []
                        total_input_tokens = total_output_tokens = total_cache_read_input_tokens = 0
                        response = yield from send_with_connection_retries(current_body_bytes)
                        status_code = response.status_code
                        if not response.ok:
                            response_text = yield from read_error_text(response)
                            try:
                                upstream_error_size = len(response_text.encode("utf-8"))
                                upstream_error = _parse_response_body(response)
                                anthropic_error = _translated_chat_error(upstream_error, status_code)
                            finally:
                                response.close()
                                response = None
                            final_error_type = (
                                anthropic_error.get("error", {}).get("type", "api_error")
                                if isinstance(anthropic_error, dict) and isinstance(anthropic_error.get("error"), dict)
                                else "api_error"
                            )
                            safe_log_stream_upstream_error(upstream_error, final_error_type, status_code)
                            yield _anthropic_error_event(anthropic_error, status_code)
                            break

                    pending_chunks = []
                    buffering = is_gemini
                    saw_real_output = False
                    saw_usage = False
                    saw_done = False
                    malformed_data = False
                    sse_error = False

                    for line in iter_lines_with_keepalive(response, state.sse_keepalive_interval):
                        if line is KEEPALIVE:
                            counters.incr("ping_sent")
                            yield 'event: ping\ndata: {"type": "ping"}\n\n'
                            continue

                        if not line:
                            continue

                        line = line.decode("utf-8")
                        if line.startswith("data: "):
                            data = line[6:]
                            if data == "[DONE]":
                                saw_done = True
                                break

                            try:
                                chunk = json.loads(data)
                            except json.JSONDecodeError:
                                malformed_data = True
                                continue

                            if isinstance(chunk, dict) and chunk.get("error"):
                                error_occurred = True
                                status_code = 502
                                upstream_error = chunk
                                upstream_error_size = len(data.encode("utf-8"))
                                anthropic_error = _translated_chat_error(chunk, status_code)
                                yield _anthropic_error_event(anthropic_error, status_code)
                                sse_error = True
                                break

                            if chunk.get("usage"):
                                saw_usage = True
                                total_output_tokens = chunk["usage"].get("completion_tokens", 0)
                                total_cache_read_input_tokens = (chunk["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                                total_input_tokens = chunk["usage"].get("prompt_tokens", 0) - total_cache_read_input_tokens

                            is_empty_chunk = is_gemini and is_empty_gemini_chat_chunk(chunk)
                            if not is_empty_chunk:
                                saw_real_output = True

                            if buffering:
                                pending_chunks.append(chunk)
                                if is_empty_chunk and len(pending_chunks) < 16:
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
                                events = translate_chunk_to_anthropic_events(outgoing, stream_state)
                                for event in events:
                                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

                    response.close()
                    response = None

                    if sse_error:
                        break

                    empty_finished_stream = is_gemini and not saw_real_output and saw_usage and saw_done and not malformed_data
                    if empty_finished_stream and buffering and empty_attempt < max_empty_retries:
                        print(
                            f"[Stream Anthropic] Empty Gemini stream for request {request_id}, "
                            f"retrying ({empty_attempt + 1}/{max_empty_retries})..."
                        )
                        failed_input_tokens += total_input_tokens
                        failed_output_tokens += total_output_tokens
                        failed_cache_read_tokens += total_cache_read_input_tokens
                        continue
                    if empty_finished_stream:
                        if not buffering:
                            print(f"[Stream Anthropic] Empty Gemini stream after buffer flush for request {request_id}")
                        else:
                            print(f"[Stream Anthropic] Empty Gemini stream exhausted retries for request {request_id}")
                        error_occurred = True
                        status_code = 502
                        anthropic_error = {
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": "Upstream Gemini stream ended without output or a finish reason.",
                            },
                        }
                        upstream_error_size = len(json.dumps(anthropic_error).encode("utf-8"))
                        yield _anthropic_error_event(anthropic_error, status_code)
                        break

                    for outgoing in pending_chunks:
                        response_chunks.append(outgoing)
                        events = translate_chunk_to_anthropic_events(outgoing, stream_state)
                        for event in events:
                            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    break

        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            error_occurred = True
            status_code = 504
            print(f"[Stream Anthropic] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
            anthropic_error = {"type": "error", "error": {"type": "api_error", "message": "Upstream connection failed"}}
            try:
                yield _anthropic_error_event(anthropic_error, status_code)
            except GeneratorExit:
                pass
        except GeneratorExit:
            error_occurred = True
            if anthropic_error is None:
                status_code = 499
            print(f"[Stream Anthropic] Client disconnected for request {request_id}")
        except Exception as e:
            error_occurred = True
            status_code = 500
            print(f"[Stream Anthropic] Error for request {request_id}: {type(e).__name__}: {e}")
            anthropic_error = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
            try:
                yield _anthropic_error_event(anthropic_error, status_code)
            except GeneratorExit:
                pass
        finally:
            if pending_response is not None:
                pending_response.cancel()
            if response is not None:
                response.close()

        total_input_tokens += failed_input_tokens
        total_output_tokens += failed_output_tokens
        total_cache_read_input_tokens += failed_cache_read_tokens
        duration = round(time.time() - start_time, 2)

        reconstructed_openai = reconstruct_openai_response_from_chunks(response_chunks)
        anthropic_response = anthropic_error or (
            translate_openai_to_anthropic(reconstructed_openai, final_openai_payload.get("model"))
            if reconstructed_openai else {}
        )
        if error_occurred and not anthropic_response:
            anthropic_response = {"error": {"type": "api_error", "message": "Stream interrupted"}}

        cache.complete_request(request_id, {
            "request_body": final_openai_payload,
            "response_body": anthropic_response,
            "upstream_response_body": upstream_error,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/messages",
            "status_code": status_code,
            "request_size": final_request_size,
            "response_size": upstream_error_size + sum(len(json.dumps(c)) for c in response_chunks),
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


handler = MessagesViaChatHandler()


def handle_translated_request(
    anthropic_payload: Dict,
    request_id: str,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
) -> Any:
    """Run one translated Messages request through the path handler."""
    ctx = RequestContext(
        request_id=request_id,
        start_time=start_time,
        original_model=original_model,
        translated_model=translated_model,
        payload=anthropic_payload,
        original_request_body=original_request_body,
        request_headers=request_headers or {},
        client_ip=client_ip,
        user_id=user_id,
    )
    return handler.handle(ctx)
