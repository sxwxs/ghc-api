"""Direct Anthropic Messages path handler (``/v1/messages`` -> Copilot ``/v1/messages``).

Handles native Anthropic forwarding with Copilot field filtering, thinking
token adjustments, pre-response keepalive pings, leaked tool-call recovery,
web-search fallback, and orphaned ``tool_result`` cleanup.
"""

from __future__ import annotations

import copy
import json
import queue
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests
from flask import Response, jsonify, stream_with_context

from .. import anthropic_web_search_fallback as web_search_fallback
from ..anthropic_web_search_fallback import (
    apply_web_search_fallback,
    has_web_search_tool,
    is_web_search_unsupported_error,
)
from ..cache import cache
from ..counters import counters
from ..lib import upstream
from ..lib.handler import PathHandler, PreparedRequest, RequestContext
from ..paths.messages_via_chat import (
    _anthropic_error_event,
    _anthropic_messages_have_vision,
    _anthropic_ping_event,
    _parse_response_body,
    _wait_anthropic_response_with_ping,
)
from ..sse import (
    AnthropicDirectStreamHandler,
    AnthropicDirectStreamHandlerWithRecovery,
)
from ..sse.keepalive import BackgroundResult
from ..state import state
from ..utils import (
    extract_orphaned_tool_use_ids,
    is_orphaned_tool_result_error,
    log_connection_retry,
    log_error_request,
    log_tool_result_cleanup,
    remove_orphaned_tool_results,
)


COPILOT_SUPPORTED_FIELDS = {
    "model", "messages", "max_tokens", "system", "metadata",
    "stop_sequences", "stream", "temperature", "top_p", "top_k",
    "tools", "tool_choice", "thinking", "service_tier", "output_config",
}


def _remove_scope_from_ephemeral_cache_control(block: Dict) -> None:
    """Remove 'scope' key from a block's cache_control if type is 'ephemeral'."""
    cc = block.get("cache_control")
    if cc and isinstance(cc, dict) and cc.get("type") == "ephemeral" and "scope" in cc:
        print(f"[DirectAnthropic] Removing `scope` from cache_control in content block: {cc}")
        cc.pop("scope")
        counters.incr("mod.cache_control_scope_removal")

def _remove_scope_from_cache_control_in_payload(payload: Dict) -> None:
    """Remove 'scope' from ephemeral cache_control in tools, message content blocks and system prompt blocks."""
    # Handle tool definitions
    for tool in payload.get("tools", []):
        if isinstance(tool, dict):
            _remove_scope_from_ephemeral_cache_control(tool)

    # Handle system prompt blocks
    system = payload.get("system")
    if isinstance(system, list):
        for block in system:
            if isinstance(block, dict):
                _remove_scope_from_ephemeral_cache_control(block)

    # Handle message content blocks
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    _remove_scope_from_ephemeral_cache_control(block)

def filter_payload_for_copilot(payload: Dict) -> Dict:
    """Filter payload to only include fields supported by Copilot's Anthropic API."""
    filtered = {}
    unsupported_fields = []

    for key, value in payload.items():
        if key in COPILOT_SUPPORTED_FIELDS:
            filtered[key] = copy.deepcopy(value)
        else:
            unsupported_fields.append(key)

    if unsupported_fields:
        print(f"[DirectAnthropic] Filtered unsupported fields: {', '.join(unsupported_fields)}")
        counters.incr("mod.unsupported_field_filter")

    # Remove scope from ephemeral cache_control in tools, messages, and system prompt
    _remove_scope_from_cache_control_in_payload(filtered)

    return filtered

def adjust_max_tokens_for_thinking(payload: Dict) -> Dict:
    """Adjust max_tokens if thinking is enabled.

    According to Anthropic docs, max_tokens must be greater than thinking.budget_tokens.
    """
    thinking = payload.get("thinking")
    if not thinking:
        return payload

    budget_tokens = thinking.get("budget_tokens")
    if not budget_tokens:
        return payload

    max_tokens = payload.get("max_tokens", 0)
    if max_tokens <= budget_tokens:
        response_buffer = min(16384, budget_tokens)
        new_max_tokens = budget_tokens + response_buffer
        print(f"[DirectAnthropic] Adjusted max_tokens: {max_tokens} → {new_max_tokens} (thinking.budget_tokens={budget_tokens})")
        counters.incr("mod.thinking_max_tokens_adjust")
        return {**payload, "max_tokens": new_max_tokens}

    return payload

def get_anthropic_headers(enable_vision: bool = False) -> Dict[str, str]:
    """Get headers for direct Anthropic API requests to Copilot."""
    headers = upstream.get_copilot_headers(enable_vision)
    headers["anthropic-version"] = "2023-06-01"
    return headers

def _direct_anthropic_stream_handler_cls():
    return (
        AnthropicDirectStreamHandlerWithRecovery
        if state.enable_tool_call_recovery
        else AnthropicDirectStreamHandler
    )

def _start_direct_anthropic_post(headers: Dict, payload: Dict, stream: bool):
    return BackgroundResult(lambda: upstream.post(
        f"{upstream.get_copilot_base_url()}/v1/messages",
        headers=headers,
        json=payload,
        timeout=state.upstream_read_timeout,
        stream=stream,
    ), label="messages")

def _complete_direct_anthropic_stream_cache(
    request_id: str,
    request_body: Dict,
    response_body,
    status_code: int,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    user_id: str,
) -> None:
    duration = round(time.time() - start_time, 2)
    cache.complete_request(request_id, {
        "request_body": request_body,
        "response_body": response_body,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/messages",
        "status_code": status_code,
        "request_size": request_size,
        "response_size": len(json.dumps(response_body)),
        "input_tokens": 0,
        "output_tokens": 0,
        "duration": duration,
        "user_id": user_id,
    })

def _stream_pending_direct_anthropic_request(
    pending_response,
    headers: Dict,
    anthropic_payload: Dict,
    current_payload: Dict,
    filtered_payload: Dict,
    filtered_request_size: int,
    request_id: str,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
    cleanup_log_entry=None,
    attempt: int = 0,
    conn_attempt: int = 0,
) -> Response:
    """Continue a direct Anthropic stream after the first upstream call idles.

    The route has already waited one keepalive interval for response headers.
    Returning this ``Response`` commits to SSE semantics and keeps the client
    alive while the upstream response object is still pending.
    """
    cache.start_request(request_id, {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": filtered_payload,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": "/v1/messages",
        "request_size": filtered_request_size,
        "user_id": user_id,
        "started_at": start_time,
    })

    def generate() -> Generator[str, None, None]:
        nonlocal cleanup_log_entry
        active_payload = current_payload
        active_filtered_payload = filtered_payload
        active_request_size = filtered_request_size
        active_pending = pending_response
        last_response = None
        last_response_body = None

        try:
            cache.update_request_state(request_id, cache.STATE_SENDING)

            max_retries = 3
            for active_attempt in range(attempt, max_retries + 1):
                if active_attempt != attempt:
                    active_filtered_payload = filter_payload_for_copilot(active_payload)
                    active_filtered_payload = adjust_max_tokens_for_thinking(active_filtered_payload)
                    active_request_size = len(json.dumps(active_filtered_payload))
                    cache.update_request_state(
                        request_id,
                        cache.STATE_SENDING,
                        request_body=active_filtered_payload,
                        request_size=active_request_size,
                    )
                    active_pending = None

                connection_retries = state.max_connection_retries
                first_conn_attempt = conn_attempt if active_attempt == attempt else 0
                last_connection_error = None

                for active_conn_attempt in range(first_conn_attempt, connection_retries + 1):
                    try:
                        if active_pending is None:
                            active_pending = _start_direct_anthropic_post(
                                headers,
                                active_filtered_payload,
                                stream=True,
                            )
                            response = yield from _wait_anthropic_response_with_ping(active_pending)
                        else:
                            response = yield from _wait_anthropic_response_with_ping(
                                active_pending,
                                emit_initial_ping=True,
                            )
                        active_pending = None

                        if response.ok:
                            handler_cls = _direct_anthropic_stream_handler_cls()
                            handler = handler_cls(
                                response=response,
                                request_id=request_id,
                                request_size=active_request_size,
                                start_time=start_time,
                                original_model=original_model,
                                translated_model=translated_model,
                                request_body_for_cache=active_filtered_payload,
                                original_request_body=original_request_body,
                                request_headers=request_headers,
                                client_ip=client_ip,
                                user_id=user_id,
                            )
                            handler._cache_seeded = True
                            yield from handler._generate()
                            return

                        last_connection_error = None
                        break
                    except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
                        active_pending = None
                        last_connection_error = e
                        log_connection_retry(request_id, "/v1/messages", active_conn_attempt, connection_retries, e)
                        upstream.ensure_copilot_token()
                        if active_conn_attempt < connection_retries:
                            print(f"[Direct Anthropic] Connection error (attempt {active_conn_attempt + 1}/{connection_retries + 1}) for request {request_id}: {type(e).__name__}: {e}")
                            time.sleep(min(2 ** active_conn_attempt, 8))
                            continue
                        print(f"[Direct Anthropic] Connection error (final attempt) for request {request_id}: {type(e).__name__}: {e}")

                if last_connection_error is not None:
                    last_response_body = {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": f"Upstream connection error after {connection_retries + 1} attempts: {type(last_connection_error).__name__}",
                        },
                    }
                    _complete_direct_anthropic_stream_cache(
                        request_id,
                        active_filtered_payload,
                        last_response_body,
                        504,
                        active_request_size,
                        start_time,
                        original_model,
                        translated_model,
                        user_id,
                    )
                    yield _anthropic_error_event(last_response_body, 504)
                    return

                last_response = response
                response_text = response.text
                log_error_request("/v1/messages", active_payload, response_text, response.status_code, client_ip)
                last_response_body = _parse_response_body(response)

                if (state.enable_web_search_proxy and
                        has_web_search_tool(active_payload) and
                        is_web_search_unsupported_error(response.status_code, response_text)):
                    print(f"[Direct Anthropic] Web search unsupported, applying search proxy fallback for request {request_id}")
                    active_payload = apply_web_search_fallback(active_payload, state.web_search_proxy_endpoint)
                    continue

                if is_orphaned_tool_result_error(response.status_code, response_text):
                    orphaned_ids = extract_orphaned_tool_use_ids(response_text)
                    if orphaned_ids:
                        print(f"[Direct Anthropic] Attempt {active_attempt + 1}: Found orphaned tool_result IDs: {orphaned_ids}")

                        if cleanup_log_entry is None:
                            cleanup_log_entry = {
                                "request_id": request_id,
                                "original_request": anthropic_payload,
                                "error_response": response_text,
                                "error_status_code": response.status_code,
                                "orphaned_ids": orphaned_ids,
                            }
                        else:
                            cleanup_log_entry["orphaned_ids"].extend(orphaned_ids)

                        cleaned_messages = remove_orphaned_tool_results(
                            active_payload.get("messages", []), orphaned_ids
                        )
                        active_payload = dict(active_payload)
                        active_payload["messages"] = cleaned_messages
                        print(f"[Direct Anthropic] Retrying with cleaned messages...")
                        continue

                _complete_direct_anthropic_stream_cache(
                    request_id,
                    active_filtered_payload,
                    last_response_body,
                    response.status_code,
                    active_request_size,
                    start_time,
                    original_model,
                    translated_model,
                    user_id,
                )
                yield _anthropic_error_event(last_response_body, response.status_code)
                return

            if cleanup_log_entry is not None and last_response is not None:
                cleanup_log_entry["modified_request"] = active_payload
                cleanup_log_entry["final_status_code"] = last_response.status_code
                cleanup_log_entry["final_response"] = last_response.text
                log_tool_result_cleanup(cleanup_log_entry)

            if last_response is not None:
                _complete_direct_anthropic_stream_cache(
                    request_id,
                    active_filtered_payload,
                    last_response_body,
                    last_response.status_code,
                    active_request_size,
                    start_time,
                    original_model,
                    translated_model,
                    user_id,
                )
                yield _anthropic_error_event(last_response_body, last_response.status_code)
                return

        except GeneratorExit:
            cache.cancel_request(request_id)
            return
        except Exception as e:
            print(f"[Direct Anthropic] Error while waiting for upstream stream for request {request_id}: {type(e).__name__}: {e}")
            response_body = {
                "type": "error",
                "error": {"type": "api_error", "message": str(e)},
            }
            _complete_direct_anthropic_stream_cache(
                request_id,
                active_filtered_payload,
                response_body,
                500,
                active_request_size,
                start_time,
                original_model,
                translated_model,
                user_id,
            )
            try:
                yield _anthropic_error_event(response_body, 500)
            except GeneratorExit:
                cache.cancel_request(request_id)
                return

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

def handle_direct_anthropic_request(anthropic_payload: Dict, request_id: str, start_time: float,
                                     original_model: str, translated_model: str, original_request_body: Dict = None,
                                     request_headers: Dict = None,
                                     client_ip: str = None,
                                     user_id: str = "anonymous") -> Response:
    """Handle request using direct Anthropic API (no translation needed)."""

    # Check for vision content
    enable_vision = _anthropic_messages_have_vision(anthropic_payload.get("messages", []))

    # Agent/user check for X-Initiator header
    is_agent_call = any(
        msg.get("role") == "assistant"
        for msg in anthropic_payload.get("messages", [])
    )

    headers = get_anthropic_headers(enable_vision)
    headers["X-Initiator"] = "agent" if is_agent_call else "user"

    max_retries = 3
    current_payload = anthropic_payload
    cleanup_log_entry = None

    for attempt in range(max_retries + 1):
        # Filter and adjust payload for Copilot
        filtered_payload = filter_payload_for_copilot(current_payload)
        filtered_payload = adjust_max_tokens_for_thinking(filtered_payload)
        filtered_request_size = len(json.dumps(filtered_payload))

        # Non-streaming request
        connection_retries = state.max_connection_retries
        last_connection_error = None
        use_streaming = filtered_payload.get("stream")
        for conn_attempt in range(connection_retries + 1):
            try:
                if use_streaming and state.sse_keepalive_interval > 0:
                    pending_response = _start_direct_anthropic_post(
                        headers,
                        filtered_payload,
                        stream=True,
                    )
                    try:
                        response = pending_response.get(timeout=state.sse_keepalive_interval)
                    except queue.Empty:
                        return _stream_pending_direct_anthropic_request(
                            pending_response=pending_response,
                            headers=headers,
                            anthropic_payload=anthropic_payload,
                            current_payload=current_payload,
                            filtered_payload=filtered_payload,
                            filtered_request_size=filtered_request_size,
                            request_id=request_id,
                            start_time=start_time,
                            original_model=original_model,
                            translated_model=translated_model,
                            original_request_body=original_request_body,
                            request_headers=request_headers,
                            client_ip=client_ip,
                            user_id=user_id,
                            cleanup_log_entry=cleanup_log_entry,
                            attempt=attempt,
                            conn_attempt=conn_attempt,
                        )
                else:
                    response = upstream.post(
                        f"{upstream.get_copilot_base_url()}/v1/messages",
                        headers=headers,
                        json=filtered_payload,
                        timeout=state.upstream_read_timeout,
                        stream=use_streaming
                    )
                if use_streaming and response.ok:
                    handler_cls = _direct_anthropic_stream_handler_cls()
                    return handler_cls(
                        response=response,
                        request_id=request_id,
                        request_size=filtered_request_size,
                        start_time=start_time,
                        original_model=original_model,
                        translated_model=translated_model,
                        request_body_for_cache=filtered_payload,
                        original_request_body=original_request_body,
                        request_headers=request_headers,
                        client_ip=client_ip,
                        user_id=user_id,
                    ).stream()
                last_connection_error = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
                last_connection_error = e
                log_connection_retry(request_id, "/v1/messages", conn_attempt, connection_retries, e)
                upstream.ensure_copilot_token()  # Refresh token in case it's a token expiration issue
                if conn_attempt < connection_retries:
                    print(f"[Direct Anthropic] Connection error (attempt {conn_attempt + 1}/{connection_retries + 1}) for request {request_id}: {type(e).__name__}: {e}")
                    time.sleep(min(2 ** conn_attempt, 8))
                    continue
                else:
                    print(f"[Direct Anthropic] Connection error (final attempt) for request {request_id}: {type(e).__name__}: {e}")

        if last_connection_error is not None:
            error_body = json.dumps({"type": "error", "error": {"type": "api_error", "message": f"Upstream connection error after {connection_retries + 1} attempts: {type(last_connection_error).__name__}"}})
            return Response(error_body, status=504, mimetype="application/json")

        duration = round(time.time() - start_time, 2)

        if response.ok:
            anthropic_response = response.json()

            # Cache the request/response
            usage = anthropic_response.get("usage", {})
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": filtered_payload,
                "response_body": anthropic_response,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/messages",
                "status_code": response.status_code,
                "request_size": filtered_request_size,
                "response_size": len(json.dumps(anthropic_response)),
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
                "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
                "duration": duration,
                "user_id": user_id,
            })

            if cleanup_log_entry is not None:
                cleanup_log_entry["modified_request"] = current_payload
                cleanup_log_entry["final_status_code"] = response.status_code
                cleanup_log_entry["final_response"] = anthropic_response
                log_tool_result_cleanup(cleanup_log_entry)

            return jsonify(anthropic_response)
        else:
            log_error_request("/v1/messages", current_payload, response.text, response.status_code, client_ip)
            usage = {}
            try:
                anthropic_response = response.json()
            except:
                anthropic_response = response.text
            cache.add_request(request_id, {
                "request_headers": request_headers,
                "client_ip": client_ip,
                "original_request_body": original_request_body,
                "request_body": filtered_payload,
                "response_body": anthropic_response,
                "model": original_model,
                "translated_model": translated_model if translated_model != original_model else None,
                "endpoint": "/v1/messages",
                "status_code": response.status_code,
                "request_size": filtered_request_size,
                "response_size": len(json.dumps(anthropic_response)),
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "duration": duration,
                "user_id": user_id,
            })

            # Handle web search unsupported error with proxy fallback
            if (state.enable_web_search_proxy and
                    has_web_search_tool(current_payload) and
                    is_web_search_unsupported_error(response.status_code, response.text)):
                print(f"[Direct Anthropic] Web search unsupported, applying search proxy fallback for request {request_id}")
                current_payload = apply_web_search_fallback(current_payload, state.web_search_proxy_endpoint)
                continue

            # Handle orphaned tool_result error with retry
            if is_orphaned_tool_result_error(response.status_code, response.text):
                orphaned_ids = extract_orphaned_tool_use_ids(response.text)
                if orphaned_ids:
                    print(f"[Direct Anthropic] Attempt {attempt + 1}: Found orphaned tool_result IDs: {orphaned_ids}")

                    if cleanup_log_entry is None:
                        cleanup_log_entry = {
                            "request_id": request_id,
                            "original_request": anthropic_payload,
                            "error_response": response.text,
                            "error_status_code": response.status_code,
                            "orphaned_ids": orphaned_ids,
                        }
                    else:
                        cleanup_log_entry["orphaned_ids"].extend(orphaned_ids)

                    cleaned_messages = remove_orphaned_tool_results(
                        current_payload.get("messages", []), orphaned_ids
                    )
                    current_payload = dict(current_payload)
                    current_payload["messages"] = cleaned_messages
                    print(f"[Direct Anthropic] Retrying with cleaned messages...")
                    continue

    # Final failure after all retries
    if cleanup_log_entry is not None:
        cleanup_log_entry["modified_request"] = current_payload
        cleanup_log_entry["final_status_code"] = response.status_code
        cleanup_log_entry["final_response"] = response.text
        log_tool_result_cleanup(cleanup_log_entry)

    return Response(response.text, status=response.status_code, mimetype="application/json")


class MessagesDirectHandler(PathHandler):
    """Serve ``/v1/messages`` directly through Copilot's native ``/v1/messages``."""

    endpoint = "/v1/messages"
    log_prefix = "[Direct Anthropic]"
    max_recovery_attempts = 3

    def handle(self, ctx: RequestContext) -> Any:
        return handle_direct_anthropic_request(
            ctx.payload,
            ctx.request_id,
            ctx.start_time,
            ctx.original_model,
            ctx.translated_model,
            original_request_body=ctx.original_request_body,
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            user_id=ctx.user_id,
        )


handler = MessagesDirectHandler()
