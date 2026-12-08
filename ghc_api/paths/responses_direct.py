"""OpenAI Responses direct path handler (``/v1/responses`` -> Copilot ``/v1/responses``).

Owns the Responses execution pipeline: pre-header keepalive grace, streaming
via :class:`OpenAIResponsesStreamHandler`, early-failure retries, connection
retries, and opt-in encrypted-content recovery.
"""

from __future__ import annotations

import json
import queue
import time
from typing import Any, Callable, Dict, Generator, Optional

import requests
from flask import Response, jsonify, stream_with_context

from ..bridges import responses_via_chat as gemini_responses_bridge
from ..cache import cache
from ..counters import counters
from ..lib import upstream
from ..lib.handler import PathHandler, RequestContext
from ..sse import OpenAIResponsesStreamHandler, RetryingResponsesResponse
from ..sse.keepalive import BackgroundResult, KEEPALIVE, wait_result_with_keepalive
from ..state import state
from ..utils import (
    is_encrypted_content_error,
    is_encrypted_content_parse_error,
    log_connection_retry,
    log_error_request,
    remove_encrypted_content_items,
    responses_usage_counts,
)


def _post_responses_request(headers: Dict, payload: Dict, stream: bool):
    """POST to native Responses, or through the experimental Gemini bridge."""
    if gemini_responses_bridge.applies(payload.get("model")):
        from . import responses_via_chat as _via_chat
        return _via_chat.post(
            upstream.get_copilot_base_url(), headers, payload, stream, state.upstream_read_timeout,
        )
    return upstream.post(
        f"{upstream.get_copilot_base_url()}/v1/responses",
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
            upstream.ensure_copilot_token()
            retry_headers = upstream.get_copilot_headers(enable_vision)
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
                        headers = upstream.get_copilot_headers(enable_vision)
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
                    upstream.ensure_copilot_token()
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


def handle_responses_request(
    payload: Dict[str, Any],
    headers: Dict[str, str],
    request_id: str,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Any,
    request_headers: Dict[str, str],
    client_ip: Optional[str],
    user_id: str,
    enable_vision: bool,
    *,
    post_fn: Optional[Callable[[Dict, Dict, bool], requests.Response]] = None,
) -> Any:
    """Execute one OpenAI Responses request (streaming or non-streaming)."""
    active_post = _post_responses_request if post_fn is None else post_fn
    start_post = (
        _start_responses_post
        if post_fn is None
        else (lambda h, p: BackgroundResult(lambda: active_post(h, p, True), label="responses"))
    )
    # Non-streaming request
    connection_retries = max(0, state.max_connection_retries)
    last_connection_error = None
    use_streaming = payload.get("stream", False)
    response = None
    conn_attempt = 0
    encrypted_content_retry_attempted = False

    if use_streaming and state.sse_keepalive_interval > 0:
        request_size = len(json.dumps(payload))
        pending_response = start_post(headers, payload)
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
                response = active_post(headers, payload, use_streaming)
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
            upstream.ensure_copilot_token()  # Refresh token in case it's a token expiration issue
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



class ResponsesDirectHandler(PathHandler):
    """Serve ``/v1/responses`` natively against Copilot's ``/v1/responses``."""

    endpoint = "/v1/responses"
    log_prefix = "[Responses API]"

    def post_upstream(self, headers: Dict, payload: Dict, stream: bool) -> requests.Response:
        return upstream.post(
            f"{upstream.get_copilot_base_url()}/v1/responses",
            headers=headers,
            json=payload,
            stream=stream,
            timeout=state.upstream_read_timeout,
        )

    def handle(self, ctx: RequestContext) -> Any:
        return handle_responses_request(
            payload=ctx.payload,
            headers=ctx.extra["upstream_headers"],
            request_id=ctx.request_id,
            start_time=ctx.start_time,
            original_model=ctx.original_model,
            translated_model=ctx.translated_model,
            original_request_body=ctx.original_request_body,
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            user_id=ctx.user_id,
            enable_vision=ctx.extra["enable_vision"],
        )


handler = ResponsesDirectHandler()
