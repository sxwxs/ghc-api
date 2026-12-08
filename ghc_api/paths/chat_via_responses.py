"""OpenAI Chat Completions -> OpenAI Responses path handler.

Serves ``POST /v1/chat/completions`` for models that Copilot exposes only
through ``/v1/responses``. Inherits non-streaming orchestration, retries, and
recording from :class:`ghc_api.lib.handler.PathHandler`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Generator, Optional, Tuple

import requests
from flask import Response, jsonify, stream_with_context

from ..bridges.chat_via_responses import (
    ResponsesToChatStreamTranslator,
    _chat_completions_to_responses_payload,
    _responses_to_chat_completion,
)
from ..cache import cache
from ..counters import counters
from ..lib import upstream
from ..lib.handler import PathHandler, PreparedRequest, RequestContext
from ..lib.responses_tools import (
    filter_responses_web_search_tools,
    normalize_responses_tool_descriptions,
)
from ..perf_stats import is_output_event
from ..sse.keepalive import KEEPALIVE, iter_lines_with_keepalive
from ..state import state
from ..utils import log_error_request, responses_usage_counts


class ChatViaResponsesHandler(PathHandler):
    """Serve ``/v1/chat/completions`` through Copilot's ``/v1/responses``."""

    endpoint = "/v1/chat/completions"
    retry_endpoint = "/v1/chat/completions (responses compat)"
    log_prefix = "[OpenAI Compat]"
    max_recovery_attempts = 0

    def prepare_upstream(self, ctx: RequestContext) -> PreparedRequest:
        responses_payload = _chat_completions_to_responses_payload(ctx.payload)
        if ctx.payload.get("stream"):
            responses_payload["stream"] = True

        normalize_responses_tool_descriptions(responses_payload)
        filter_responses_web_search_tools(responses_payload, ctx.translated_model, ctx.request_id)

        headers = ctx.extra["upstream_headers"]
        request_size = ctx.extra["request_size"]
        return PreparedRequest(
            body_for_cache=ctx.payload,
            request_size=request_size,
            send=lambda stream, h=headers, p=responses_payload: upstream.post(
                f"{upstream.get_copilot_base_url()}/v1/responses",
                headers=h,
                json=p,
                stream=stream,
                timeout=state.upstream_read_timeout,
            ),
            headers=headers,
            meta={"responses_payload": responses_payload},
        )

    def format_success(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        responses_body = response.json()
        result = _responses_to_chat_completion(responses_body, ctx.original_model)
        usage_counts = responses_usage_counts(
            responses_body.get("usage") if isinstance(responses_body, dict) else None
        )
        return jsonify(result), {
            "response_body": result,
            "response_size": len(json.dumps(result)),
            **usage_counts,
        }

    def format_upstream_error(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        responses_payload = prepared.meta["responses_payload"]
        log_error_request(
            "/v1/chat/completions", responses_payload, response.text, response.status_code, ctx.client_ip
        )
        try:
            result = response.json()
        except Exception:
            result = response.text
        return (
            Response(response.text, status=response.status_code, mimetype="application/json"),
            {
                "response_body": result,
                "response_size": len(response.text),
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )

    def handle_stream(self, ctx: RequestContext) -> Any:
        prepared = self.prepare_upstream(ctx)
        response, err, attempts = self.send_with_retries(ctx, prepared, stream=True)
        if err is not None:
            return self.format_transport_error(ctx, prepared, err, attempts)

        assert response is not None
        if not response.ok:
            flask_resp, extra = self.format_upstream_error(ctx, prepared, response)
            self._record(ctx, prepared, response.status_code, extra)
            return flask_resp

        return stream_chat_via_responses(
            response=response,
            request_id=ctx.request_id,
            request_body=ctx.extra.get("request_body", ""),
            request_size=prepared.request_size,
            start_time=ctx.start_time,
            original_model=ctx.original_model,
            translated_model=ctx.translated_model,
            chat_payload=ctx.payload,
            responses_payload=prepared.meta["responses_payload"],
            original_request_body=ctx.original_request_body,
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            user_id=ctx.user_id,
            cache_obj=self.cache_target(),
        )


def stream_chat_via_responses(
    response: requests.Response,
    request_id: str,
    request_body: Any,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    chat_payload: Dict,
    responses_payload: Dict,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
    cache_obj: Any = None,
) -> Response:
    """Translate a streaming Responses API result back to Chat Completions SSE."""
    target_cache = cache if cache_obj is None else cache_obj
    target_cache.start_request(request_id, {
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
        translator = ResponsesToChatStreamTranslator(f"chatcmpl-{request_id}", original_model)
        status_code = response.status_code
        error_occurred = False
        output_started = False

        try:
            target_cache.update_request_state(request_id, cache.STATE_SENDING)

            if not response.ok:
                error_occurred = True
                error_text = response.text
                if error_text:
                    try:
                        translator.response_data = response.json()
                    except Exception:
                        translator.response_data = {"error": error_text}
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
                        target_cache.update_request_state(request_id, cache.STATE_RECEIVING)

                    event_type = event.get("type", "")
                    if "ping" in event_type:
                        counters.incr("ping_received")

                    chunks, error_payload = translator.translate_event(event)
                    for chunk in chunks:
                        yield f"data: {json.dumps(chunk)}\n\n"
                    if error_payload is not None:
                        error_occurred = True
                        status_code = 500
                        yield f"data: {json.dumps({'error': error_payload})}\n\n"
                        break

                if not error_occurred:
                    yield "data: [DONE]\n\n"

        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            error_occurred = True
            status_code = 504
            translator.response_data = {"error": f"Upstream connection error: {type(e).__name__}"}
            print(f"[Stream Chat via Responses] Upstream timeout/connection error for request {request_id}: {type(e).__name__}")
        except GeneratorExit:
            error_occurred = True
            status_code = 499
        except Exception as e:
            error_occurred = True
            status_code = 500
            translator.response_data = {"error": str(e)}
            print(f"[Stream Chat via Responses] Error for request {request_id}: {type(e).__name__}: {e}")
            try:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            except GeneratorExit:
                status_code = 499

        duration = round(time.time() - start_time, 2)
        response_data = translator.final_response_body(error_occurred)

        target_cache.complete_request(request_id, {
            "request_body": chat_payload,
            "response_body": response_data,
            "model": original_model,
            "translated_model": translated_model if translated_model != original_model else None,
            "endpoint": "/v1/chat/completions",
            "status_code": status_code,
            "request_size": request_size,
            "response_size": sum(len(json.dumps(c)) for c in translator.response_chunks),
            "input_tokens": translator.input_tokens,
            "output_tokens": translator.output_tokens,
            "cache_creation_input_tokens": translator.cache_creation_input_tokens,
            "cache_read_input_tokens": translator.cache_read_input_tokens,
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


handler = ChatViaResponsesHandler()


def handle_chat_via_responses(
    payload: Dict,
    headers: Dict,
    request_id: str,
    request_body: Any,
    request_size: int,
    start_time: float,
    original_model: str,
    translated_model: str,
    original_request_body: Dict = None,
    request_headers: Dict = None,
    client_ip: str = None,
    user_id: str = "anonymous",
) -> Any:
    """Entry point matching the legacy route signature."""
    ctx = RequestContext(
        request_id=request_id,
        start_time=start_time,
        original_model=original_model,
        translated_model=translated_model,
        payload=payload,
        original_request_body=original_request_body,
        request_headers=request_headers or {},
        client_ip=client_ip,
        user_id=user_id,
        extra={
            "upstream_headers": headers,
            "request_body": request_body,
            "request_size": request_size,
        },
    )
    return handler.handle(ctx)
