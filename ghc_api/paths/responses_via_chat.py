"""OpenAI Responses -> OpenAI Chat Completions path handler (Gemini bridge).

Serves ``POST /v1/responses`` for Gemini models that Copilot exposes only
through ``/chat/completions``. Translates via ``ghc_api.bridges.responses_via_chat``
and reuses the Responses streaming/retry/keepalive pipeline from
:class:`ghc_api.paths.responses_direct.ResponsesDirectHandler`.
"""

from __future__ import annotations

from typing import Any, Dict

import requests
from flask import jsonify

from ..bridges import responses_via_chat as bridge
from ..lib import upstream
from ..lib.handler import RequestContext
from ..state import state
from .responses_direct import ResponsesDirectHandler, handle_responses_request


def post(base_url: str, headers: Dict, payload: Dict, stream: bool, timeout: float):
    """Send a Responses payload to Chat Completions; return a Responses-shaped adapter."""
    chat_payload, out_headers = bridge.prepare_chat_request(headers, payload)
    response = upstream.post(
        f"{base_url}/chat/completions",
        headers=out_headers,
        json=chat_payload,
        stream=stream,
        timeout=timeout,
    )
    return bridge.ChatCompletionResponsesAdapter(response, payload)


class ResponsesViaChatHandler(ResponsesDirectHandler):
    """Serve ``/v1/responses`` for Gemini through Copilot's ``/chat/completions``."""

    endpoint = "/v1/responses"
    log_prefix = "[Responses->Chat]"

    def post_upstream(self, headers: Dict, payload: Dict, stream: bool) -> requests.Response:
        return post(
            upstream.get_copilot_base_url(),
            headers,
            payload,
            stream,
            state.upstream_read_timeout,
        )

    def handle(self, ctx: RequestContext) -> Any:
        bridge_error = bridge.validation_error(ctx.payload)
        if bridge_error:
            return jsonify(bridge_error), 400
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


handler = ResponsesViaChatHandler()
