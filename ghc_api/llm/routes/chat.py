"""``/v1/chat/completions`` route: common rewrites and path selection."""

import copy
import time
import uuid

from flask import Blueprint, jsonify, request

from ...analytics.counters import counters
from ...auth.request_info import current_user_id, get_client_ip, redact_auth_headers
from ...copilot import upstream
from ...copilot.models import (
    chat_completions_model_support,
    get_model_max_prompt_images,
    is_configured_chat_completions_support_added,
    is_non_chat_model,
    supports_responses_api,
    translate_model_name,
)
from ...search.webiq.client import LEGACY_OPTION_MESSAGE, pop_legacy_option
from ...state import state
from ..common.image_trim import trim_excess_chat_images
from ..paths.chat_direct import handler as _chat_direct_path
from ..paths.chat_direct.handler import _encode_compact_json, stream_chat_completions
from ..paths.chat_via_responses.bridge import _model_reasoning_effort
from ..paths.chat_via_responses.handler import (
    handle_chat_via_responses as chat_completions_via_responses,
)


chat_bp = Blueprint("chat", __name__)


# Chat <-> Responses bridge and path handlers live in their dedicated modules.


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


def select_path(translated_model: str) -> str:
    """Pick the upstream path for ``/v1/chat/completions``: ``via_responses`` or ``direct``."""
    return "via_responses" if _should_route_chat_completions_via_responses(translated_model) else "direct"


@chat_bp.route("/v1/chat/completions", methods=["POST"])
@chat_bp.route("/chat/completions", methods=["POST"])
def chat_completions():
    """Handle chat completions (OpenAI format)"""
    try:
        start_time = time.time()
        upstream.ensure_copilot_token()
        payload = request.get_json()
        original_request_body = copy.deepcopy(payload)
        payload.pop("service_tier", None)
        request_id = str(uuid.uuid4())

        # Capture incoming request headers (auth values redacted before caching).
        request_headers = redact_auth_headers(dict(request.headers))
        client_ip = get_client_ip(request)
        user_id = current_user_id()

        # Get the original and translated model names
        original_model = payload.get("model", "unknown")
        translated_model = translate_model_name(original_model)

        # Update payload with translated model if different
        if translated_model != original_model:
            payload = dict(payload)
            payload["model"] = translated_model

        if is_non_chat_model(translated_model):
            return jsonify({"error": {
                "message": f"Model '{original_model}' is not a chat model. Use its advertised endpoints.",
                "type": "invalid_request_error",
                "code": "unsupported_model",
                "param": "model",
            }}), 400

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

        headers = upstream.get_copilot_headers(enable_vision)
        headers["X-Initiator"] = "agent" if is_agent_call else "user"

        via_responses = select_path(translated_model) == "via_responses"
        if not via_responses and "reasoning_effort" in payload:
            payload["reasoning_effort"] = _model_reasoning_effort(translated_model, payload["reasoning_effort"])

        request_body = _encode_compact_json(payload)
        request_size = len(request_body)

        if via_responses:
            return chat_completions_via_responses(
                payload, headers, request_id, request_body, request_size, start_time,
                original_model, translated_model, original_request_body, request_headers,
                client_ip=client_ip, user_id=user_id,
            )

        if payload.get("stream"):
            return stream_chat_completions(
                payload, headers, request_id, request_body, request_size, start_time,
                original_model, translated_model, original_request_body, request_headers,
                client_ip=client_ip, user_id=user_id,
            )

        return _chat_direct_path.handle_chat_direct(
            payload, headers, request_id, request_body, request_size, start_time,
            original_model, translated_model, original_request_body, request_headers,
            client_ip=client_ip, user_id=user_id,
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500
