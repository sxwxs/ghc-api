"""``/v1/responses`` route: common rewrites and path selection."""

import copy
import json
import time
import uuid
from typing import Optional

from flask import Blueprint, jsonify, request

from ...analytics.counters import counters
from ...auth.request_info import current_user_id, get_client_ip, redact_auth_headers
from ...copilot import upstream
from ...copilot.models import (
    get_model_max_prompt_images,
    supports_responses_api,
    translate_model_name,
)
from ...search.webiq.client import LEGACY_OPTION_MESSAGE, pop_legacy_option
from ...state import state
from ..common.image_trim import trim_excess_responses_images
from ..common.responses_payload import (
    filter_responses_web_search_tools as _filter_responses_web_search_tools,
    normalize_responses_tool_descriptions as _normalize_responses_tool_descriptions,
)
from ..paths.chat_via_responses.bridge import _model_reasoning_effort
from ..paths.responses_direct import handler as _responses_direct_path
from ..paths.responses_via_chat import (
    bridge as via_chat_bridge,
    handler as _responses_via_chat_path,
)


responses_bp = Blueprint("responses", __name__)


# Chat <-> Responses bridge and path handlers live in their dedicated modules.


def select_path(translated_model: str) -> Optional[str]:
    """Pick the upstream path for ``/v1/responses``: ``direct``, ``via_chat``, or ``None``."""
    if supports_responses_api(translated_model):
        return "direct"
    if via_chat_bridge.applies(translated_model):
        return "via_chat"
    return None


@responses_bp.route("/v1/responses", methods=["POST"])
@responses_bp.route("/responses", methods=["POST"])
def responses():
    """Handle native Responses and Gemini's Chat Completions compatibility path."""
    try:
        start_time = time.time()
        upstream.ensure_copilot_token()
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
        user_id = current_user_id()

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

        path = select_path(translated_model)
        if path is None:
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

        headers = upstream.get_copilot_headers(enable_vision)
        _normalize_responses_tool_descriptions(payload)
        if path == "direct":
            _filter_responses_web_search_tools(payload, translated_model, request_id)

        from ..common.handler import RequestContext

        ctx = RequestContext(
            request_id=request_id,
            start_time=start_time,
            original_model=original_model,
            translated_model=translated_model,
            payload=payload,
            original_request_body=original_request_body,
            request_headers=request_headers,
            client_ip=client_ip,
            user_id=user_id,
            extra={"upstream_headers": headers, "enable_vision": enable_vision},
        )
        if path == "via_chat":
            return _responses_via_chat_path.handler.handle(ctx)
        return _responses_direct_path.handler.handle(ctx)

    except Exception as e:
        return jsonify({"error": str(e)}), 500
