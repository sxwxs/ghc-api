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
from typing import Dict, Generator, Optional, Union

import requests
from flask import Blueprint, Response, g, jsonify, request, stream_with_context

from ..lib.models import (
    decisions_upstream_path,
    get_model_max_prompt_images,
    is_configured_chat_completions_support_added,
    is_non_chat_model,
    supported_reasoning_efforts,
    supports_embeddings_api,
    supports_responses_api,
    systemone_upstream_path,
)
from ..lib import upstream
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
from ..search.webiq.client import LEGACY_OPTION_MESSAGE, pop_legacy_option

openai_bp = Blueprint('openai', __name__)


def _current_user_id() -> str:
    """Read user_id from flask.g; falls back to anonymous outside a request
    context (defensive — should never happen in production)."""
    return getattr(g, "user_id", "anonymous") or "anonymous"


from ..paths import responses_direct as _responses_direct_path  # noqa: E402
from ..paths import responses_via_chat as _responses_via_chat_path  # noqa: E402
from ..paths.responses_direct import (  # noqa: E402, F401
    _build_responses_stream_handler,
    _complete_responses_stream_error,
    _post_responses_request,
    _responses_error_event,
    _responses_keepalive,
    _start_responses_post,
    _stream_pending_responses_request,
    _wait_responses_response_with_keepalive,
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



def select_chat_path(translated_model: str) -> str:
    """Pick the upstream path for ``/v1/chat/completions``: ``via_responses`` or ``direct``."""
    return "via_responses" if _should_route_chat_completions_via_responses(translated_model) else "direct"


def select_responses_path(translated_model: str) -> Optional[str]:
    """Pick the upstream path for ``/v1/responses``: ``direct``, ``via_chat``, or ``None``."""
    if supports_responses_api(translated_model):
        return "direct"
    if gemini_responses_bridge.applies(translated_model):
        return "via_chat"
    return None


# Chat <-> Responses bridge and path handlers live in their dedicated modules.
from ..bridges.chat_via_responses import (  # noqa: E402, F401
    _chat_completion_chunk,
    _chat_completions_to_responses_payload,
    _chat_content_to_responses_content,
    _chat_tool_choice_to_responses_tool_choice,
    _chat_tools_to_responses_tools,
    _extract_responses_text,
    _extract_responses_tool_calls,
    _message_text,
    _model_reasoning_effort,
    _normalize_stream_tool_calls,
    _responses_to_chat_completion,
    _responses_usage_to_chat_usage,
    _tool_arguments_to_string,
)
from ..lib.responses_tools import (  # noqa: E402, F401
    filter_responses_web_search_tools as _filter_responses_web_search_tools,
    normalize_responses_tool_descriptions as _normalize_responses_tool_descriptions,
)
from ..paths import chat_direct as _chat_direct_path  # noqa: E402
from ..paths import chat_via_responses as _chat_via_responses_path  # noqa: E402
from ..paths.chat_direct import (  # noqa: E402, F401
    _encode_compact_json,
    _is_empty_gemini_chat_chunk,
    _post_chat_completions,
    _read_upstream_error_response,
    stream_chat_completions,
)
from ..paths.chat_via_responses import (  # noqa: E402, F401
    handle_chat_via_responses as chat_completions_via_responses,
    stream_chat_via_responses as stream_chat_completions_via_responses,
)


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
    from ..lib import models as models_lib

    if state.models is None and not models_lib.fetch_models():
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
    from ..lib import models as models_lib

    try:
        if not models_lib.fetch_models():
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
        upstream.ensure_copilot_token()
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
        headers = upstream.get_copilot_headers()
        headers["X-Initiator"] = "user"

        response, last_connection_error = upstream.post_with_retries(
            lambda: upstream.post(
                f"{upstream.get_copilot_base_url()}/embeddings",
                headers=headers,
                json=upstream_payload,
                timeout=state.upstream_read_timeout,
            ),
            request_id=request_id,
            endpoint="/v1/embeddings",
        )

        if last_connection_error is not None:
            attempts = max(0, state.max_connection_retries) + 1
            return jsonify({
                "error": f"Upstream connection error after {attempts} attempts: "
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
        upstream.ensure_copilot_token()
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
            from ..lib import models as models_lib
            models_lib.fetch_models()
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
        headers = upstream.get_copilot_headers()
        headers["X-Initiator"] = "user"

        response, last_connection_error = upstream.post_with_retries(
            lambda: upstream.post(
                f"{upstream.get_copilot_base_url()}{upstream_path}",
                headers=headers,
                json=upstream_payload,
                timeout=state.upstream_read_timeout,
            ),
            request_id=request_id,
            endpoint=endpoint_label,
        )

        if last_connection_error is not None:
            attempts = max(0, state.max_connection_retries) + 1
            return jsonify({
                "error": f"Upstream connection error after {attempts} attempts: "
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
        upstream.ensure_copilot_token()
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

        headers = upstream.get_copilot_headers(enable_vision)
        headers["X-Initiator"] = "agent" if is_agent_call else "user"

        via_responses = _should_route_chat_completions_via_responses(translated_model)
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


@openai_bp.route("/v1/responses", methods=["POST"])
@openai_bp.route("/responses", methods=["POST"])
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

        path = select_responses_path(translated_model)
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

        from ..lib.handler import RequestContext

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
