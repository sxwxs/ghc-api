"""``/v1/systemone`` and ``/v1/decisions`` decision-model routes."""

import copy
import json
import time
import uuid

from flask import Blueprint, Response, jsonify, request

from ...auth.request_info import current_user_id, get_client_ip, redact_auth_headers
from ...copilot import upstream
from ...copilot.models import decisions_upstream_path, systemone_upstream_path, translate_model_name
from ...state import state
from ...storage.cache import cache
from ...storage.diagnostics import log_error_request
from ..common.responses_payload import responses_usage_counts


decisions_bp = Blueprint("decisions", __name__)


# Chat <-> Responses bridge and path handlers live in their dedicated modules.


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


@decisions_bp.route("/v1/systemone", methods=["POST"])
@decisions_bp.route("/systemone", methods=["POST"])
def systemone():
    """System One decision API passthrough to Copilot (Microsoft-Decision-1)."""
    return _decision_passthrough("systemone")


@decisions_bp.route("/v1/decisions", methods=["POST"])
@decisions_bp.route("/decisions", methods=["POST"])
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
        user_id = current_user_id()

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
            from ...copilot import models as models_lib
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
