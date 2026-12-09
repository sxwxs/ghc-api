"""``/v1/embeddings`` route."""

import copy
import json
import time
import uuid

from flask import Blueprint, Response, jsonify, request

from ...auth.request_info import current_user_id, get_client_ip, redact_auth_headers
from ...copilot import upstream
from ...copilot.models import supports_embeddings_api, translate_model_name
from ...state import state
from ...storage.cache import cache
from ...storage.diagnostics import log_error_request


embeddings_bp = Blueprint("embeddings", __name__)


# Chat <-> Responses bridge and path handlers live in their dedicated modules.


@embeddings_bp.route("/v1/embeddings", methods=["POST"])
@embeddings_bp.route("/embeddings", methods=["POST"])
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
        user_id = current_user_id()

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
