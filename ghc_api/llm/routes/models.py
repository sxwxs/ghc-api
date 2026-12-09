"""``/v1/models`` routes: model listing, detail, and the full upstream catalog."""

from datetime import datetime
from typing import Dict

from flask import Blueprint, jsonify

from ...copilot.models import normalize_model_metadata
from ...state import state


models_bp = Blueprint("models", __name__)


# Chat <-> Responses bridge and path handlers live in their dedicated modules.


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
    from ...copilot import models as models_lib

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


@models_bp.route("/v1/models", methods=["GET"])
@models_bp.route("/models", methods=["GET"])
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


@models_bp.route("/v1/models/<path:model_id>", methods=["GET"])
@models_bp.route("/models/<path:model_id>", methods=["GET"])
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


@models_bp.route("/v1/models/full/", methods=["GET"], strict_slashes=False)
@models_bp.route("/models/full/", methods=["GET"], strict_slashes=False)
def list_models_full():
    try:
        _load_model_catalog()
        return jsonify(state.models)
    except Exception as e:
        return _model_catalog_error(e)


@models_bp.route("/v1/models/full/refresh", methods=["POST"])
@models_bp.route("/models/full/refresh", methods=["POST"])
def refresh_models_full():
    """Refresh the in-memory model cache and return the updated full listing."""
    from ...copilot import models as models_lib

    try:
        if not models_lib.fetch_models():
            return jsonify({"error": "Failed to fetch models from the Copilot API"}), 502
        return jsonify(state.models)
    except Exception as e:
        return jsonify({"error": str(e)}), 502
