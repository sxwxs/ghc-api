"""Independent routes for config-driven OpenAI-compatible upstream proxies."""

from __future__ import annotations

import copy
import json
import time
import uuid
from datetime import datetime
from typing import Dict, Optional, Tuple

import requests
from flask import Blueprint, Response, g, jsonify, request

from ..auth import ANONYMOUS_USER_ID, redact_auth_headers, require_auth
from ..cache import cache
from ..model_metadata import normalize_model_metadata
from ..proxy import RETRY_HINT_HEADERS, ProxyRequestError, ProxyRuntime, rate_limit_headers
from ..proxy.quota import quota_manager
from ..proxy.config import (
    NON_STREAMING_APIS,
    ProxyApiConfig,
    ProxyModelApiConfig,
    ProxyModelConfig,
    ProxyProfileConfig,
)
from ..proxy.sse_anthropic_messages import ProxyAnthropicMessagesStreamHandler
from ..proxy.sse_chat_completions import ProxyChatCompletionsStreamHandler
from ..proxy.sse_responses import ProxyResponsesStreamHandler
from ..reasoning_carrier import strip_reasoning_carriers_from_messages_payload
from ..state import state
from ..utils import get_client_ip, responses_usage_counts


proxy_bp = Blueprint("configured_proxy", __name__)
proxy_runtime = ProxyRuntime()


@proxy_bp.before_request
def _proxy_auth_gate():
    """Protect only the independent /proxy namespace without changing legacy auth routing."""
    if not state.enable_auth:
        g.user_id = ANONYMOUS_USER_ID
        return None

    result = require_auth(request)
    if result.user_id is None:
        if request.path.endswith("/v1/messages"):
            return _error(
                result.error_message,
                result.error_code,
                result.http_status,
                api_name="messages",
            )
        return jsonify({
            "error": result.error_code,
            "message": result.error_message,
        }), result.http_status

    g.user_id = result.user_id
    return None


def _current_user_id() -> str:
    return getattr(g, "user_id", ANONYMOUS_USER_ID) or ANONYMOUS_USER_ID


def _error_payload(
    message: str,
    code: str,
    status: int,
    param: Optional[str] = None,
    api_name: Optional[str] = None,
) -> Dict:
    if api_name == "messages":
        if status == 401:
            error_type = "authentication_error"
        elif status == 403:
            error_type = "permission_error"
        elif status == 404:
            error_type = "not_found_error"
        elif status == 429:
            error_type = "rate_limit_error"
        elif status < 500:
            error_type = "invalid_request_error"
        else:
            error_type = "api_error"
        return {
            "type": "error",
            "error": {"type": error_type, "message": message},
        }

    error = {
        "message": message,
        "type": "invalid_request_error" if status < 500 else "proxy_error",
        "code": code,
    }
    if param:
        error["param"] = param
    return {"error": error}


def _with_client_headers(response: Response, client_headers: Optional[Dict[str, str]]) -> Response:
    for name, value in (client_headers or {}).items():
        response.headers[name] = value
    return response


def _error(
    message: str,
    code: str,
    status: int,
    param: Optional[str] = None,
    api_name: Optional[str] = None,
    client_headers: Optional[Dict[str, str]] = None,
):
    return _with_client_headers(jsonify(_error_payload(message, code, status, param, api_name)), client_headers), status


def _quota_error(message: str, api_name: Optional[str], client_headers: Optional[Dict[str, str]]):
    """429 returned before any upstream call, with a shared quota_exceeded code."""
    if api_name == "messages":
        payload = {
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": message,
                "code": "quota_exceeded",
            },
        }
    else:
        payload = {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "quota_exceeded",
            }
        }
    return _with_client_headers(jsonify(payload), client_headers), 429


def _resolve_target(
    profile_name: str,
    api_name: str,
    model_id: str,
) -> Optional[Tuple[ProxyProfileConfig, ProxyApiConfig, ProxyModelConfig, ProxyModelApiConfig]]:
    profile = proxy_runtime.registry.get_profile(profile_name)
    if profile is None:
        return None
    resolved = profile.resolve(api_name, model_id)
    if resolved is None:
        return None
    api, model, model_api = resolved
    return profile, api, model, model_api


def _rewrite_non_stream_model(result, public_model: str, rewrite: bool):
    if rewrite and isinstance(result, dict) and "model" in result:
        result = dict(result)
        result["model"] = public_model
    return result


def _usage_for_api(api_name: str, result) -> Tuple[int, int, int, int]:
    if not isinstance(result, dict):
        return 0, 0, 0, 0
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0, 0
    # OpenAI-style input/prompt token counts include cached tokens; return the
    # uncached slice so all upstreams share the Anthropic-style semantics.
    if api_name == "responses":
        counts = responses_usage_counts(usage)
        return (
            counts["input_tokens"],
            counts["output_tokens"],
            counts["cache_creation_input_tokens"],
            counts["cache_read_input_tokens"],
        )
    if api_name == "messages":
        return (
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            usage.get("cache_creation_input_tokens", 0),
            usage.get("cache_read_input_tokens", 0),
        )
    if api_name == "systemone":
        # The decision API reports flat token counts and has no cache tiers.
        # Output tokens are the scoring tokens only; they are often 0.
        return (
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            0,
            0,
        )
    cached = (usage.get("prompt_tokens_details", {}) or {}).get("cached_tokens", 0)
    return (
        usage.get("prompt_tokens", 0) - cached,
        usage.get("completion_tokens", 0),
        0,
        cached,
    )


def _cache_non_stream(
    request_id: str,
    endpoint: str,
    profile_name: str,
    api_name: str,
    original_model: str,
    translated_model: str,
    original_request_body: Dict,
    upstream_payload: Dict,
    request_headers: Dict,
    client_ip: str,
    user_id: str,
    status_code: int,
    result,
    request_size: int,
    response_size: int,
    duration: float,
    record_fields: Optional[Dict] = None,
) -> None:
    if status_code < 400:
        input_tokens, output_tokens, cache_creation, cache_read = _usage_for_api(api_name, result)
    else:
        input_tokens, output_tokens, cache_creation, cache_read = 0, 0, 0, 0
    cache.add_request(request_id, {
        **(record_fields or {}),
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": upstream_payload,
        "response_body": result,
        "model": original_model,
        "translated_model": translated_model if translated_model != original_model else None,
        "endpoint": endpoint,
        "status_code": status_code,
        "request_size": request_size,
        "response_size": response_size,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "duration": duration,
        "user_id": user_id,
        "upstream_provider": "configured_proxy",
        "upstream_profile": profile_name,
        "upstream_api": api_name,
    })


def _handle_proxy_request(profile_name: str, api_name: str):
    start_time = time.time()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error(
            "Request body must be a JSON object.", "invalid_json", 400,
            api_name=api_name,
        )

    original_model = payload.get("model")
    if not isinstance(original_model, str) or not original_model:
        return _error(
            "The 'model' field is required.", "missing_model", 400, "model",
            api_name=api_name,
        )

    target = _resolve_target(profile_name, api_name, original_model)
    if target is None:
        profile = proxy_runtime.registry.get_profile(profile_name)
        if profile is None:
            if proxy_runtime.registry.last_error:
                return _error(
                    "The configured proxy is unavailable because its private configuration is invalid.",
                    "proxy_config_error", 503, api_name=api_name,
                )
            return _error(
                "Configured proxy profile not found.", "proxy_not_found", 404,
                api_name=api_name,
            )
        return _error(
            f"Model '{original_model}' does not support this endpoint in the configured proxy profile.",
            "unsupported_model",
            400,
            "model",
            api_name=api_name,
        )

    profile, api, model, model_api = target
    client_headers: Dict[str, str] = {}
    dynamic_headers: Dict[str, str] = {}
    for binding in api.header_bindings:
        supplied = request.headers.get(binding.client_name)
        if supplied is None:
            value = str(uuid.uuid4())
        else:
            try:
                parsed = uuid.UUID(supplied)
            except ValueError:
                return _error("Configured header must be a UUID v4.", "invalid_header_value", 400, api_name=api_name)
            if parsed.version != 4:
                return _error("Configured header must be a UUID v4.", "invalid_header_value", 400, api_name=api_name)
            value = str(parsed)
        client_headers[binding.client_name] = value
        dynamic_headers[binding.upstream_name] = value

    original_request_body = copy.deepcopy(payload)
    if api_name == "messages":
        # Reasoning carriers are ghc-api's own thinking signatures (from the
        # Responses and Chat Completions translations). A native Anthropic
        # upstream would reject them as forged, e.g. after a session switches
        # from a translated model to a configured Claude model.
        payload, removed_carriers = strip_reasoning_carriers_from_messages_payload(payload)
        if removed_carriers:
            print(f"[Configured Proxy] Removed {removed_carriers} reasoning carrier block(s) before forwarding")
    request_id = str(uuid.uuid4())
    omitted_header_names = {name.lower() for name in client_headers}
    if profile.auth.type == "header_command":
        omitted_header_names.add(profile.auth.header.lower())
    request_headers = {
        name: value for name, value in redact_auth_headers(dict(request.headers)).items()
        if name.lower() not in omitted_header_names
    }
    client_ip = get_client_ip(request)
    user_id = _current_user_id()
    use_streaming = bool(payload.get("stream", False))
    if use_streaming and api_name in NON_STREAMING_APIS:
        return _error(
            "This API does not support streaming responses.",
            "unsupported_stream",
            400,
            "stream",
            api_name=api_name,
            client_headers=client_headers,
        )
    api_paths = {
        "responses": "responses",
        "chat_completions": "chat/completions",
        "messages": "messages",
        "systemone": "systemone",
    }
    endpoint = f"/proxy/{profile_name}/v1/{api_paths[api_name]}"

    reservation = quota_manager.reserve(profile, model.quota_cost)
    if not reservation.allowed:
        message = (
            "Upstream quota information is unavailable."
            if reservation.reason == "unavailable"
            else "Upstream quota is insufficient for this request."
        )
        return _quota_error(message, api_name, client_headers)

    try:
        upstream = proxy_runtime.post(
            profile=profile,
            api=api,
            model=model,
            model_api=model_api,
            payload=payload,
            stream=use_streaming,
            dynamic_headers=dynamic_headers,
            client_anthropic_betas=(
                tuple(request.headers.getlist("anthropic-beta")) if api.forward_anthropic_beta else ()
            ),
            request_id=request_id,
        )
    except ProxyRequestError as exc:
        # A read timeout means the upstream got the request and may bill it.
        if not isinstance(exc.__cause__, requests.exceptions.ReadTimeout):
            quota_manager.refund(profile.name, reservation.receipt)
        print(f"[Configured Proxy] Request {request_id} could not start: {exc}")
        return _error(
            "Configured upstream request could not be started.",
            "upstream_unavailable",
            503,
            api_name=api_name,
            client_headers=client_headers,
        )

    response = upstream.response
    if not (200 <= response.status_code < 300):
        quota_manager.refund(profile.name, reservation.receipt)
    upstream_payload = upstream.payload
    translated_model = upstream_payload.get("model")
    if not isinstance(translated_model, str) or not translated_model:
        translated_model = original_model
    request_size = len(json.dumps(upstream_payload).encode("utf-8"))
    record_fields: Dict = {}
    if upstream.rate_limit_retry is not None:
        record_fields["upstream_rate_limit_retry"] = upstream.rate_limit_retry

    if use_streaming and response.ok:
        content_length = response.headers.get("Content-Length")
        content_type = response.headers.get("Content-Type", "")
        if content_length == "0":
            response.close()
            return _error(
                "The configured upstream returned an empty streaming response.",
                "empty_upstream_response", 502, api_name=api_name, client_headers=client_headers,
            )
        if "text/event-stream" not in content_type.lower():
            response.close()
            return _error(
                "The configured upstream did not return an event stream.",
                "invalid_upstream_stream", 502, api_name=api_name, client_headers=client_headers,
            )

        common = {
            "response": response,
            "request_id": request_id,
            "request_size": request_size,
            "start_time": start_time,
            "original_model": original_model,
            "translated_model": translated_model,
            "request_body_for_cache": upstream_payload,
            "original_request_body": original_request_body,
            "request_headers": request_headers,
            "client_ip": client_ip,
            "user_id": user_id,
            "endpoint": endpoint,
            "profile_name": profile_name,
            "public_model": original_model,
            "rewrite_model": api.response_model == "public",
            "record_fields": record_fields,
        }
        if api_name == "responses":
            return _with_client_headers(ProxyResponsesStreamHandler(**common).stream(), client_headers)
        if api_name == "messages":
            return _with_client_headers(ProxyAnthropicMessagesStreamHandler(**common).stream(), client_headers)
        return _with_client_headers(ProxyChatCompletionsStreamHandler(**common).stream(), client_headers)

    duration = round(time.time() - start_time, 2)
    response_content = response.content
    response_size = len(response_content)
    if not response.ok:
        upstream_limit_headers = rate_limit_headers(response.headers)
        if upstream_limit_headers:
            record_fields["upstream_rate_limit_headers"] = upstream_limit_headers
        # Let clients that honor it wait as long as the upstream asked.
        for name in RETRY_HINT_HEADERS:
            if name in upstream_limit_headers:
                client_headers[name] = upstream_limit_headers[name]

    if response.ok and not response_content:
        response.close()
        result = _error_payload(
            "The configured upstream returned an empty response body.",
            "empty_upstream_response",
            502,
            api_name=api_name,
        )
        _cache_non_stream(
            request_id, endpoint, profile_name, api_name, original_model,
            translated_model, original_request_body, upstream_payload, request_headers, client_ip,
            user_id, 502, result, request_size, 0, duration, record_fields,
        )
        return _with_client_headers(jsonify(result), client_headers), 502

    try:
        result = response.json()
        result_is_json = True
    except ValueError:
        result = response.text
        result_is_json = False

    if response.ok and result_is_json:
        result = _rewrite_non_stream_model(
            result, original_model, api.response_model == "public"
        )

    _cache_non_stream(
        request_id, endpoint, profile_name, api_name, original_model,
        translated_model, original_request_body, upstream_payload, request_headers, client_ip,
        user_id, response.status_code, result, request_size, response_size, duration, record_fields,
    )

    if result_is_json:
        return _with_client_headers(Response(
            json.dumps(result, ensure_ascii=False),
            status=response.status_code,
            content_type=response.headers.get("Content-Type", "application/json"),
        ), client_headers)
    return _with_client_headers(Response(
        response_content,
        status=response.status_code,
        content_type=response.headers.get("Content-Type", "text/plain"),
    ), client_headers)


@proxy_bp.route("/proxy/<profile_name>/v1/responses", methods=["POST"])
def proxy_responses(profile_name: str):
    return _handle_proxy_request(profile_name, "responses")


@proxy_bp.route("/proxy/<profile_name>/v1/chat/completions", methods=["POST"])
def proxy_chat_completions(profile_name: str):
    return _handle_proxy_request(profile_name, "chat_completions")


@proxy_bp.route("/proxy/<profile_name>/v1/messages", methods=["POST"])
def proxy_messages(profile_name: str):
    return _handle_proxy_request(profile_name, "messages")


@proxy_bp.route("/proxy/<profile_name>/v1/systemone", methods=["POST"])
def proxy_systemone(profile_name: str):
    """Decision/System One passthrough (Microsoft-Decision-1 and compatible models)."""
    return _handle_proxy_request(profile_name, "systemone")


def _model_data(
    profile_name: str,
    profile: ProxyProfileConfig,
    model: ProxyModelConfig,
    include_profile: bool = False,
) -> Optional[Dict]:
    supported_endpoints = []
    if model.api_config("responses") is not None and "responses" in profile.apis:
        supported_endpoints.append("/responses")
    if model.api_config("chat_completions") is not None and "chat_completions" in profile.apis:
        supported_endpoints.append("/chat/completions")
    if model.api_config("messages") is not None and "messages" in profile.apis:
        supported_endpoints.append("/messages")
    if model.api_config("systemone") is not None and "systemone" in profile.apis:
        supported_endpoints.append("/systemone")
    if not supported_endpoints:
        return None

    data = {
        "id": model.id,
        "object": "model",
        "type": "model",
        "created": 0,
        "created_at": datetime.utcfromtimestamp(0).isoformat() + "Z",
        "owned_by": "configured-proxy",
        "display_name": model.display_name,
        "model_type": "decision" if supported_endpoints == ["/systemone"] else "chat",
        "streaming": False if supported_endpoints == ["/systemone"] else None,
        "supported_endpoints": supported_endpoints,
        "reasoning": model.reasoning,
        "input": list(model.input_types),
        "context_window": model.context_window,
        "max_output_tokens": model.max_output_tokens,
    }
    data.update(normalize_model_metadata(data))
    if include_profile:
        data["profile"] = profile_name
        data["base_url"] = f"/proxy/{profile_name}/v1"
        # Publish only client-facing rules the built-in Chat needs.
        messages_api = profile.apis.get("messages")
        if messages_api and model.api_config("messages") and messages_api.header_bindings:
            data["request_headers"] = {"/messages": [
                {"name": binding.client_name, "value_type": binding.value_type}
                for binding in messages_api.header_bindings
            ]}
    return data


@proxy_bp.route("/proxy/models", methods=["GET"])
def proxy_model_catalog():
    """List configured-proxy models across profiles for first-party clients."""
    snapshot = proxy_runtime.registry.snapshot()
    if not snapshot.profiles and proxy_runtime.registry.last_error:
        return _error(
            "Configured proxy models are unavailable because the private configuration is invalid.",
            "proxy_config_error",
            503,
        )

    models = []
    for profile_name, profile in snapshot.profiles.items():
        for model in profile.models.values():
            data = _model_data(profile_name, profile, model, include_profile=True)
            if data is not None:
                models.append(data)
    return jsonify({"object": "list", "data": models, "has_more": False})


@proxy_bp.route("/proxy/<profile_name>/v1/models", methods=["GET"])
@proxy_bp.route("/proxy/<profile_name>/v1/models/<path:model_id>", methods=["GET"])
def proxy_models(profile_name: str, model_id: Optional[str] = None):
    profile = proxy_runtime.registry.get_profile(profile_name)
    if profile is None:
        if proxy_runtime.registry.last_error:
            return _error("The configured proxy is unavailable because its private configuration is invalid.", "proxy_config_error", 503)
        return _error("Configured proxy profile not found.", "proxy_not_found", 404)

    if model_id is not None:
        model = profile.models.get(model_id)
        data = _model_data(profile_name, profile, model) if model is not None else None
        if data is None:
            return _error(f"Model '{model_id}' not found.", "model_not_found", 404, param="model")
        return jsonify(data)

    models = []
    for model in profile.models.values():
        data = _model_data(profile_name, profile, model)
        if data is not None:
            models.append(data)

    return jsonify({"object": "list", "data": models, "has_more": False})
