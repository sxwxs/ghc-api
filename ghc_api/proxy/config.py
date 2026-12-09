"""Configuration loading for isolated, config-driven upstream proxies."""

from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

from ..auth.request_info import is_credential_header_name
from ..settings import get_config_dir


SUPPORTED_APIS = frozenset({"responses", "chat_completions", "messages", "systemone"})
# APIs that never produce an SSE stream. The decision API answers in a single
# non-streaming JSON body, so a client 'stream' flag is rejected rather than
# forwarded to an upstream that would reject it with an opaque 422.
NON_STREAMING_APIS = frozenset({"systemone"})
MODEL_REQUEST_MODES = frozenset({"preserve", "omit", "upstream"})
MODEL_RESPONSE_MODES = frozenset({"preserve", "public"})
AUTH_TYPES = frozenset({"none", "bearer_env", "bearer_command", "header_command"})
AFFINITY_SCOPES = frozenset({"proxy", "model"})
PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ENV_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+$")
# Structural/hop-by-hop names a binding must never take over. Credential names
# are rejected separately through auth.is_credential_header_name(), so the two
# lists cannot drift apart.
DYNAMIC_HEADER_FORBIDDEN = frozenset({
    "host", "content-type", "content-length", "transfer-encoding", "connection",
    "keep-alive", "te", "trailer", "upgrade", "expect",
})


class ProxyConfigError(ValueError):
    """Raised when the private proxy configuration is invalid."""


@dataclass(frozen=True)
class ProxyAuthConfig:
    type: str = "none"
    env: Optional[str] = None
    command: Tuple[str, ...] = ()
    cache_ttl_seconds: int = 300
    command_timeout_seconds: int = 30
    header: str = "Authorization"

    def fingerprint(self) -> Tuple:
        return (
            self.type,
            self.env,
            self.command,
            self.cache_ttl_seconds,
            self.command_timeout_seconds,
            self.header,
        )


@dataclass(frozen=True)
class ProxyAffinityConfig:
    enabled: bool = False
    response_header: str = ""
    request_header: str = ""
    scope: str = "model"
    persist: bool = True


@dataclass(frozen=True)
class ProxyQuotaConfig:
    command: Tuple[str, ...]
    refresh_interval_seconds: int = 3600
    command_timeout_seconds: int = 30
    min_remaining: float = 0.0

    def fingerprint(self) -> Tuple:
        # A change to anything else (interval, min_remaining, quota_cost) must
        # not clear the ledger or force a re-fetch.
        return (self.command, self.command_timeout_seconds)


@dataclass(frozen=True)
class ProxyHeaderBinding:
    client_name: str
    upstream_name: str
    value_type: str


# No known client waits longer than this for response headers (the Anthropic
# and OpenAI SDK default request timeout), so a longer wait cannot help it.
RATE_LIMIT_RETRY_MAX_TOTAL_WAIT_SECONDS = 600


@dataclass(frozen=True)
class ProxyRateLimitRetryConfig:
    """Retry one exactly matched upstream error before anything reaches the client."""

    status_code: int
    # (path segments, expected value) pairs; every pair must match the JSON body.
    body_match: Tuple[Tuple[Tuple[str, ...], object], ...]
    max_retries: int = 8
    initial_delay_seconds: float = 5.0
    max_delay_seconds: float = 60.0
    max_total_wait_seconds: float = 210.0
    honor_retry_after: bool = True


@dataclass(frozen=True)
class ProxyApiConfig:
    name: str
    upstream_url: str
    timeout_seconds: int = 180
    max_connection_retries: int = 0
    request_model: str = "preserve"
    response_model: str = "preserve"
    headers: Dict[str, str] = field(default_factory=dict)
    header_bindings: Tuple[ProxyHeaderBinding, ...] = ()
    # Messages only: add the client's anthropic-beta tokens to the configured
    # ones, because a beta-gated body field is invalid without its token.
    forward_anthropic_beta: bool = False
    rate_limit_retry: Optional[ProxyRateLimitRetryConfig] = None


@dataclass(frozen=True)
class ProxyModelApiConfig:
    enabled: bool = True
    upstream_model: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProxyModelConfig:
    id: str
    display_name: str
    headers: Dict[str, str] = field(default_factory=dict)
    apis: Dict[str, ProxyModelApiConfig] = field(default_factory=dict)
    reasoning: bool = False
    input_types: Tuple[str, ...] = ("text",)
    context_window: int = 128000
    max_output_tokens: int = 16384
    quota_cost: Optional[float] = None

    def api_config(self, api_name: str) -> Optional[ProxyModelApiConfig]:
        value = self.apis.get(api_name)
        if value is None or not value.enabled:
            return None
        return value


@dataclass(frozen=True)
class ProxyProfileConfig:
    name: str
    auth: ProxyAuthConfig
    headers: Dict[str, str]
    affinity: ProxyAffinityConfig
    apis: Dict[str, ProxyApiConfig]
    models: Dict[str, ProxyModelConfig]
    quota: Optional[ProxyQuotaConfig] = None

    def resolve(self, api_name: str, model_id: str) -> Optional[Tuple[ProxyApiConfig, ProxyModelConfig, ProxyModelApiConfig]]:
        api_config = self.apis.get(api_name)
        model_config = self.models.get(model_id)
        if api_config is None or model_config is None:
            return None
        model_api = model_config.api_config(api_name)
        if model_api is None:
            return None
        return api_config, model_config, model_api


@dataclass(frozen=True)
class ProxyConfigSnapshot:
    profiles: Dict[str, ProxyProfileConfig] = field(default_factory=dict)


def get_proxy_config_path() -> Path:
    override = os.environ.get("GHC_API_PROXY_CONFIG")
    if override:
        return Path(os.path.abspath(os.path.expanduser(os.path.expandvars(override))))
    return Path(get_config_dir()) / "upstream-proxies.yaml"


def _require_mapping(value, field_name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProxyConfigError(f"'{field_name}' must be an object")
    return value


def _parse_bool(value, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ProxyConfigError(f"'{field_name}' must be a boolean")
    return value


def _parse_headers(value, field_name: str) -> Dict[str, str]:
    mapping = _require_mapping(value, field_name)
    headers: Dict[str, str] = {}
    for name, header_value in mapping.items():
        if not isinstance(name, str) or not name.strip():
            raise ProxyConfigError(f"'{field_name}' header names must be non-empty strings")
        normalized_name = name.strip()
        # Header names are case-insensitive, so two spellings are one header.
        if normalized_name.lower() in {existing.lower() for existing in headers}:
            raise ProxyConfigError(f"'{field_name}' contains duplicate header '{normalized_name}'")
        if not isinstance(header_value, str):
            raise ProxyConfigError(f"'{field_name}.{normalized_name}' must be a string")
        headers[normalized_name] = header_value
    return headers


def _parse_positive_int(value, default: int, field_name: str, allow_zero: bool = False) -> int:
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProxyConfigError(f"'{field_name}' must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        comparator = ">= 0" if allow_zero else "> 0"
        raise ProxyConfigError(f"'{field_name}' must be {comparator}")
    return value


def _parse_number(value, default, field_name: str, *, positive: bool) -> Optional[float]:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProxyConfigError(f"'{field_name}' must be a finite number")
    if positive and value <= 0:
        raise ProxyConfigError(f"'{field_name}' must be > 0")
    if not positive and value < 0:
        raise ProxyConfigError(f"'{field_name}' must be >= 0")
    return float(value)


def _parse_quota(value, field_name: str) -> Optional[ProxyQuotaConfig]:
    if value is None:
        return None
    raw = _require_mapping(value, field_name)
    command_value = raw.get("command")
    if (not isinstance(command_value, list) or not command_value
            or any(not isinstance(item, str) or not item for item in command_value)):
        raise ProxyConfigError(f"'{field_name}.command' must be a non-empty list of non-empty strings")
    return ProxyQuotaConfig(
        command=tuple(command_value),
        refresh_interval_seconds=_parse_positive_int(
            raw.get("refresh_interval_seconds"), 3600, f"{field_name}.refresh_interval_seconds"
        ),
        command_timeout_seconds=_parse_positive_int(
            raw.get("command_timeout_seconds"), 30, f"{field_name}.command_timeout_seconds"
        ),
        min_remaining=_parse_number(
            raw.get("min_remaining"), 0.0, f"{field_name}.min_remaining", positive=False
        ),
    )


def _parse_auth(value, field_name: str) -> ProxyAuthConfig:
    raw = _require_mapping(value, field_name)
    auth_type = raw.get("type", "none")
    if auth_type not in AUTH_TYPES:
        raise ProxyConfigError(f"'{field_name}.type' must be one of: {', '.join(sorted(AUTH_TYPES))}")

    env_name = raw.get("env")
    command_value = raw.get("command", [])
    if command_value is None:
        command_value = []
    if not isinstance(command_value, list) or any(not isinstance(item, str) or not item for item in command_value):
        raise ProxyConfigError(f"'{field_name}.command' must be a list of non-empty strings")

    if auth_type == "bearer_env":
        if not isinstance(env_name, str) or not ENV_VAR_RE.match(env_name):
            raise ProxyConfigError(f"'{field_name}.env' must be a valid environment variable name")
    elif env_name is not None and not isinstance(env_name, str):
        raise ProxyConfigError(f"'{field_name}.env' must be a string")

    if auth_type in ("bearer_command", "header_command") and not command_value:
        raise ProxyConfigError(f"'{field_name}.command' is required for {auth_type} auth")

    header = "Authorization"
    if auth_type == "header_command":
        header = raw.get("header")
        if not isinstance(header, str) or not HEADER_NAME_RE.fullmatch(header):
            raise ProxyConfigError(f"'{field_name}.header' must be a valid HTTP header name for header_command auth")

    return ProxyAuthConfig(
        type=auth_type,
        env=env_name,
        command=tuple(command_value),
        header=header,
        cache_ttl_seconds=_parse_positive_int(
            raw.get("cache_ttl_seconds"), 300, f"{field_name}.cache_ttl_seconds"
        ),
        command_timeout_seconds=_parse_positive_int(
            raw.get("command_timeout_seconds"), 30, f"{field_name}.command_timeout_seconds"
        ),
    )


def _parse_affinity(value, field_name: str) -> ProxyAffinityConfig:
    raw = _require_mapping(value, field_name)
    enabled = _parse_bool(raw.get("enabled", False), f"{field_name}.enabled")
    response_header = raw.get("response_header", "")
    request_header = raw.get("request_header", response_header)
    scope = raw.get("scope", "model")
    persist = _parse_bool(raw.get("persist", True), f"{field_name}.persist")

    if scope not in AFFINITY_SCOPES:
        raise ProxyConfigError(f"'{field_name}.scope' must be one of: {', '.join(sorted(AFFINITY_SCOPES))}")
    if enabled:
        if not isinstance(response_header, str) or not response_header.strip():
            raise ProxyConfigError(f"'{field_name}.response_header' is required when affinity is enabled")
        if not isinstance(request_header, str) or not request_header.strip():
            raise ProxyConfigError(f"'{field_name}.request_header' is required when affinity is enabled")

    return ProxyAffinityConfig(
        enabled=enabled,
        response_header=response_header,
        request_header=request_header,
        scope=scope,
        persist=persist,
    )


def _parse_header_bindings(value, field_name: str) -> Tuple[ProxyHeaderBinding, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProxyConfigError(f"'{field_name}' must be a list")
    bindings = []
    client_names = set()
    upstream_names = set()
    for index, item in enumerate(value):
        name = f"{field_name}[{index}]"
        raw = _require_mapping(item, name)
        client_name = raw.get("client_name")
        upstream_name = raw.get("upstream_name")
        for header_name, label in ((client_name, "client_name"), (upstream_name, "upstream_name")):
            if (not isinstance(header_name, str)
                    or not HEADER_NAME_RE.fullmatch(header_name)
                    or header_name.lower() in DYNAMIC_HEADER_FORBIDDEN
                    or is_credential_header_name(header_name)):
                raise ProxyConfigError(f"'{name}.{label}' must be a non-credential HTTP header name")
        if client_name.lower() == upstream_name.lower():
            raise ProxyConfigError(f"'{name}' must use different client and upstream header names")
        if (client_name.lower() in client_names or upstream_name.lower() in upstream_names
                or client_name.lower() in upstream_names or upstream_name.lower() in client_names):
            raise ProxyConfigError(f"'{field_name}' contains overlapping client or upstream header names")
        value_type = raw.get("value_type")
        if value_type != "uuid_v4":
            raise ProxyConfigError(f"'{name}.value_type' must be uuid_v4")
        client_names.add(client_name.lower())
        upstream_names.add(upstream_name.lower())
        bindings.append(ProxyHeaderBinding(client_name, upstream_name, value_type))
    return tuple(bindings)


_RATE_LIMIT_RETRY_KEYS = frozenset({
    "enabled", "match", "max_retries", "initial_delay_seconds", "max_delay_seconds",
    "max_total_wait_seconds", "honor_retry_after",
})
_RATE_LIMIT_MATCH_KEYS = frozenset({"status_code", "body"})


def _reject_unknown_keys(raw: dict, allowed: frozenset, field_name: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ProxyConfigError(
            f"'{field_name}' has unknown key(s): {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _parse_rate_limit_retry(value, field_name: str) -> Optional[ProxyRateLimitRetryConfig]:
    """Parse an opt-in retry rule. Typos are errors here, not silent defaults:
    a rule that matches more than intended would retry requests the upstream
    rejected for good."""
    if value is None:
        return None
    raw = _require_mapping(value, field_name)
    _reject_unknown_keys(raw, _RATE_LIMIT_RETRY_KEYS, field_name)
    # A disabled rule is still validated, so enabling it later cannot
    # invalidate the whole file.
    enabled = _parse_bool(raw.get("enabled", True), f"{field_name}.enabled")

    match = raw.get("match")
    if not isinstance(match, dict):
        raise ProxyConfigError(f"'{field_name}.match' is required and must be an object")
    _reject_unknown_keys(match, _RATE_LIMIT_MATCH_KEYS, f"{field_name}.match")
    status_code = match.get("status_code")
    if isinstance(status_code, bool) or not isinstance(status_code, int) or not 400 <= status_code <= 599:
        raise ProxyConfigError(f"'{field_name}.match.status_code' must be an HTTP error status (400-599)")
    body = match.get("body")
    if not isinstance(body, dict) or not body:
        raise ProxyConfigError(
            f"'{field_name}.match.body' must map at least one JSON path to its exact value"
        )
    body_match = []
    for path, expected in body.items():
        segments = tuple(path.split(".")) if isinstance(path, str) else ()
        if not segments or any(not segment for segment in segments):
            raise ProxyConfigError(
                f"'{field_name}.match.body' keys must be dotted JSON paths such as error.code"
            )
        if not isinstance(expected, (str, int, bool)):
            raise ProxyConfigError(
                f"'{field_name}.match.body.{path}' must be a string, integer or boolean"
            )
        body_match.append((segments, expected))

    initial_delay = _parse_number(
        raw.get("initial_delay_seconds"), 5.0, f"{field_name}.initial_delay_seconds", positive=True
    )
    max_delay = _parse_number(
        raw.get("max_delay_seconds"), 60.0, f"{field_name}.max_delay_seconds", positive=True
    )
    max_total_wait = _parse_number(
        raw.get("max_total_wait_seconds"), 210.0, f"{field_name}.max_total_wait_seconds", positive=True
    )
    if max_delay < initial_delay:
        raise ProxyConfigError(f"'{field_name}.max_delay_seconds' must be >= initial_delay_seconds")
    if max_total_wait > RATE_LIMIT_RETRY_MAX_TOTAL_WAIT_SECONDS:
        raise ProxyConfigError(
            f"'{field_name}.max_total_wait_seconds' must be <= {RATE_LIMIT_RETRY_MAX_TOTAL_WAIT_SECONDS}"
        )

    config = ProxyRateLimitRetryConfig(
        status_code=status_code,
        body_match=tuple(body_match),
        max_retries=_parse_positive_int(raw.get("max_retries"), 8, f"{field_name}.max_retries"),
        initial_delay_seconds=initial_delay,
        max_delay_seconds=max_delay,
        max_total_wait_seconds=max_total_wait,
        honor_retry_after=_parse_bool(raw.get("honor_retry_after", True), f"{field_name}.honor_retry_after"),
    )
    return config if enabled else None


def _validate_bindings_against_affinity(
    affinity: ProxyAffinityConfig,
    apis: Dict[str, ProxyApiConfig],
    field_name: str,
) -> None:
    """A binding must not shadow the profile's affinity header.

    Without this check an `upstream_name` equal to `affinity.request_header`
    would silently replace the stored affinity token with a per-request UUID."""
    if not affinity.enabled:
        return
    reserved = {
        header.strip().lower()
        for header in (affinity.request_header, affinity.response_header)
        if isinstance(header, str) and header.strip()
    }
    for api_name, api in apis.items():
        for index, binding in enumerate(api.header_bindings):
            for header_name, label in (
                (binding.client_name, "client_name"),
                (binding.upstream_name, "upstream_name"),
            ):
                if header_name.lower() in reserved:
                    raise ProxyConfigError(
                        f"'{field_name}.apis.{api_name}.header_bindings[{index}].{label}' must not reuse "
                        f"the profile affinity header '{header_name}'"
                    )


def _parse_apis(value, field_name: str) -> Dict[str, ProxyApiConfig]:
    raw_apis = _require_mapping(value, field_name)
    apis: Dict[str, ProxyApiConfig] = {}
    for api_name, raw_value in raw_apis.items():
        if api_name not in SUPPORTED_APIS:
            raise ProxyConfigError(
                f"Unsupported API '{api_name}' in '{field_name}'; supported APIs: {', '.join(sorted(SUPPORTED_APIS))}"
            )
        raw = _require_mapping(raw_value, f"{field_name}.{api_name}")
        if not _parse_bool(raw.get("enabled", True), f"{field_name}.{api_name}.enabled"):
            continue
        upstream_url = raw.get("upstream_url")
        if not isinstance(upstream_url, str) or not upstream_url.startswith(("http://", "https://")):
            raise ProxyConfigError(f"'{field_name}.{api_name}.upstream_url' must be an HTTP(S) URL")
        request_model = raw.get("request_model", "preserve")
        response_model = raw.get("response_model", "preserve")
        if request_model not in MODEL_REQUEST_MODES:
            raise ProxyConfigError(
                f"'{field_name}.{api_name}.request_model' must be one of: {', '.join(sorted(MODEL_REQUEST_MODES))}"
            )
        if response_model not in MODEL_RESPONSE_MODES:
            raise ProxyConfigError(
                f"'{field_name}.{api_name}.response_model' must be one of: {', '.join(sorted(MODEL_RESPONSE_MODES))}"
            )
        if api_name == "systemone" and request_model == "omit":
            # The decision API resolves the deployment from the request body, so
            # dropping 'model' would make every upstream call fail.
            raise ProxyConfigError(
                f"'{field_name}.{api_name}.request_model' must be 'preserve' or 'upstream'"
            )
        forward_anthropic_beta = _parse_bool(
            raw.get("forward_anthropic_beta", False), f"{field_name}.{api_name}.forward_anthropic_beta"
        )
        if forward_anthropic_beta and api_name != "messages":
            raise ProxyConfigError(
                f"'{field_name}.{api_name}.forward_anthropic_beta' is only supported for the messages API"
            )
        apis[api_name] = ProxyApiConfig(
            name=api_name,
            upstream_url=upstream_url,
            timeout_seconds=_parse_positive_int(
                raw.get("timeout_seconds"), 180, f"{field_name}.{api_name}.timeout_seconds"
            ),
            max_connection_retries=_parse_positive_int(
                raw.get("max_connection_retries"),
                0,
                f"{field_name}.{api_name}.max_connection_retries",
                allow_zero=True,
            ),
            request_model=request_model,
            response_model=response_model,
            headers=_parse_headers(raw.get("headers"), f"{field_name}.{api_name}.headers"),
            header_bindings=_parse_header_bindings(
                raw.get("header_bindings"), f"{field_name}.{api_name}.header_bindings"
            ),
            forward_anthropic_beta=forward_anthropic_beta,
            rate_limit_retry=_parse_rate_limit_retry(
                raw.get("rate_limit_retry"), f"{field_name}.{api_name}.rate_limit_retry"
            ),
        )
    if not apis:
        raise ProxyConfigError(f"'{field_name}' must enable at least one supported API")
    return apis


def _parse_model_apis(value, enabled_apis: Dict[str, ProxyApiConfig], field_name: str) -> Dict[str, ProxyModelApiConfig]:
    if value is None:
        return {name: ProxyModelApiConfig() for name in enabled_apis}

    raw_apis = _require_mapping(value, field_name)
    result: Dict[str, ProxyModelApiConfig] = {
        name: ProxyModelApiConfig() for name in enabled_apis
    }
    for api_name, raw_value in raw_apis.items():
        if api_name not in SUPPORTED_APIS:
            raise ProxyConfigError(f"Unsupported API '{api_name}' in '{field_name}'")
        if api_name not in enabled_apis:
            continue
        raw = _require_mapping(raw_value, f"{field_name}.{api_name}")
        enabled = _parse_bool(raw.get("enabled", True), f"{field_name}.{api_name}.enabled")
        upstream_model = raw.get("upstream_model")
        if upstream_model is not None and (not isinstance(upstream_model, str) or not upstream_model):
            raise ProxyConfigError(f"'{field_name}.{api_name}.upstream_model' must be null or a non-empty string")
        result[api_name] = ProxyModelApiConfig(
            enabled=enabled,
            upstream_model=upstream_model,
            headers=_parse_headers(raw.get("headers"), f"{field_name}.{api_name}.headers"),
        )
    return result


def _parse_models(value, enabled_apis: Dict[str, ProxyApiConfig], field_name: str) -> Dict[str, ProxyModelConfig]:
    raw_models = _require_mapping(value, field_name)
    if not raw_models:
        raise ProxyConfigError(f"'{field_name}' must define at least one model")

    models: Dict[str, ProxyModelConfig] = {}
    for model_id, raw_value in raw_models.items():
        if not isinstance(model_id, str) or not model_id.strip():
            raise ProxyConfigError(f"'{field_name}' model ids must be non-empty strings")
        raw = _require_mapping(raw_value, f"{field_name}.{model_id}")
        display_name = raw.get("display_name", model_id)
        if not isinstance(display_name, str) or not display_name:
            raise ProxyConfigError(f"'{field_name}.{model_id}.display_name' must be a non-empty string")
        input_types = raw.get("input", ["text"])
        if not isinstance(input_types, list) or not input_types or any(item not in ("text", "image") for item in input_types):
            raise ProxyConfigError(f"'{field_name}.{model_id}.input' must contain 'text' and/or 'image'")

        model_apis = _parse_model_apis(raw.get("apis"), enabled_apis, f"{field_name}.{model_id}.apis")
        for api_name, model_api in model_apis.items():
            if model_api.enabled and enabled_apis[api_name].request_model == "upstream" and not model_api.upstream_model:
                raise ProxyConfigError(
                    f"'{field_name}.{model_id}.apis.{api_name}.upstream_model' is required when request_model is upstream"
                )

        models[model_id] = ProxyModelConfig(
            id=model_id,
            display_name=display_name,
            headers=_parse_headers(raw.get("headers"), f"{field_name}.{model_id}.headers"),
            apis=model_apis,
            reasoning=_parse_bool(raw.get("reasoning", False), f"{field_name}.{model_id}.reasoning"),
            input_types=tuple(input_types),
            context_window=_parse_positive_int(
                raw.get("context_window"), 128000, f"{field_name}.{model_id}.context_window"
            ),
            max_output_tokens=_parse_positive_int(
                raw.get("max_output_tokens"), 16384, f"{field_name}.{model_id}.max_output_tokens"
            ),
            quota_cost=_parse_number(
                raw.get("quota_cost"), None, f"{field_name}.{model_id}.quota_cost", positive=True
            ),
        )
    return models


def parse_proxy_config(data) -> ProxyConfigSnapshot:
    root = _require_mapping(data, "root")
    raw_profiles = _require_mapping(root.get("proxies"), "proxies")
    profiles: Dict[str, ProxyProfileConfig] = {}

    for profile_name, raw_value in raw_profiles.items():
        if not isinstance(profile_name, str) or not PROFILE_NAME_RE.match(profile_name):
            raise ProxyConfigError("Proxy profile names may contain only letters, digits, '.', '_' and '-'")
        raw = _require_mapping(raw_value, f"proxies.{profile_name}")
        if not _parse_bool(raw.get("enabled", True), f"proxies.{profile_name}.enabled"):
            continue
        apis = _parse_apis(raw.get("apis"), f"proxies.{profile_name}.apis")
        affinity = _parse_affinity(raw.get("affinity"), f"proxies.{profile_name}.affinity")
        _validate_bindings_against_affinity(affinity, apis, f"proxies.{profile_name}")
        quota = _parse_quota(raw.get("quota"), f"proxies.{profile_name}.quota")
        models = _parse_models(raw.get("models"), apis, f"proxies.{profile_name}.models")
        if quota is None:
            for model_id, model in models.items():
                if model.quota_cost is not None:
                    raise ProxyConfigError(
                        f"'proxies.{profile_name}.models.{model_id}.quota_cost' requires "
                        f"a 'quota' block on the profile"
                    )
        profiles[profile_name] = ProxyProfileConfig(
            name=profile_name,
            auth=_parse_auth(raw.get("auth"), f"proxies.{profile_name}.auth"),
            headers=_parse_headers(raw.get("headers"), f"proxies.{profile_name}.headers"),
            affinity=affinity,
            apis=apis,
            models=models,
            quota=quota,
        )

    return ProxyConfigSnapshot(profiles=profiles)


class ProxyRegistry:
    """mtime-reloaded private config with last-known-good semantics."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or get_proxy_config_path()
        self._lock = threading.RLock()
        self._snapshot = ProxyConfigSnapshot()
        self._mtime_ns: Optional[int] = None
        self._last_error: Optional[str] = None
        self._loaded_once = False

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def _reload_if_needed(self) -> None:
        with self._lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                self._snapshot = ProxyConfigSnapshot()
                self._mtime_ns = None
                self._last_error = None
                self._loaded_once = True
                return
            except OSError as exc:
                self._last_error = f"Unable to stat private proxy configuration: {exc}"
                return

            if self._loaded_once and self._mtime_ns == stat.st_mtime_ns:
                return

            try:
                with self.path.open("r", encoding="utf-8") as f:
                    parsed = yaml.safe_load(f) or {}
                snapshot = parse_proxy_config(parsed)
            except (OSError, yaml.YAMLError, ProxyConfigError) as exc:
                self._last_error = f"Invalid private proxy configuration: {exc}"
                self._loaded_once = True
                self._mtime_ns = stat.st_mtime_ns
                print(f"[Configured Proxy] {self._last_error}")
                return

            self._snapshot = snapshot
            self._last_error = None
            self._loaded_once = True
            self._mtime_ns = stat.st_mtime_ns
            print(f"[Configured Proxy] Loaded {len(snapshot.profiles)} profile(s) from {self.path}")

    def get_profile(self, profile_name: str) -> Optional[ProxyProfileConfig]:
        self._reload_if_needed()
        with self._lock:
            return self._snapshot.profiles.get(profile_name)

    def snapshot(self) -> ProxyConfigSnapshot:
        self._reload_if_needed()
        with self._lock:
            return self._snapshot
