"""Single definition of every ``config.yaml`` setting.

Every setting's key, default, group, documentation, validator, and whether it
can be changed at runtime live in :data:`SETTINGS`. Derived from this table:

- startup loading and validation (:func:`load_into_state`),
- the commented default ``config.yaml`` (:func:`render_default_config`),
- the ``/api/runtime-config`` GET/POST API (:func:`runtime_config_snapshot`,
  :func:`apply_runtime_update`),
- the settings table in ``docs/configuration.md`` (:func:`render_docs_section`).

``upstream-proxies.yaml`` stays separate (see ``ghc_api/proxy/config.py``)."""

from __future__ import annotations

import copy
import math
import os
import platform
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import yaml


def get_config_dir():
    """Get the config directory path based on an override or the OS default."""
    override = os.environ.get("GHC_API_CONFIG_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(os.path.expandvars(override)))
    if platform.system() == "Windows":
        return os.path.expandvars("%APPDATA%/ghc-api")
    return os.path.expanduser("~/.ghc-api")


# Default values (can be overridden by config file)
DEFAULT_COPILOT_VERSION = "0.26.7"
DEFAULT_API_VERSION = "2025-04-01"
DEFAULT_VSCODE_VERSION = "1.93.0"


# Default model mappings (will be replaced if config file includes model_mappings)
DEFAULT_MODEL_MAPPINGS = {
    "exact": {
        "opus": "claude-opus-4.8",
        "sonnet": "claude-sonnet-5",
        "haiku": "claude-haiku-4.5",
        "claude-opus-4-8": "claude-opus-4.8",
        "claude-opus-4-7": "claude-opus-4.7",
        "claude-opus-4-6": "claude-opus-4.6",
        "claude-opus-4-5": "claude-opus-4.5",
        "claude-haiku-4-5": "claude-haiku-4.5",
    },
    "prefix": {
        "claude-sonnet-4-": "claude-sonnet-4",
        "claude-sonnet-5-": "claude-sonnet-5",
        "claude-haiku-4.5-": "claude-haiku-4.5",
        "claude-opus-4.5-": "claude-opus-4.5",
        "claude-haiku-4-5-": "claude-haiku-4.5",
        "claude-opus-4-5-": "claude-opus-4.5",
        "claude-opus-4-6-": "claude-opus-4.6",
        "claude-opus-4.6-": "claude-opus-4.6",
        "claude-opus-4-7-": "claude-opus-4.7",
        "claude-opus-4.7-": "claude-opus-4.7",
        "claude-opus-4-8-": "claude-opus-4.8",
        "claude-opus-4.8-": "claude-opus-4.8",
    },
}


# Models that should be advertised as supporting the OpenAI-compatible
# /v1/chat/completions endpoint even when Copilot's model metadata omits it.
# Applied only to text-compatible entries, never known non-chat model types.
DEFAULT_CHAT_COMPLETIONS_MODEL_SUPPORT = {
    "exact": [],
    "prefix": [
        "gpt-",
        "mai-code-",
    ],
}


DEFAULT_RETENTION_DAYS = 7
LEGACY_SAVE_KEY = "save_request_to_file"


ALLOWED_ACCOUNT_TYPES = ("individual", "business", "enterprise")


# Group order and titles for the generated config.yaml and docs/configuration.md.
GROUPS: Tuple[Tuple[str, str], ...] = (
    ("server", "Server"),
    ("copilot", "Copilot account"),
    ("models", "Models"),
    ("rewriting", "Request rewriting"),
    ("anthropic_responses", "Anthropic Messages through Responses"),
    ("reliability", "Upstream reliability"),
    ("logging", "Request log and dashboard"),
    ("users_onedrive", "Users and OneDrive"),
    ("search", "Search"),
)


def _v_str(value: Any, name: str, *, allow_none: bool = False, allow_empty: bool = True) -> str:
    if value is None and allow_none:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"'{name}' must not be empty")
    return value


def _v_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean")
    return value


def _v_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
    clamp_min: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer")
    if clamp_min is not None and value < clamp_min:
        value = clamp_min
    if min_value is not None and value < min_value:
        raise ValueError(f"'{name}' must be an integer >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"'{name}' must be an integer <= {max_value}")
    return value


def _v_clamped_grace(value: Any, name: str) -> float:
    # min(max(0.0, x), 5.0) turns negative or NaN into 0.0 and inf into 5.0,
    # so none of them reach queue.Queue.get(timeout=...). Argument order
    # matters: max(0.0, nan) is 0.0 while max(nan, 0.0) is nan.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a number")
    x = float(value)
    if math.isnan(x):
        return 0.0
    return min(max(0.0, x), 5.0)


def _v_account_type(value: Any, name: str) -> str:
    if not isinstance(value, str) or value not in ALLOWED_ACCOUNT_TYPES:
        choices = ", ".join(ALLOWED_ACCOUNT_TYPES)
        raise ValueError(f"'{name}' must be one of: {choices}")
    return value


def _v_str_list(value: Any, name: str, *, allow_none: bool = False) -> List[str]:
    if value is None and allow_none:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"'{name}' must be a list of strings")
    return list(value)


def _v_str_mapping(value: Any, name: str) -> Dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be an object")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
        raise ValueError(f"'{name}' values must be string-to-string pairs")
    return dict(value)


def _v_wire_profile(value: Any, name: str) -> str:
    from .llm.paths.messages_via_responses.request_bridge import WIRE_PROFILES

    profile = _v_str(value, name, allow_empty=False)
    if profile not in WIRE_PROFILES:
        choices = ", ".join(sorted(WIRE_PROFILES))
        raise ValueError(f"'{name}' must be one of: {choices}")
    return profile


def _v_model_profiles(value: Any, name: str) -> Dict[str, str]:
    profiles = _v_str_mapping(value, name)
    for model, profile in profiles.items():
        if not model.strip():
            raise ValueError(f"'{name}' model names must not be empty")
        _v_wire_profile(profile, f"{name}.{model}")
    return profiles


def _v_model_mappings(value: Any, name: str) -> Dict[str, Dict[str, str]]:
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be an object")
    exact_raw = value.get("exact")
    prefix_raw = value.get("prefix")
    exact = _v_str_mapping({} if exact_raw is None else exact_raw, f"{name}.exact")
    prefix = _v_str_mapping({} if prefix_raw is None else prefix_raw, f"{name}.prefix")
    return {"exact": exact, "prefix": prefix}


def _v_endpoint_support(value: Any, name: str) -> Dict[str, List[str]]:
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be an object")
    exact_raw = value.get("exact")
    prefix_raw = value.get("prefix")
    exact = _v_str_list([] if exact_raw is None else exact_raw, f"{name}.exact")
    prefix = _v_str_list([] if prefix_raw is None else prefix_raw, f"{name}.prefix")
    return {"exact": exact, "prefix": prefix}


def _v_copilot_mcp_hosts(value: Any, name: str) -> List[str]:
    from .search.copilot_mcp import _authority

    if not isinstance(value, list) or any(_authority(item) is None for item in value):
        raise ValueError(f"{name} must be a list of valid, explicit hosts")
    return list(value)


def _v_copilot_mcp_origins(value: Any, name: str) -> List[str]:
    from .search.copilot_mcp import _origin

    if not isinstance(value, list) or any(_origin(item) is None for item in value):
        raise ValueError(f"{name} must be a list of valid, explicit origins")
    return list(value)


def _v_retention_days(value: Any, name: str) -> int:
    from .storage.request_log import validate_retention_days

    return validate_retention_days(value)


def _v_anysearch_base_url(value: Any, name: str) -> str:
    from .search.anysearch import client as anysearch

    base = _v_str(value, name)
    probe = type("_S", (), {"anysearch_base_url": base})()
    anysearch.endpoint_for(probe)
    return base


@dataclass(frozen=True)
class Setting:
    key: str
    default: Any
    group: str
    doc: str
    validator: Callable[[Any, str], Any]
    state_attr: Optional[str] = None      # defaults to key; "" means not on state
    runtime_mutable: bool = False         # accepted by POST /api/runtime-config
    runtime_visible: bool = False         # included in GET /api/runtime-config
    secret: bool = False                  # never echoed in logs or runtime config
    yaml_comment: str = ""                # longer comment for config.yaml; defaults to doc
    doc_default: str = ""                 # compact display default for docs table
    in_template: bool = True              # emitted by generate_config_file()

    @property
    def target_attr(self) -> Optional[str]:
        if self.state_attr == "":
            return None
        return self.state_attr if self.state_attr is not None else self.key


DEFAULT_ANTHROPIC_RESPONSES_MODEL_PROFILES: Dict[str, str] = {
    "gpt-5.6-sol": "copilot_responses_lite",
    "grok-*": "copilot_public_responses",
}


DEFAULT_COPILOT_MCP_ALLOWED_HOSTS: List[str] = ["localhost", "127.0.0.1", "[::1]"]


SETTINGS: Tuple[Setting, ...] = (
    # ---- Server ----
    Setting(
        "address", "localhost", "server",
        "Listen address.",
        lambda v, n: _v_str(v, n, allow_empty=False),
        state_attr="",
    ),
    Setting(
        "port", 8313, "server",
        "Listen port.",
        lambda v, n: _v_int(v, n, min_value=1, max_value=65535),
        state_attr="",
    ),
    Setting(
        "debug", False, "server",
        "``true`` uses the Werkzeug development server with auto-reload. "
        "It has no HTTP keep-alive, so browser requests can hang; keep ``false`` for normal use.",
        _v_bool,
        state_attr="",
    ),
    Setting(
        "server_threads", 16, "server",
        "Worker threads (minimum 4). Each streaming request holds one thread for its lifetime, "
        "so this bounds concurrent streams.",
        lambda v, n: _v_int(v, n, clamp_min=4),
    ),

    # ---- Copilot account ----
    Setting(
        "account_type", "individual", "copilot",
        "``individual``, ``business``, or ``enterprise``. Selects the Copilot API host.",
        _v_account_type,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "github_api_base_url", "", "copilot",
        "GitHub API override (for GitHub Enterprise Cloud, use ``ghc-api --ghe-endpoint``).",
        lambda v, n: _v_str(v, n, allow_none=True),
    ),
    Setting(
        "copilot_api_base_url", "", "copilot",
        "Copilot API override.",
        lambda v, n: _v_str(v, n, allow_none=True),
    ),
    Setting(
        "vscode_version", DEFAULT_VSCODE_VERSION, "copilot",
        "Used only in request headers.",
        _v_str,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "api_version", DEFAULT_API_VERSION, "copilot",
        "Used only in request headers.",
        _v_str,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "copilot_version", DEFAULT_COPILOT_VERSION, "copilot",
        "Used only in request headers.",
        _v_str,
        runtime_mutable=True, runtime_visible=True,
    ),

    # ---- Models ----
    Setting(
        "model_mappings", DEFAULT_MODEL_MAPPINGS, "models",
        "Rename incoming model ids. ``exact`` entries match the whole id; ``prefix`` entries "
        "match the start of it. If set, replaces the built-in mappings.",
        _v_model_mappings,
        state_attr="",
        runtime_mutable=True, runtime_visible=True,
        doc_default="Claude aliases such as ``opus`` and ``claude-opus-4-8``",
    ),
    Setting(
        "chat_completions_model_support", DEFAULT_CHAT_COMPLETIONS_MODEL_SUPPORT, "models",
        "Models to advertise as supporting ``/v1/chat/completions`` even when Copilot's "
        "metadata omits it. Such a model without a native Chat endpoint is served through Responses.",
        _v_endpoint_support,
        state_attr="",
        runtime_mutable=True, runtime_visible=True,
        doc_default="prefixes ``gpt-``, ``mai-code-``",
    ),

    # ---- Request rewriting ----
    Setting(
        "system_prompt_remove", [], "rewriting",
        "Strings removed from system prompts on ``/v1/messages``.",
        lambda v, n: _v_str_list(v, n, allow_none=True),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "tool_result_suffix_remove", [], "rewriting",
        "Strings removed from the end of tool results on ``/v1/messages``.",
        lambda v, n: _v_str_list(v, n, allow_none=True),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "system_prompt_add", [], "rewriting",
        "Strings appended to system prompts on ``/v1/messages``, one paragraph each.",
        lambda v, n: _v_str_list(v, n, allow_none=True),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "auto_trim_excess_prompt_images", False, "rewriting",
        "Replace the oldest images above a model's ``max_prompt_images`` with a text placeholder. Lossy.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "enable_tool_call_recovery", False, "rewriting",
        "On native ``/v1/messages`` streams, recover tool calls that Copilot leaks as plain text.",
        _v_bool,
    ),

    # ---- Anthropic Messages through Responses ----
    Setting(
        "anthropic_responses_compat_enabled", True, "anthropic_responses",
        "Serve ``/v1/messages`` for Responses-only models through Responses. ``false`` uses the "
        "Chat Completions translation instead.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
        yaml_comment=(
            "Serve /v1/messages for Responses-only models through Responses.\n"
            "Anything without an exact representation is reported in X-GHC-Compatibility-Warnings.\n"
            "Responses reasoning is carried statelessly in thinking.signature."
        ),
    ),
    Setting(
        "anthropic_responses_wire_profile", "copilot_responses_lite", "anthropic_responses",
        "Default Responses request dialect (``public_responses``, ``copilot_public_responses``, "
        "or ``copilot_responses_lite``).",
        _v_wire_profile,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "anthropic_responses_model_profiles", DEFAULT_ANTHROPIC_RESPONSES_MODEL_PROFILES,
        "anthropic_responses",
        "Per-model dialect overrides. A key ending in ``*`` is a prefix; the longest match wins.",
        _v_model_profiles,
        runtime_mutable=True, runtime_visible=True,
        doc_default="``gpt-5.6-sol``, ``grok-*``",
    ),

    # ---- Upstream reliability ----
    Setting(
        "max_connection_retries", 3, "reliability",
        "Retries after an upstream connection error or timeout. ``0`` disables them.",
        lambda v, n: _v_int(v, n, min_value=0),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "upstream_read_timeout", 1800, "reliability",
        "Seconds before an upstream request times out.",
        lambda v, n: _v_int(v, n, min_value=0),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "sse_keepalive_interval", 30, "reliability",
        "Send a keepalive to a streaming client after this many idle seconds. ``0`` disables keepalives.",
        lambda v, n: _v_int(v, n, min_value=0),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "responses_pre_header_grace", 0.5, "reliability",
        "Seconds a streaming Responses request waits for upstream headers before it commits to "
        "streaming. Clamped to 0-5.",
        _v_clamped_grace,
    ),
    Setting(
        "enable_responses_early_failure_retry", True, "reliability",
        "Retry a Responses stream that fails before any output.",
        _v_bool,
    ),
    Setting(
        "auto_remove_encrypted_content_on_parse_error", False, "reliability",
        "When Responses cannot decrypt encrypted content in the input, remove it and retry once. Lossy.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
    ),

    # ---- Request log and dashboard ----
    Setting(
        "request_log_retention_days", DEFAULT_RETENTION_DAYS, "logging",
        "Days to keep ``requests/YYYY-MM-DD.jl``. ``0`` keeps them forever.",
        lambda v, n: _v_retention_days(v, n),
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "cache_max_entries", 1000, "logging",
        "Recent requests listed by the dashboard from memory.",
        lambda v, n: _v_int(v, n, min_value=0),
    ),
    Setting(
        "perf_sample_capacity", 2000, "logging",
        "Finished requests kept for the ``/live`` throughput page.",
        lambda v, n: _v_int(v, n, min_value=0),
    ),
    Setting(
        "session_flush_interval", 5, "logging",
        "Seconds between writes of buffered code agent session updates.",
        lambda v, n: _v_int(v, n, min_value=1),
    ),

    # ---- Users and OneDrive ----
    Setting(
        "enable_auth", False, "users_onedrive",
        "Require an approved user token on the API routes.",
        _v_bool,
        runtime_visible=True,
    ),
    Setting(
        "disable_onedrive_access", True, "users_onedrive",
        "Skip all OneDrive detection, config sync, and shared reads.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
    ),

    # ---- Search ----
    Setting(
        "enable_web_search_proxy", False, "search",
        "On ``/v1/messages``, fall back to ``web_search_proxy_endpoint`` when Copilot rejects "
        "Anthropic's ``web_search`` tool.",
        _v_bool,
    ),
    Setting(
        "web_search_proxy_endpoint", "", "search",
        "URL of the fallback search service (for example ``http://127.0.0.1:5002``).",
        lambda v, n: _v_str(v, n, allow_none=True),
    ),
    Setting(
        "copilot_mcp_allowed_hosts", DEFAULT_COPILOT_MCP_ALLOWED_HOSTS, "search",
        "Host headers accepted by ``/v1/copilot/mcp``.",
        _v_copilot_mcp_hosts,
    ),
    Setting(
        "copilot_mcp_allowed_origins", [], "search",
        "Browser origins accepted by ``/v1/copilot/mcp``.",
        _v_copilot_mcp_origins,
    ),
    Setting(
        "enable_webiq", False, "search",
        "Enable the Microsoft Web IQ v3 REST and MCP proxy.",
        _v_bool,
        state_attr="enable_webiq_search",
    ),
    Setting(
        "webiq_api_key", "", "search",
        "Server-held Microsoft Web IQ API key.",
        lambda v, n: _v_str(v, n, allow_none=True),
        secret=True,
    ),
    Setting(
        "webiq_base_url", "", "search",
        "Upstream origin override for all Web IQ routes. Empty uses ``https://api.microsoft.ai``.",
        lambda v, n: _v_str(v, n, allow_none=True),
    ),
    Setting(
        "webiq_timeout", 30, "search",
        "Read timeout (seconds) for Web IQ REST searches.",
        lambda v, n: _v_int(v, n, clamp_min=1),
    ),
    Setting(
        "webiq_browse_timeout", 120, "search",
        "Read timeout (seconds) for Web IQ Browse.",
        lambda v, n: _v_int(v, n, clamp_min=1),
    ),
    Setting(
        "webiq_classic_timeout", 60, "search",
        "Read timeout (seconds) for Web IQ Classic Search.",
        lambda v, n: _v_int(v, n, clamp_min=1),
    ),
    Setting(
        "webiq_mcp_timeout", 120, "search",
        "Read timeout (seconds) for Web IQ MCP POST/DELETE.",
        lambda v, n: _v_int(v, n, clamp_min=1),
    ),
    Setting(
        "webiq_mcp_max_concurrent_streams", 4, "search",
        "Maximum concurrent Web IQ MCP responses.",
        lambda v, n: _v_int(v, n, clamp_min=1),
    ),
    Setting(
        "log_webiq_requests", True, "search",
        "Append Web IQ audit records to ``webiq/YYYY-MM-DD.jl``.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
    ),
    Setting(
        "enable_anysearch", False, "search",
        "Enable the AnySearch REST proxy.",
        _v_bool,
    ),
    Setting(
        "anysearch_api_key", "", "search",
        "Inline AnySearch API key (set this or ``anysearch_api_key_file``, not both).",
        lambda v, n: _v_str(v, n, allow_none=True),
        secret=True,
    ),
    Setting(
        "anysearch_api_key_file", "", "search",
        "Path to a file containing the AnySearch API key.",
        lambda v, n: _v_str(v, n, allow_none=True),
        state_attr="",
        secret=True,
    ),
    Setting(
        "anysearch_base_url", "https://api.anysearch.com", "search",
        "Upstream AnySearch API origin.",
        _v_anysearch_base_url,
    ),
    Setting(
        "anysearch_timeout", 30, "search",
        "Read timeout (seconds) for AnySearch search and sub-domains.",
        lambda v, n: _v_int(v, n, min_value=1),
    ),
    Setting(
        "anysearch_extract_timeout", 60, "search",
        "Read timeout (seconds) for AnySearch extract.",
        lambda v, n: _v_int(v, n, min_value=1),
    ),
    Setting(
        "log_anysearch_requests", True, "search",
        "Append AnySearch audit records to ``anysearch/YYYY-MM-DD.jl``.",
        _v_bool,
        runtime_mutable=True, runtime_visible=True,
    ),
)


SETTINGS_BY_KEY: Dict[str, Setting] = {s.key: s for s in SETTINGS}


RUNTIME_MUTABLE_KEYS = frozenset(s.key for s in SETTINGS if s.runtime_mutable)


RUNTIME_VISIBLE_SETTINGS = tuple(s for s in SETTINGS if s.runtime_visible)


# Deprecated keys handled explicitly during load (never flagged as unknown).
# Entries are (key_or_prefix, description) for docs generation.
DEPRECATED_DOCS: Tuple[Tuple[str, str], ...] = (
    (
        "save_request_to_file",
        "``request_log_retention_days``. Without it, ``true`` means ``0`` (keep forever) "
        "and ``false`` means 7 days. It no longer turns logging off.",
    ),
    (
        "cache_max_request_size",
        "None. Ignored; finished requests no longer hold bodies in memory.",
    ),
    ("enable_webiq_search", "``enable_webiq``."),
    ("webiq_endpoint", "``webiq_base_url``."),
    (
        "anthropic_responses_replay_*",
        "None. Ignored; reasoning is carried in ``thinking.signature``.",
    ),
    (
        "anthropic_responses_compat_mode",
        "None. Ignored; inexact conversions are always reported as warnings.",
    ),
)


_HANDLED_LEGACY_KEYS = frozenset({
    LEGACY_SAVE_KEY,
    "cache_max_request_size",
    "enable_webiq_search",
    "webiq_endpoint",
    "anthropic_responses_compat_mode",
})


def init_state_defaults(target: Any) -> None:
    """Populate default setting attributes on a fresh :class:`State`."""
    for spec in SETTINGS:
        attr = spec.target_attr
        if attr is not None:
            setattr(target, attr, copy.deepcopy(spec.default))
    # Legacy Web Search-only URL override, still read by webiq.endpoint_for().
    target.webiq_endpoint = ""


@dataclass
class LoadedConfig:
    host: str
    port: int
    debug: bool
    warnings: List[str]


def _check_anthropic_responses_deprecated(config: Mapping[str, Any]) -> List[str]:
    warnings: List[str] = []
    deprecated = sorted(
        key for key in config if str(key).startswith("anthropic_responses_replay_")
    )
    if deprecated:
        warnings.append(
            "anthropic_responses_replay_* settings are deprecated and ignored. "
            "Reasoning is now carried statelessly in thinking.signature. "
            "Remove: " + ", ".join(deprecated)
        )
    if "anthropic_responses_compat_mode" in config:
        warnings.append(
            "anthropic_responses_compat_mode is removed and ignored. "
            "Constructs without an exact Responses representation are always "
            "reported in the X-GHC-Compatibility-Warnings header instead of "
            "failing the request."
        )
    return warnings


def apply_anthropic_responses_settings(config: Mapping[str, Any], target: Any) -> List[str]:
    """Validate and apply only the Responses-backed Messages settings."""
    warnings = _check_anthropic_responses_deprecated(config)
    parsed: Dict[str, Any] = {}
    for key in (
        "anthropic_responses_compat_enabled",
        "anthropic_responses_wire_profile",
        "anthropic_responses_model_profiles",
    ):
        if key in config:
            spec = SETTINGS_BY_KEY[key]
            parsed[spec.target_attr] = spec.validator(config[key], key)
    for attr, value in parsed.items():
        setattr(target, attr, value)
    return warnings


def apply_upstream_settings(config: Mapping[str, Any], target: Any) -> None:
    """Validate and apply account type and upstream URL overrides."""
    parsed: Dict[str, Any] = {}
    for key in ("account_type", "github_api_base_url", "copilot_api_base_url"):
        spec = SETTINGS_BY_KEY[key]
        raw = config.get(key, spec.default)
        parsed[spec.target_attr] = spec.validator(raw, key)
    for attr, value in parsed.items():
        setattr(target, attr, value)


def _is_known_key(key: str) -> bool:
    if key in SETTINGS_BY_KEY or key in _HANDLED_LEGACY_KEYS:
        return True
    return key.startswith("anthropic_responses_replay_")


def load_into_state(
    config: Mapping[str, Any],
    target: Any,
    *,
    apply_upstream: Optional[Callable[[Mapping[str, Any]], None]] = None,
    mappings_target: Any = None,
    endpoint_support_target: Any = None,
) -> LoadedConfig:
    """Validate ``config`` completely, then apply it to ``target`` and singletons.

    Nothing is mutated on ``target`` until every value passes validation, so a
    config error never leaves a half-applied state.
    """
    from .search.anysearch import client as anysearch
    from .search.webiq import client as webiq
    from .storage.request_log import resolve_retention_days

    if not isinstance(config, Mapping):
        raise ValueError("Configuration root must be a YAML mapping")

    warnings: List[str] = []
    banner_warnings: List[str] = []

    unknown = sorted(str(k) for k in config if not _is_known_key(str(k)))
    if unknown:
        warnings.append(
            "Unknown config key(s) ignored: " + ", ".join(unknown)
        )

    warnings.extend(_check_anthropic_responses_deprecated(config))

    # --- Server settings ---
    host = SETTINGS_BY_KEY["address"].validator(
        config.get("address", SETTINGS_BY_KEY["address"].default), "address"
    )
    port = SETTINGS_BY_KEY["port"].validator(
        config.get("port", SETTINGS_BY_KEY["port"].default), "port"
    )
    debug = SETTINGS_BY_KEY["debug"].validator(
        config.get("debug", SETTINGS_BY_KEY["debug"].default), "debug"
    )

    # --- Simple settings validated into a staging dict before mutating target ---
    staged: Dict[str, Any] = {}
    special_keys = {
        "address", "port", "debug",
        "account_type", "github_api_base_url", "copilot_api_base_url",
        "model_mappings", "chat_completions_model_support",
        "request_log_retention_days",
        "enable_webiq",
        "enable_anysearch", "anysearch_api_key", "anysearch_api_key_file",
        "anysearch_base_url", "anysearch_timeout", "anysearch_extract_timeout",
        "log_anysearch_requests",
    }
    for spec in SETTINGS:
        if spec.key in special_keys:
            continue
        if spec.key in config:
            value = spec.validator(config[spec.key], spec.key)
            if spec.target_attr:
                staged[spec.target_attr] = value

    # --- Retention days & deprecated request-log keys ---
    retention_days, retention_warnings = resolve_retention_days(config)
    staged["request_log_retention_days"] = retention_days
    for w in retention_warnings:
        banner_warnings.append(f"DEPRECATED: {w}")
    if "cache_max_request_size" in config:
        banner_warnings.append(
            "DEPRECATED: 'cache_max_request_size' is ignored. Finished requests "
            "no longer keep bodies in memory, and request logs are never "
            "truncated. Remove it from config.yaml."
        )

    # --- Web IQ aliases ---
    if "enable_webiq" in config:
        enable_webiq = _v_bool(config["enable_webiq"], "enable_webiq")
        staged["enable_webiq_search"] = enable_webiq
        if "enable_webiq_search" in config:
            legacy_webiq = _v_bool(config["enable_webiq_search"], "enable_webiq_search")
            if legacy_webiq != enable_webiq:
                warnings.append(
                    "enable_webiq takes precedence over the legacy "
                    "enable_webiq_search setting."
                )
    elif "enable_webiq_search" in config:
        staged["enable_webiq_search"] = _v_bool(
            config["enable_webiq_search"], "enable_webiq_search"
        )
    if "webiq_endpoint" in config:
        staged["webiq_endpoint"] = _v_str(config["webiq_endpoint"], "webiq_endpoint", allow_none=True)

    effective_webiq_endpoint = staged.get("webiq_endpoint", getattr(target, "webiq_endpoint", ""))
    effective_webiq_base = staged.get("webiq_base_url", getattr(target, "webiq_base_url", ""))
    if (
        effective_webiq_endpoint
        and not effective_webiq_base
        and not effective_webiq_endpoint.rstrip("/").endswith(webiq.WEB_PATH)
    ):
        warnings.append(
            "the legacy webiq_endpoint is a non-standard Web Search-only URL. "
            "Other Web IQ services will fail closed; set webiq_base_url to "
            "route all services to the same upstream."
        )

    # --- AnySearch (validated on a scratch object first so nothing leaks on error) ---
    anysearch_probe = type("_AnySearchProbe", (), {
        "enable_anysearch": getattr(target, "enable_anysearch", False),
        "anysearch_api_key": getattr(target, "anysearch_api_key", ""),
        "anysearch_base_url": getattr(target, "anysearch_base_url", "https://api.anysearch.com"),
        "anysearch_timeout": getattr(target, "anysearch_timeout", 30),
        "anysearch_extract_timeout": getattr(target, "anysearch_extract_timeout", 60),
        "log_anysearch_requests": getattr(target, "log_anysearch_requests", True),
    })()
    anysearch.apply_config(dict(config), anysearch_probe)
    for attr in (
        "enable_anysearch", "anysearch_api_key", "anysearch_base_url",
        "anysearch_timeout", "anysearch_extract_timeout", "log_anysearch_requests",
    ):
        staged[attr] = getattr(anysearch_probe, attr)

    # --- Model mappings & chat completions support ---
    if "model_mappings" in config:
        validated_mappings = _v_model_mappings(config["model_mappings"], "model_mappings")
    else:
        validated_mappings = copy.deepcopy(DEFAULT_MODEL_MAPPINGS)

    if "chat_completions_model_support" in config:
        validated_support = _v_endpoint_support(
            config["chat_completions_model_support"], "chat_completions_model_support"
        )
    else:
        validated_support = copy.deepcopy(DEFAULT_CHAT_COMPLETIONS_MODEL_SUPPORT)

    # --- Upstream settings (validated before commit; custom hook for tests) ---
    if apply_upstream is None:
        upstream_staged = {
            SETTINGS_BY_KEY[k].target_attr: SETTINGS_BY_KEY[k].validator(
                config.get(k, SETTINGS_BY_KEY[k].default), k
            )
            for k in ("account_type", "github_api_base_url", "copilot_api_base_url")
        }
        staged.update(upstream_staged)
    else:
        apply_upstream(config)

    # --- Commit everything now that validation succeeded ---
    for attr, value in staged.items():
        setattr(target, attr, value)

    from .copilot.models import chat_completions_model_support, model_mappings

    m_target = model_mappings if mappings_target is None else mappings_target
    m_target.load_from_config({"model_mappings": validated_mappings})
    s_target = chat_completions_model_support if endpoint_support_target is None else endpoint_support_target
    s_target.load_from_config({"chat_completions_model_support": validated_support})

    all_warnings = banner_warnings + warnings
    return LoadedConfig(host=host, port=port, debug=debug, warnings=all_warnings)


def runtime_config_snapshot(target: Any) -> Dict[str, Any]:
    """Build the JSON payload for ``GET /api/runtime-config``."""
    from .copilot.models import chat_completions_model_support, model_mappings

    out: Dict[str, Any] = {}
    for spec in RUNTIME_VISIBLE_SETTINGS:
        if spec.key == "model_mappings":
            out[spec.key] = {
                "exact": model_mappings.exact_mappings,
                "prefix": model_mappings.prefix_mappings,
            }
        elif spec.key == "chat_completions_model_support":
            out[spec.key] = {
                "exact": chat_completions_model_support.exact_model_names,
                "prefix": chat_completions_model_support.prefix_model_names,
            }
        else:
            out[spec.key] = getattr(target, spec.target_attr)
    return out


def apply_runtime_update(payload: Mapping[str, Any], target: Any) -> None:
    """Validate and apply a ``POST /api/runtime-config`` payload atomically."""
    from .copilot.models import chat_completions_model_support, model_mappings

    unknown = sorted(set(payload.keys()) - RUNTIME_MUTABLE_KEYS)
    if unknown:
        raise ValueError(f"Unknown config key(s): {', '.join(unknown)}")

    staged_attrs: Dict[str, Any] = {}
    new_mappings: Optional[Dict[str, Dict[str, str]]] = None
    new_support: Optional[Dict[str, List[str]]] = None

    for key, raw in payload.items():
        spec = SETTINGS_BY_KEY[key]
        value = spec.validator(raw, key)
        if key == "model_mappings":
            new_mappings = value
        elif key == "chat_completions_model_support":
            new_support = value
        else:
            staged_attrs[spec.target_attr] = value

    for attr, value in staged_attrs.items():
        setattr(target, attr, value)
    if new_mappings is not None:
        model_mappings.exact_mappings = new_mappings["exact"]
        model_mappings.prefix_mappings = new_mappings["prefix"]
    if new_support is not None:
        chat_completions_model_support.exact_model_names = new_support["exact"]
        chat_completions_model_support.prefix_model_names = new_support["prefix"]
        if getattr(target, "models", None):
            from .copilot.models import apply_configured_chat_completions_support

            apply_configured_chat_completions_support(target.models)


def _strip_rst_backticks(text: str) -> str:
    return text.replace("``", "")


def _md_backticks(text: str) -> str:
    return text.replace("``", "`")


def _yaml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        # Quote anything PyYAML would load as a non-string (e.g. dates like
        # "2025-04-01", numbers, booleans, empty string) or with special chars.
        needs_quote = (
            value == ""
            or any(c in value for c in ":{}[]#&*!|>'\"%@`")
            or yaml.safe_load(value) != value
            or type(yaml.safe_load(value)) is not str
        )
        return f'"{value}"' if needs_quote else value
    if value == []:
        return "[]"
    if isinstance(value, list) and all(isinstance(x, str) for x in value) and len(value) <= 4:
        items = ", ".join(f'"{x}"' for x in value)
        return f"[{items}]"
    dumped = yaml.safe_dump(value, sort_keys=False, default_flow_style=False).rstrip()
    return "\n" + "\n".join(f"  {line}" for line in dumped.splitlines())


def render_default_config() -> str:
    """Render the commented default ``config.yaml`` from :data:`SETTINGS`."""
    lines: List[str] = [
        "# GitHub Copilot API Proxy Configuration",
        "# Generated by ghc-api --config. See docs/configuration.md for details.",
        "",
    ]
    by_group: Dict[str, List[Setting]] = {gid: [] for gid, _ in GROUPS}
    for spec in SETTINGS:
        if spec.in_template:
            by_group[spec.group].append(spec)

    for gid, title in GROUPS:
        entries = by_group[gid]
        if not entries:
            continue
        lines.append(f"# {title}")
        lines.append(f"# {'-' * len(title)}")
        for spec in entries:
            comment = spec.yaml_comment or _strip_rst_backticks(spec.doc)
            for comment_line in comment.splitlines():
                lines.append(f"# {comment_line}")
            rendered = _yaml_value(spec.default)
            if rendered.startswith("\n"):
                lines.append(f"{spec.key}:{rendered}")
            else:
                lines.append(f"{spec.key}: {rendered}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _doc_default(spec: Setting) -> str:
    if spec.doc_default:
        return _md_backticks(spec.doc_default)
    v = spec.default
    if isinstance(v, bool):
        return "`true`" if v else "`false`"
    if v == "":
        return '`""`'
    if v == []:
        return "`[]`"
    if isinstance(v, list):
        return ", ".join(f"`{x}`" for x in v)
    return f"`{v}`"


DOCS_BEGIN = "<!-- BEGIN GENERATED SETTINGS -->"


DOCS_END = "<!-- END GENERATED SETTINGS -->"


def render_docs_section() -> str:
    """Render the Markdown settings tables for ``docs/configuration.md``."""
    lines: List[str] = [DOCS_BEGIN, ""]
    by_group: Dict[str, List[Setting]] = {gid: [] for gid, _ in GROUPS}
    for spec in SETTINGS:
        by_group[spec.group].append(spec)

    for gid, title in GROUPS:
        entries = by_group[gid]
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Key | Default | Meaning |")
        lines.append("|---|---|---|")
        for spec in entries:
            lines.append(f"| `{spec.key}` | {_doc_default(spec)} | {_md_backticks(spec.doc)} |")
        lines.append("")

    lines.append("### Deprecated settings")
    lines.append("")
    lines.append("| Key | Replacement |")
    lines.append("|---|---|")
    for key, desc in DEPRECATED_DOCS:
        lines.append(f"| `{key}` | {_md_backticks(desc)} |")
    lines.append("")
    lines.append(DOCS_END)
    return "\n".join(lines)


def generate_config_file():
    """Write the commented default config.yaml unless one exists; return its path.

    Only writes the file. Opening it for editing is the CLI's job
    (``open_config_in_editor``), so callers such as tests never launch an editor.
    """
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    config_path = os.path.join(config_dir, "config.yaml")

    if os.path.exists(config_path):
        print(f"Configuration file already exists at: {config_path}")
    else:
        with open(config_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_default_config())

    print(f"Configuration file generated at: {config_path}")
    return config_path


def open_config_in_editor(config_path):
    """On Windows, open the config in Notepad and wait until it is closed, so
    edits made on first run are picked up by the startup that follows."""
    if platform.system() == "Windows":
        try:
            os.system(f"notepad {config_path}")
        except Exception:
            pass
