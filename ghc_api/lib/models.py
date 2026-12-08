"""Copilot model catalog and per-model capability queries."""

from typing import Any, Dict, List, Optional

import requests

from ..config import chat_completions_model_support
from ..state import state
from . import upstream

CHAT_COMPLETIONS_ENDPOINT = "/v1/chat/completions"
_configured_chat_completions_support_by_models_id: Dict[int, set[str]] = {}


def fetch_models() -> bool:
    """Fetch available models from Copilot API and report whether it succeeded."""
    upstream.ensure_copilot_token()
    response = requests.get(
        f"{upstream.get_copilot_base_url()}/models",
        headers=upstream.get_copilot_headers(),
        timeout=30,
    )

    if response.ok:
        state.models = response.json()
        updated_count = apply_configured_chat_completions_support(state.models, reset_tracking=True)
        print(f"Loaded {len(state.models.get('data', []))} models")
        if updated_count:
            print(f"Added chat completions endpoint support to {updated_count} configured model(s)")
        return True

    print(f"Failed to fetch models: {response.status_code}")
    return False


def apply_configured_chat_completions_support(models: Dict, reset_tracking: bool = False) -> int:
    """Add chat completions endpoints to configured models in a model listing.

    Removes endpoint support added by previous calls when a model no longer
    matches the current config. Returns the number of model entries changed.
    """
    if not isinstance(models, dict):
        return 0

    models_key = id(models)
    if reset_tracking:
        _configured_chat_completions_support_by_models_id.clear()
    added_model_ids = _configured_chat_completions_support_by_models_id.setdefault(models_key, set())

    data = models.get("data")
    if not isinstance(data, list):
        return 0

    updated_count = 0
    for model in data:
        if not isinstance(model, dict):
            continue

        model_id = model.get("id")
        if not isinstance(model_id, str):
            continue

        supported_endpoints = model.get("supported_endpoints")
        if not isinstance(supported_endpoints, list):
            supported_endpoints = []

        changed = False
        # Prefix overrides exist for text-model compatibility, not to turn
        # image, embedding, or decision models into chat models.
        matches_config = (
            chat_completions_model_support.matches(model_id)
            and not _is_non_chat_model_entry(model)
        )
        was_added_by_config = model_id in added_model_ids

        if matches_config and CHAT_COMPLETIONS_ENDPOINT not in supported_endpoints:
            supported_endpoints.append(CHAT_COMPLETIONS_ENDPOINT)
            added_model_ids.add(model_id)
            changed = True
        elif not matches_config and was_added_by_config:
            supported_endpoints = [
                endpoint for endpoint in supported_endpoints
                if endpoint != CHAT_COMPLETIONS_ENDPOINT
            ]
            added_model_ids.discard(model_id)
            changed = True

        if changed:
            model["supported_endpoints"] = supported_endpoints
            updated_count += 1

    return updated_count


def _is_non_chat_model_entry(model: Dict) -> bool:
    capabilities = model.get("capabilities") or {}
    model_type = model.get("model_type") or capabilities.get("type")
    if model_type:
        return model_type in ("image", "embeddings", "decisions")
    endpoints = model.get("supported_endpoints") or []
    # Also recognise image-only entries when the type field is absent. Ignore
    # the synthetic chat endpoint: an earlier application may have added it.
    return any(e in endpoints for e in (
        "/images/generations", "/v1/images/generations",
        "/images/edits", "/v1/images/edits",
    )) and not any(e in endpoints for e in ("/responses", "/v1/responses", "/v1/messages"))


def is_non_chat_model(model_id: str) -> bool:
    """Reject known non-chat models without changing unknown-model behaviour."""
    return any(
        m.get("id") == model_id and _is_non_chat_model_entry(m)
        for m in (state.models or {}).get("data", [])
    )


def image_upstream_path(model_id: str, operation: str) -> Optional[str]:
    """Use only image endpoints explicitly advertised by the model."""
    for model in (state.models or {}).get("data", []):
        if model.get("id") == model_id:
            endpoints = model.get("supported_endpoints") or []
            for path in (f"/v1/images/{operation}", f"/images/{operation}"):
                if path in endpoints:
                    return path
    return None


def is_configured_chat_completions_support_added(models: Dict, model_id: str) -> bool:
    """Return True if this process added chat completions support for a model."""
    if not isinstance(models, dict) or not isinstance(model_id, str):
        return False
    return model_id in _configured_chat_completions_support_by_models_id.get(id(models), set())


def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens in text using tiktoken"""
    try:
        import tiktoken
        # Try to get the encoding for the model
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fall back to cl100k_base for unknown models
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        # Rough estimation: 4 characters per token
        return len(text) // 4


def count_message_tokens(messages: List[Dict], model: str = "gpt-4") -> int:
    """Count tokens in a list of messages"""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += count_tokens(content, model)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    total += count_tokens(part.get("text", ""), model)
    return total


def advertises_anthropic_messages_api(model_id: str) -> bool:
    """Return whether model metadata advertises the native Messages endpoint."""
    if not state.models or not state.models.get("data"):
        return False
    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if not model:
        return False
    return "/v1/messages" in model.get("supported_endpoints", [])


def supports_direct_anthropic_api(model_id: str) -> bool:
    """Check if a model should use the direct Anthropic API path."""
    return advertises_anthropic_messages_api(model_id)


def get_model_max_prompt_images(model_id: str) -> Optional[int]:
    """Return the advertised ``capabilities.limits.vision.max_prompt_images`` for *model_id*."""
    if not state.models or not state.models.get("data"):
        return None
    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if not isinstance(model, dict):
        return None
    capabilities = model.get("capabilities")
    if not isinstance(capabilities, dict):
        return None
    limits = capabilities.get("limits")
    if not isinstance(limits, dict):
        return None
    vision = limits.get("vision")
    if not isinstance(vision, dict):
        return None
    max_images = vision.get("max_prompt_images")
    if isinstance(max_images, int) and not isinstance(max_images, bool) and max_images > 0:
        return max_images
    return None


def supports_responses_api(model_id: str) -> bool:
    """Check if a model supports the OpenAI Responses API (/v1/responses).

    Returns True if the model's supported_endpoints includes "/v1/responses".
    """
    if not state.models or not state.models.get("data"):
        return False

    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if not model:
        return False

    supported_endpoints = model.get("supported_endpoints", [])
    return "/responses" in supported_endpoints or "/v1/responses" in supported_endpoints


_BUILTIN_ANTHROPIC_RESPONSES_MODEL_PROFILES = {
    # Copilot's GPT backend accepts the private Responses-Lite dialect, where
    # function tools are carried in an ``additional_tools`` input item. xAI's
    # Grok backend expects the public Responses dialect (top-level ``tools``)
    # and rejects Responses-Lite-only fields such as reasoning.context and
    # client_metadata, sometimes as a plain-text HTTP 503.
    "grok-*": "copilot_public_responses",
}


def _matching_responses_wire_profile(
    profiles: Any, model_id: str
) -> Optional[str]:
    if not isinstance(profiles, dict):
        return None
    exact = profiles.get(model_id)
    if isinstance(exact, str) and exact:
        return exact
    # A trailing '*' denotes a prefix rule without adding another config
    # structure solely for this small capability map.
    prefix_matches = [
        (pattern[:-1], profile)
        for pattern, profile in profiles.items()
        if (
            isinstance(pattern, str)
            and pattern.endswith("*")
            and model_id.startswith(pattern[:-1])
            and isinstance(profile, str)
            and profile
        )
    ]
    if prefix_matches:
        # Most-specific prefix wins regardless of YAML/dict insertion order.
        return max(prefix_matches, key=lambda item: len(item[0]))[1]
    return None


def anthropic_responses_wire_profile(model_id: str) -> str:
    """Resolve the wire profile for a Responses-backed model.

    Operator rules take precedence over built-in provider compatibility rules,
    which in turn take precedence over the global fallback profile. Keeping the
    Grok rule built in also fixes installations whose older config contains a
    model-profile mapping but predates Grok Responses support.
    """
    configured = getattr(state, "anthropic_responses_model_profiles", {}) or {}
    matched = _matching_responses_wire_profile(configured, model_id)
    if matched:
        # The first Grok compatibility release documented public_responses.
        # Preserve those configs while selecting the corrected Copilot stream
        # semantics (standard request shape, rotating opaque event ids).
        if model_id.startswith("grok-") and matched == "public_responses":
            return "copilot_public_responses"
        return matched
    matched = _matching_responses_wire_profile(
        _BUILTIN_ANTHROPIC_RESPONSES_MODEL_PROFILES, model_id
    )
    if matched:
        return matched
    return getattr(state, "anthropic_responses_wire_profile", "copilot_responses_lite")


def supports_embeddings_api(model_id: str) -> bool:
    """Return whether Copilot advertises the model as an embedding model.

    Embedding entries currently do not expose ``supported_endpoints``. Their
    ``capabilities.type`` field is therefore the authoritative discriminator.
    """
    if not state.models or not state.models.get("data"):
        return False

    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if not isinstance(model, dict):
        return False
    return model.get("capabilities", {}).get("type") == "embeddings"


# Endpoint spellings Copilot may advertise for decision models. Copilot lists
# Responses as "/responses" but Anthropic Messages as "/v1/messages", so both
# forms are accepted. Copilot serves two decision APIs with different request
# schemas: System One (Microsoft-Decision-1) and the OpenAI Decisions API
# (GPT-6 Luna Decisions).
SYSTEMONE_ENDPOINTS = ("/systemone", "/v1/systemone")
DECISIONS_ENDPOINTS = ("/decisions", "/v1/decisions")


def _copilot_model(model_id: str) -> Optional[Dict]:
    if not state.models or not state.models.get("data"):
        return None
    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    return model if isinstance(model, dict) else None


def _advertised_endpoint(model: Dict, candidates: tuple) -> Optional[str]:
    supported_endpoints = model.get("supported_endpoints") or []
    return next((e for e in candidates if e in supported_endpoints), None)


def systemone_upstream_path(model_id: str) -> Optional[str]:
    """Return the Copilot path serving a System One decision model, or None.

    Decision models (for example Microsoft-Decision-1) score a closed set of
    options instead of generating text. The advertised endpoint spelling is
    used verbatim so ghc-api follows whatever path Copilot publishes.
    """
    model = _copilot_model(model_id)
    if model is None:
        return None
    endpoint = _advertised_endpoint(model, SYSTEMONE_ENDPOINTS)
    if endpoint:
        return endpoint
    # Every decision model has capabilities.type == "decisions", including
    # OpenAI Decisions models, so the type implies System One only when no
    # endpoint list is published.
    capabilities = model.get("capabilities") or {}
    if (not model.get("supported_endpoints") and isinstance(capabilities, dict)
            and capabilities.get("type") == "decisions"):
        return "/v1/systemone"
    return None


def decisions_upstream_path(model_id: str) -> Optional[str]:
    """Return the Copilot path serving an OpenAI Decisions model, or None."""
    model = _copilot_model(model_id)
    if model is None:
        return None
    return _advertised_endpoint(model, DECISIONS_ENDPOINTS)


def supports_systemone_api(model_id: str) -> bool:
    """Return whether Copilot advertises the System One decision endpoint."""
    return systemone_upstream_path(model_id) is not None


def supported_reasoning_efforts(model_id: str) -> set:
    """Reasoning-effort values Copilot reports for a model.

    Empty set if the model has no reasoning_effort capability, is unknown,
    or models are not loaded yet (callers should then drop output_config).
    """
    if not state.models or not state.models.get("data"):
        return set()
    model = next((m for m in state.models["data"] if m.get("id") == model_id), None)
    if model is None:
        return set()
    efforts = model.get("capabilities", {}).get("supports", {}).get("reasoning_effort")
    return set(efforts) if efforts else set()
