"""Compatibility re-exports; model helpers now live in ``ghc_api.lib.models``
and Copilot HTTP/GHE helpers in ``ghc_api.lib.upstream``.
"""

from .lib.models import (  # noqa: F401
    CHAT_COMPLETIONS_ENDPOINT,
    _configured_chat_completions_support_by_models_id,
    advertises_anthropic_messages_api,
    anthropic_responses_wire_profile,
    apply_configured_chat_completions_support,
    count_message_tokens,
    count_tokens,
    decisions_upstream_path,
    fetch_models,
    get_model_max_prompt_images,
    image_upstream_path,
    is_configured_chat_completions_support_added,
    is_non_chat_model,
    supported_reasoning_efforts,
    supports_direct_anthropic_api,
    supports_embeddings_api,
    supports_responses_api,
    supports_systemone_api,
    systemone_upstream_path,
)
from .lib.upstream import (  # noqa: F401
    ensure_copilot_token,
    get_copilot_base_url,
    get_copilot_headers,
    get_github_api_base_url,
    get_github_headers,
    get_github_web_base_url,
    refresh_copilot_token,
    resolve_ghe_endpoints,
)
