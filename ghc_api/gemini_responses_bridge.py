"""Compatibility re-exports; pure translation lives in ``ghc_api.bridges.responses_via_chat``
and the HTTP path handler in ``ghc_api.paths.responses_via_chat``.
"""

from .bridges.responses_via_chat import (  # noqa: F401
    ChatCompletionResponsesAdapter,
    ChatToResponsesStream,
    ResponsesChatRequestError,
    applies,
    chat_completion_to_response,
    is_configured_chat_completions_support_added,
    prepare_chat_request,
    responses_to_chat_payload,
    supports_bridge,
    validation_error,
)
from .paths.responses_via_chat import post  # noqa: F401
