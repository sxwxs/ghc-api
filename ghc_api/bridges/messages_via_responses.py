"""Anthropic Messages <-> OpenAI Responses bridge.

Re-exports the pure request/response translator (``ghc_api.anthropic_responses``)
and SSE event state machine (``ghc_api.sse.anthropic_responses.ResponsesAnthropicEventTranslator``)
under the canonical ``ghc_api.bridges.<path>`` name.
"""

from ..anthropic_responses import (  # noqa: F401
    WIRE_PROFILES,
    AnthropicResponsesConversionError,
    StrictJSONError,
    anthropic_error_from_responses,
    convert_anthropic_to_responses,
    convert_responses_to_anthropic,
    parse_strict_json_bytes,
)
from ..sse.anthropic_responses import (  # noqa: F401
    ResponsesAnthropicEventTranslator,
    StopSequenceScanner,
)
