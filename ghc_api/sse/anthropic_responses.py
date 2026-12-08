"""Translate OpenAI Responses SSE into Anthropic Messages SSE.

The pure state machine (:class:`ResponsesAnthropicEventTranslator` and
:class:`StopSequenceScanner`) lives in
``ghc_api.bridges.messages_via_responses`` and is re-exported here for
compatibility. :class:`AnthropicResponsesStreamHandler` connects it to the
shared SSE/cache transport.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..anthropic_responses import (
    AnthropicToResponsesResult,
    parse_strict_json_bytes,
)
from ..bridges.messages_via_responses import (  # noqa: F401
    ResponsesAnthropicEventTranslator,
    StopSequenceScanner,
    _OutputState,
    _json,
)
from ..compat_profiles import audit_responses_event
from .base import SSEStreamHandler


class AnthropicResponsesStreamHandler(SSEStreamHandler):
    """Shared-transport adapter for the Responses->Anthropic state machine."""

    endpoint = "/v1/messages"
    log_prefix = "[Stream Anthropic/Responses]"
    emit_event_header = True
    emit_done_sentinel = False

    def __init__(
        self,
        *args: Any,
        conversion: AnthropicToResponsesResult,
        compatibility_warnings: Optional[List[Dict[str, Any]]] = None,
        compatibility_audit: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.conversion = conversion
        self.translator = ResponsesAnthropicEventTranslator(
            original_model=self.original_model,
            reasoning_model=self.translated_model,
            wire_profile=conversion.wire_profile,
            name_codec=conversion.name_codec,
            call_id_codec=conversion.call_id_codec,
            stop_sequences=conversion.stop_sequences,
        )
        self._compatibility_warnings = list(compatibility_warnings or [])
        self._compatibility_audit = copy.deepcopy(compatibility_audit)

    def keepalive_event(self) -> str:
        return 'event: ping\ndata: {"type":"ping"}\n\n'

    def parse_event_data(self, data: str) -> Dict[str, Any]:
        value = parse_strict_json_bytes(data.encode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Responses SSE data must be a JSON object")
        return value

    def forward_malformed_data(self, data: str) -> Iterator[str]:
        # Never leak a foreign/malformed Responses payload into an Anthropic
        # stream. The raw bytes are still retained by the base cache handler.
        self.translator._warn("responses.malformed_json_event", "/events")
        self.translator.protocol_failed = True
        self.translator.error_status_code = 502
        self.translator.message_stopped = True
        self.error_occurred = True
        self.status_code = 502
        event = {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": "Upstream Responses stream contained malformed JSON",
            },
        }
        yield f"event: error\ndata: {_json(event)}\n\n"

    def forward_event(self, event_type: str, event: Dict[str, Any], raw_data: str) -> Iterator[Tuple[str, str]]:
        payload_type = str(event.get("type") or "")
        if event_type and payload_type and event_type != payload_type:
            for out_type, out_event in self.translator._protocol_error(
                "responses.event_type_mismatch", "/events/type"
            ):
                yield out_type, _json(out_event)
            return
        audit_value = event
        if event_type and not payload_type:
            audit_value = {**event, "type": event_type}
        audit = audit_responses_event(audit_value)
        for warning in audit.warnings:
            if warning not in self.translator.compatibility_warnings:
                self.translator.compatibility_warnings.append(warning)
        if audit.should_fail:
            for out_type, out_event in self.translator._protocol_error(
                "responses.profile_drift", "/events"
            ):
                yield out_type, _json(out_event)
            return
        translated = self.translator.process(event_type, event)
        if self.translator.protocol_failed:
            self.error_occurred = True
            self.status_code = self.translator.error_status_code
        for out_type, out_event in translated:
            yield out_type, _json(out_event)
        terminal = self.translator.terminal_result
        if terminal is not None:
            usage = terminal.response.get("usage", {})
            self.input_tokens = int(usage.get("input_tokens") or 0)
            self.output_tokens = int(usage.get("output_tokens") or 0)
            self.cache_creation_input_tokens = int(usage.get("cache_creation_input_tokens") or 0)
            self.cache_read_input_tokens = int(usage.get("cache_read_input_tokens") or 0)

    def finalize_stream(self) -> Iterator[Tuple[str, str]]:
        translated = self.translator.finalize_interrupted()
        if self.translator.protocol_failed:
            self.error_occurred = True
            self.status_code = self.translator.error_status_code
        for out_type, out_event in translated:
            yield out_type, _json(out_event)

    def _format_generic_error(self, exc: Exception) -> str:
        event = {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": "Internal Responses stream translation failed",
            },
        }
        return f"event: error\ndata: {_json(event)}\n\n"

    def _format_transport_error(self, exc: Exception) -> str:
        event = {
            "type": "error",
            "error": {
                "type": "timeout_error",
                "message": "Upstream Responses stream timed out",
            },
        }
        return f"event: error\ndata: {_json(event)}\n\n"

    def extra_cache_fields(self) -> Dict[str, Any]:
        warnings = self._compatibility_warnings + self.conversion.report.warnings + self.translator.compatibility_warnings
        result: Dict[str, Any] = {
            "compatibility_profile": self.conversion.wire_profile,
            "compatibility_warnings": warnings,
            "conversion_report": {
                "request": self.conversion.report.to_dict(),
                "stream": self.translator.report.to_dict(),
            },
        }
        if self._compatibility_audit is not None:
            result["compatibility_audit"] = copy.deepcopy(self._compatibility_audit)
        if self.translator.terminal_result is not None:
            result["conversion_report"]["response"] = self.translator.terminal_result.report.to_dict()
            result["response_body"] = self.translator.terminal_result.response
        return result
