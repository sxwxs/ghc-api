"""SSE stream handlers for configured upstream proxies (Responses, Chat Completions, Messages)."""

import json
from typing import Dict, Iterator, Optional

from ..llm.common.responses_payload import responses_usage_counts
from ..llm.common.sse import SSEStreamHandler
from ..llm.paths.messages_direct.stream import AnthropicDirectStreamHandler


class ProxyResponsesStreamHandler(SSEStreamHandler):
    log_prefix = "[Configured Proxy Responses]"
    emit_event_header = False

    def __init__(
        self,
        *args,
        endpoint: str,
        profile_name: str,
        public_model: str,
        rewrite_model: bool,
        record_fields: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.endpoint = endpoint
        self.profile_name = profile_name
        self.public_model = public_model
        self.rewrite_model = rewrite_model
        self.record_fields = dict(record_fields or {})

    def on_event(self, event_type: str, event: Dict) -> None:
        if event_type in ("response.completed", "response.incomplete"):
            response = event.get("response", {}) or {}
            counts = responses_usage_counts(response.get("usage"))
            self.input_tokens = counts["input_tokens"]
            self.output_tokens = counts["output_tokens"]
            self.cache_creation_input_tokens = counts["cache_creation_input_tokens"]
            self.cache_read_input_tokens = counts["cache_read_input_tokens"]
        elif event_type == "response.failed":
            self.error_occurred = True
            self.status_code = 502

    def forward_event(
        self, event_type: str, event: Dict, raw_data: str
    ) -> Iterator[tuple]:
        if not self.rewrite_model:
            yield event_type, raw_data
            return

        response = event.get("response")
        if not isinstance(response, dict) or "model" not in response:
            yield event_type, raw_data
            return

        rewritten = dict(event)
        rewritten_response = dict(response)
        rewritten_response["model"] = self.public_model
        rewritten["response"] = rewritten_response
        yield event_type, json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))

    def extra_cache_fields(self) -> Dict:
        return {
            "upstream_provider": "configured_proxy",
            "upstream_profile": self.profile_name,
            "upstream_api": "responses",
            **self.record_fields,
        }


class ProxyChatCompletionsStreamHandler(SSEStreamHandler):
    log_prefix = "[Configured Proxy Chat Completions]"
    emit_event_header = False

    def __init__(
        self,
        *args,
        endpoint: str,
        profile_name: str,
        public_model: str,
        rewrite_model: bool,
        record_fields: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.endpoint = endpoint
        self.profile_name = profile_name
        self.public_model = public_model
        self.rewrite_model = rewrite_model
        self.record_fields = dict(record_fields or {})

    def on_event(self, event_type: str, event: Dict) -> None:
        usage = event.get("usage")
        if not isinstance(usage, dict):
            return
        cached_tokens = (usage.get("prompt_tokens_details", {}) or {}).get("cached_tokens", 0)
        self.input_tokens = usage.get("prompt_tokens", 0) - cached_tokens
        self.output_tokens = usage.get("completion_tokens", 0)
        self.cache_read_input_tokens = cached_tokens

    def forward_event(
        self, event_type: str, event: Dict, raw_data: str
    ) -> Iterator[tuple]:
        if not self.rewrite_model or "model" not in event:
            yield event_type, raw_data
            return

        rewritten = dict(event)
        rewritten["model"] = self.public_model
        yield event_type, json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))

    def extra_cache_fields(self) -> Dict:
        return {
            "upstream_provider": "configured_proxy",
            "upstream_profile": self.profile_name,
            "upstream_api": "chat_completions",
            **self.record_fields,
        }


class ProxyAnthropicMessagesStreamHandler(AnthropicDirectStreamHandler):
    """Pass Anthropic Messages SSE through while recording proxy metadata.

    Anthropic streams terminate with ``message_stop`` rather than ``[DONE]``.
    The parent handler also extracts Anthropic prompt-cache usage and emits
    protocol-compatible ping/error events.
    """

    log_prefix = "[Configured Proxy Anthropic Messages]"

    def __init__(
        self,
        *args,
        endpoint: str,
        profile_name: str,
        public_model: str,
        rewrite_model: bool,
        record_fields: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.endpoint = endpoint
        self.profile_name = profile_name
        self.public_model = public_model
        self.rewrite_model = rewrite_model
        self.record_fields = dict(record_fields or {})

    def forward_event(
        self, event_type: str, event: Dict, raw_data: str
    ) -> Iterator[tuple]:
        if not self.rewrite_model or event_type != "message_start":
            yield event_type, raw_data
            return

        message = event.get("message")
        if not isinstance(message, dict) or "model" not in message:
            yield event_type, raw_data
            return

        rewritten = dict(event)
        rewritten_message = dict(message)
        rewritten_message["model"] = self.public_model
        rewritten["message"] = rewritten_message
        yield event_type, json.dumps(
            rewritten, ensure_ascii=False, separators=(",", ":")
        )

    def extra_cache_fields(self) -> Dict:
        return {
            "upstream_provider": "configured_proxy",
            "upstream_profile": self.profile_name,
            "upstream_api": "messages",
            **self.record_fields,
        }
