"""Copilot Chat Completions conventions taken from the VS Code Copilot client.

ghc-api builds its own ``/chat/completions`` bodies when it translates
Anthropic Messages (``llm/paths/messages_via_chat``) or bridges Responses to
Gemini (``llm/paths/responses_via_chat``).  The official client
(microsoft/vscode ``extensions/copilot``) sends three things on that wire that
those paths used to omit:

* **Reasoning round trip.**  Gemini returns its thought signature as
  ``reasoning_opaque`` (plus a readable ``reasoning_text`` summary).  The
  client echoes both as fields of the assistant message that carried them
  (``CopilotChatEndpoint.getCompletionsCallback``).  ghc-api has no server
  state, so the opaque value travels with the client's own history inside a
  reasoning carrier (see ``reasoning_carrier.py``).
* **Prompt cache breakpoints.**  Up to four ``copilot_cache_control``
  markers per request, placed by ``addCacheBreakpoints``
  (``src/extension/intents/node/cacheBreakpoints.ts``).
* **Interaction headers.**  ``X-Interaction-Id`` (one per user request),
  ``X-Interaction-Type``/``OpenAI-Intent`` and ``X-Agent-Task-Id``
  (``chatMLFetcher.ts``, ``networking.ts``).
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..llm.common.reasoning_carrier import build_reasoning_carrier, parse_reasoning_carrier


# Wire profile recorded in reasoning carriers produced from Chat Completions.
CHAT_REASONING_PROFILE = "copilot_chat_completions"

# The official client's field names, in its order of preference (stream.ts).
_REASONING_TEXT_FIELDS = ("reasoning_text", "reasoning_content", "reasoning", "cot_summary")
_REASONING_OPAQUE_FIELDS = ("reasoning_opaque", "cot_id")

MAX_CACHE_BREAKPOINTS = 4
CACHE_CONTROL = {"type": "ephemeral"}
AGENT_INTERACTION_TYPE = "conversation-agent"

_INTERACTION_NAMESPACE = uuid.UUID("6a3c9a52-58f4-4f0b-9a1e-2f7d0f0c6d41")


def reasoning_fields(source: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(text, opaque)`` from a Chat Completions delta or message."""
    if not isinstance(source, dict):
        return None, None
    text = next((source[f] for f in _REASONING_TEXT_FIELDS if isinstance(source.get(f), str)), None)
    opaque = next((source[f] for f in _REASONING_OPAQUE_FIELDS if isinstance(source.get(f), str) and source[f]), None)
    return text, opaque


def build_chat_reasoning_signature(model: str, opaque: Optional[str]) -> str:
    """Carrier for one Chat Completions reasoning (``opaque`` may be None for text-only reasoning)."""
    return build_reasoning_carrier(model=model, wire_profile=CHAT_REASONING_PROFILE, encrypted_content=opaque)


def is_chat_reasoning_for(signature: Any, model: str) -> bool:
    """Whether *signature* is a Chat Completions reasoning carrier produced by *model*.

    Foreign signatures (native Anthropic, Responses carriers, another model)
    and malformed carriers are not: the official client only replays
    reasoning that the same model produced on the same API.
    """
    try:
        carrier = parse_reasoning_carrier(signature)
    except ValueError:
        return False
    return carrier is not None and carrier.wire_profile == CHAT_REASONING_PROFILE and carrier.model == model


def chat_reasoning_opaque(signature: Any, model: str) -> Optional[str]:
    """The ``reasoning_opaque`` stored in *signature* if :func:`is_chat_reasoning_for` holds."""
    if not is_chat_reasoning_for(signature, model):
        return None
    return parse_reasoning_carrier(signature).encrypted_content


def attach_reasoning(message: Dict[str, Any], texts: Iterable[str], opaque: Optional[str]) -> None:
    """Set the official client's reasoning fields on an outgoing assistant message.

    Like the official client, only reasoning with an opaque value is replayed;
    ``reasoning_text`` alone is never sent.
    """
    if not opaque:
        return
    message["reasoning_opaque"] = opaque
    text = "".join(t for t in texts if t)
    if text:
        message["reasoning_text"] = text


def _has_breakpoint(message: Dict[str, Any]) -> bool:
    return "copilot_cache_control" in message


def _supports_breakpoint(message: Dict[str, Any]) -> bool:
    """Only messages with text-like content can carry a breakpoint (supportsCacheBreakpoint)."""
    content = message.get("content")
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        return any(
            isinstance(part, dict) and part.get("type") in ("text", "image_url", "input_audio", "file", "refusal")
            for part in content
        )
    return False


def add_cache_breakpoints(messages: List[Dict[str, Any]]) -> int:
    """Place ``copilot_cache_control`` markers the way the official client does.

    Walking back from the end: the last tool result of each round and the
    current user message, then (above the current user message) assistant
    messages without tool calls; leftovers go to the leading system/user
    messages.  At most four per request, including any the client set.
    Returns the number of markers added.  Mutates *messages* in place.
    """
    count = MAX_CACHE_BREAKPOINTS - sum(1 for m in messages if isinstance(m, dict) and _has_breakpoint(m))
    if count <= 0:
        return 0
    added = 0
    below_current_user = True
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or _has_breakpoint(message):
            continue
        role = message.get("role")
        following = messages[index + 1] if index + 1 < len(messages) else None
        last_tool_in_round = role == "tool" and (not isinstance(following, dict) or following.get("role") != "tool")
        final_assistant = role == "assistant" and not message.get("tool_calls")
        if ((below_current_user and (last_tool_in_round or role == "user")) or final_assistant) and _supports_breakpoint(message):
            message["copilot_cache_control"] = dict(CACHE_CONTROL)
            added += 1
            count -= 1
            if count <= 0:
                return added
        if role == "user":
            below_current_user = False
    for message in messages:
        if count <= 0 or not isinstance(message, dict) or message.get("role") not in ("system", "user"):
            break
        if not _has_breakpoint(message) and _supports_breakpoint(message):
            message["copilot_cache_control"] = dict(CACHE_CONTROL)
            added += 1
            count -= 1
    return added


def interaction_headers(session: Optional[str], turn: int, request_id: Optional[str] = None) -> Dict[str, str]:
    """Agent interaction headers for one request of a conversation.

    The official client starts a new interaction id for each user request and
    keeps it for every tool round of that request.  ghc-api is stateless, so the
    id is derived from the client's session id and the number of user turns.
    Without a session id only the interaction type is sent.
    """
    headers = {"X-Interaction-Type": AGENT_INTERACTION_TYPE, "OpenAI-Intent": AGENT_INTERACTION_TYPE}
    if session:
        headers["X-Interaction-Id"] = str(uuid.uuid5(_INTERACTION_NAMESPACE, f"{session}:{turn}"))
    if request_id:
        headers["X-Agent-Task-Id"] = request_id
    return headers


def is_empty_gemini_chat_chunk(chunk: Any) -> bool:
    """Whether a Chat Completions SSE chunk contains only role/usage metadata, with no model output."""
    if not isinstance(chunk, dict) or chunk.get("error"):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("finish_reason"):
            return False
        if any(value for key, value in choice.items() if key not in ("index", "delta", "finish_reason")):
            return False
        delta = choice.get("delta")
        if delta is not None and not isinstance(delta, dict):
            return False
        delta = delta or {}
        if any(value for key, value in delta.items() if key != "role"):
            return False
        if delta.get("role") not in (None, "assistant"):
            return False
    return True


__all__ = [
    "AGENT_INTERACTION_TYPE",
    "CHAT_REASONING_PROFILE",
    "MAX_CACHE_BREAKPOINTS",
    "add_cache_breakpoints",
    "attach_reasoning",
    "build_chat_reasoning_signature",
    "chat_reasoning_opaque",
    "interaction_headers",
    "is_chat_reasoning_for",
    "is_empty_gemini_chat_chunk",
    "reasoning_fields",
]
