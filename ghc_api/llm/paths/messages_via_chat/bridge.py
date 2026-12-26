"""Anthropic Messages <-> OpenAI Chat Completions bridge.

Pure translation functions and streaming state machine for the
``messages_via_chat`` path (Anthropic ``/v1/messages`` served through Copilot's
``/chat/completions``). No dependency on Flask, ``requests``, or the cache."""

import json
import uuid
from typing import Any, Dict, List, Optional

from ....copilot.chat_conventions import (
    attach_reasoning,
    build_chat_reasoning_signature,
    chat_reasoning_opaque,
    is_chat_reasoning_for,
    reasoning_fields,
)
from ....copilot.models import translate_model_name


def apply_system_prompt_filters(system_text: str) -> str:
    """Remove the strings listed in ``system_prompt_remove`` from system prompt text."""
    from ....state import state
    from ....analytics.counters import counters

    # Remove specified strings from system prompt
    for remove_str in state.system_prompt_remove:
        if remove_str in system_text:
            system_text = system_text.replace(remove_str, "")
            counters.incr("mod.system_prompt_remove")
            print(f"[Content Filter] Removed from system prompt: {remove_str[:50]}{'...' if len(remove_str) > 50 else ''}")

    return system_text


def apply_tool_result_suffix_filter(content: str) -> str:
    """Remove trailing suffixes from tool result content.

    Only removes strings if they appear at the END of the content.
    """
    from ....state import state
    from ....analytics.counters import counters

    for suffix in state.tool_result_suffix_remove:
        if content.endswith(suffix):
            content = content[:-len(suffix)]
            counters.incr("mod.tool_result_suffix_remove")
            print(f"[Content Filter] Removed suffix from tool result: {suffix[:50]}{'...' if len(suffix) > 50 else ''}")

    return content


def _wrap_system_reminder(text: str) -> str:
    """Wrap mid-conversation system text in <system-reminder> tags unless already wrapped as a single outer block."""
    open_tag, close_tag = "<system-reminder>", "</system-reminder>"
    stripped = text.strip()
    if stripped.startswith(open_tag) and stripped.endswith(close_tag):
        inner = stripped[len(open_tag):-len(close_tag)]
        if open_tag not in inner and close_tag not in inner:
            return text
    return f"{open_tag}\n{text}\n{close_tag}"


def translate_anthropic_to_openai(payload: Dict) -> Dict:
    """Translate Anthropic API format to OpenAI format"""
    messages = []
    model = translate_model_name(payload.get("model", ""))
    is_gemini = isinstance(model, str) and model.lower().startswith("gemini-")

    # Handle system prompt
    system = payload.get("system")
    if system:
        if isinstance(system, str):
            system_text = apply_system_prompt_filters(system)
            messages.append({"role": "system", "content": system_text})
        elif isinstance(system, list):
            # Filter out billing headers which cause errors in GitHub API
            filtered_system = [
                block.get("text", "") for block in system
                if isinstance(block, dict) and
                block.get("type") == "text" and
                "x-anthropic-billing-header" not in block.get("text", "")
            ]
            if filtered_system:
                system_text = "\n\n".join(filtered_system)
                system_text = apply_system_prompt_filters(system_text)
                messages.append({"role": "system", "content": system_text})

    # Translate messages
    for msg in payload.get("messages", []):
        role = msg.get("role")
        content = msg.get("content")

        if role == "user":
            if isinstance(content, list):
                # Handle tool results and other content blocks
                tool_results = [b for b in content if b.get("type") == "tool_result"]
                other_blocks = [b for b in content if b.get("type") != "tool_result"]

                # Tool results become tool messages
                for tr in tool_results:
                    tool_content = translate_tool_result_content(tr.get("content", ""))
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tr.get("tool_use_id"),
                        "content": tool_content,
                    })

                # Other content
                if other_blocks:
                    translated_content = translate_content_blocks(other_blocks)
                    if translated_content:
                        messages.append({"role": "user", "content": translated_content})
            else:
                messages.append({"role": "user", "content": content})

        elif role == "assistant":
            if isinstance(content, list):
                tool_uses = [b for b in content if b.get("type") == "tool_use"]
                # Reasoning this model produced on Chat Completions goes back as
                # reasoning_text/reasoning_opaque fields, as the Copilot client
                # sends it; other thinking stays visible text as before.
                reasoning_blocks = [
                    b for b in content
                    if b.get("type") == "thinking" and is_chat_reasoning_for(b.get("signature"), model)
                ]
                text_blocks = [
                    b for b in content
                    if b.get("type") in ("text", "thinking") and not any(b is r for r in reasoning_blocks)
                ]

                text_content = "\n\n".join(
                    b.get("text", "") if b.get("type") == "text" else b.get("thinking", "")
                    for b in text_blocks
                )

                if tool_uses:
                    assistant_message = {
                        "role": "assistant",
                        "content": text_content or None,
                        "tool_calls": [
                            {
                                "id": tu.get("id"),
                                "type": "function",
                                "function": {
                                    "name": tu.get("name"),
                                    "arguments": json.dumps(tu.get("input", {})),
                                },
                            }
                            for tu in tool_uses
                        ],
                    }
                else:
                    assistant_message = {"role": "assistant", "content": text_content}
                opaques = [chat_reasoning_opaque(b.get("signature"), model) for b in reasoning_blocks]
                attach_reasoning(
                    assistant_message,
                    [b.get("thinking", "") for b in reasoning_blocks],
                    next((o for o in reversed(opaques) if o), None),
                )
                messages.append(assistant_message)
            else:
                messages.append({"role": "assistant", "content": content})

        elif role in ("system", "developer"):
            # Copilot's Gemini Chat Completions adapter hoists every
            # role="system" message into top-level systemInstruction, which
            # busts conversation-history prompt caching and breaks chronological
            # ordering for mid-conversation notifications. Keep them in-place
            # as user messages wrapped in <system-reminder> on Gemini models.
            target_role = "user" if is_gemini else "system"
            if isinstance(content, list):
                translated_content = translate_content_blocks(content)
                if isinstance(translated_content, str):
                    filtered = apply_system_prompt_filters(translated_content)
                    if filtered.strip():
                        text = _wrap_system_reminder(filtered) if is_gemini else filtered
                        messages.append({"role": target_role, "content": text})
                elif isinstance(translated_content, list):
                    filtered_parts = []
                    for part in translated_content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            filtered_text = apply_system_prompt_filters(part.get("text", ""))
                            if filtered_text.strip():
                                text = _wrap_system_reminder(filtered_text) if is_gemini else filtered_text
                                filtered_parts.append({**part, "text": text})
                        else:
                            filtered_parts.append(part)
                    if filtered_parts:
                        messages.append({"role": target_role, "content": filtered_parts})
            elif isinstance(content, str) and content:
                filtered = apply_system_prompt_filters(content)
                if filtered.strip():
                    text = _wrap_system_reminder(filtered) if is_gemini else filtered
                    messages.append({"role": target_role, "content": text})

    # Build OpenAI payload
    openai_payload = {
        "model": model,
        "messages": messages,
        "max_tokens": payload.get("max_tokens"),
        "stream": payload.get("stream", False),
    }

    if payload.get("temperature") is not None:
        openai_payload["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        openai_payload["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        openai_payload["stop"] = payload["stop_sequences"]
    # The route's effort policy has already dropped levels the model does not
    # declare; Copilot's Chat Completions takes them as reasoning_effort.
    output_config = payload.get("output_config")
    if isinstance(output_config, dict) and isinstance(output_config.get("effort"), str):
        openai_payload["reasoning_effort"] = output_config["effort"]

    # Translate tools
    if payload.get("tools"):
        translated_tools = []
        for tool in payload["tools"]:
            if not isinstance(tool, dict):
                continue
            # Skip Anthropic server/built-in tool_search declarations (no input_schema)
            tool_type = tool.get("type")
            if isinstance(tool_type, str) and tool_type.startswith("tool_search_tool_"):
                continue
            translated_tools.append({
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description"),
                    "parameters": normalize_tool_parameters_schema(tool.get("input_schema")),
                },
            })
        if translated_tools:
            openai_payload["tools"] = translated_tools

    # Translate tool_choice
    tool_choice = payload.get("tool_choice")
    if tool_choice:
        choice_type = tool_choice.get("type")
        if choice_type == "auto":
            openai_payload["tool_choice"] = "auto"
        elif choice_type == "any":
            openai_payload["tool_choice"] = "required"
        elif choice_type == "none":
            openai_payload["tool_choice"] = "none"
        elif choice_type == "tool" and tool_choice.get("name"):
            openai_payload["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice["name"]},
            }

    return openai_payload


_SCHEMA_DICT_KEYS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_SINGLE_KEYS = ("additionalProperties", "additionalItems", "contains", "not", "if", "then", "else", "propertyNames")


def _type_includes(schema_type: Any, target: str) -> bool:
    return schema_type == target or (isinstance(schema_type, list) and target in schema_type)


def _normalize_schema_node(node: Any) -> Any:
    """Recursively normalize a JSON Schema node without mutating the input."""
    if not isinstance(node, dict):
        return node

    out: Dict[str, Any] = {}
    for k, v in node.items():
        if k in _SCHEMA_DICT_KEYS and isinstance(v, dict):
            out[k] = {pk: _normalize_schema_node(pv) for pk, pv in v.items()}
        elif k in _SCHEMA_LIST_KEYS and isinstance(v, list):
            out[k] = [_normalize_schema_node(item) for item in v]
        elif k == "items":
            if isinstance(v, dict):
                out[k] = _normalize_schema_node(v)
            elif isinstance(v, list):
                out[k] = [_normalize_schema_node(item) for item in v]
            else:
                out[k] = v
        elif k in _SCHEMA_SINGLE_KEYS and isinstance(v, dict):
            out[k] = _normalize_schema_node(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v

    # Gemini rejects ``enum`` placed directly on an ``array`` node; move element
    # enum values down into ``items.enum`` when compatible.
    if _type_includes(out.get("type"), "array") and "enum" in out:
        arr_enum = out.pop("enum")
        items = out.get("items")
        if (
            isinstance(items, dict)
            and "enum" not in items
            and isinstance(arr_enum, list)
            and (_type_includes(items.get("type"), "array") or not any(isinstance(x, list) for x in arr_enum))
        ):
            items["enum"] = arr_enum

    # Gemini rejects ``anyOf``/``oneOf`` object unions paired with sibling
    # ``type``/``required`` when the union node itself has no ``properties``.
    # Push ``type: "object"`` and ``required`` down into each object branch and
    # preserve nullability as a ``{"type": "null"}`` branch. Nodes that declare
    # ``properties`` alongside ``anyOf``/``oneOf`` (e.g. "at least one of these
    # fields is required") must keep their sibling ``type`` and are left alone.
    if "properties" not in out:
        for comb in ("anyOf", "oneOf"):
            branches = out.get(comb)
            if not isinstance(branches, list) or not any(
                isinstance(br, dict) and ("properties" in br or _type_includes(br.get("type"), "object"))
                for br in branches
            ):
                continue
            node_type = out.get("type")
            is_object = _type_includes(node_type, "object")
            if not is_object and "required" not in out:
                continue
            extra_types = [t for t in node_type if t != "object"] if isinstance(node_type, list) else []
            if is_object:
                out.pop("type", None)
            sib_req = out.pop("required", None)
            for br in branches:
                if isinstance(br, dict) and ("properties" in br or _type_includes(br.get("type"), "object")):
                    if "properties" in br and "type" not in br:
                        br["type"] = "object"
                    if isinstance(sib_req, list) and sib_req:
                        br_req = list(br.get("required") or [])
                        for req_key in sib_req:
                            if req_key not in br_req:
                                br_req.append(req_key)
                        br["required"] = br_req
            for extra_type in extra_types:
                if not any(isinstance(br, dict) and br.get("type") == extra_type for br in branches):
                    branches.append({"type": extra_type})

    if (
        _type_includes(out.get("type"), "object")
        and "properties" not in out
        and "anyOf" not in out
        and "oneOf" not in out
    ):
        out["properties"] = {}

    return out


def normalize_tool_parameters_schema(schema: Any) -> Dict[str, Any]:
    """Normalize Anthropic tool input_schema for OpenAI / Gemini chat/completions.

    Recursively fixes JSON Schema shapes that strict upstream backends reject
    with HTTP 400:
    - ``object`` nodes missing ``properties`` (at root or nested depth),
    - ``enum`` placed on an ``array`` node instead of its ``items``,
    - ``anyOf``/``oneOf`` object unions with sibling ``type``/``required`` and
      no ``properties`` on the union node itself.
    """
    if not isinstance(schema, dict) or not schema:
        return {"type": "object", "properties": {}}
    return _normalize_schema_node(schema)


def _anthropic_image_to_openai_part(block: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an Anthropic image content block to an OpenAI image_url part."""
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    source_type = source.get("type")
    if source_type == "url" and source.get("url"):
        url = source["url"]
    else:
        media_type = source.get("media_type") or "image/png"
        data = source.get("data") or ""
        url = f"data:{media_type};base64,{data}"
    return {
        "type": "image_url",
        "image_url": {"url": url},
    }


def _block_to_text_or_part(block: Any) -> Optional[Dict[str, Any]]:
    """Translate a single Anthropic content block to an OpenAI text or image_url part."""
    if not isinstance(block, dict):
        return {"type": "text", "text": str(block)} if block is not None else None
    btype = block.get("type")
    if btype == "text":
        return {"type": "text", "text": block.get("text", "")}
    if btype == "thinking":
        return {"type": "text", "text": block.get("thinking", "")}
    if btype == "image":
        return _anthropic_image_to_openai_part(block)
    if btype == "image_url":
        return block
    if btype == "tool_reference":
        tool_name = block.get("tool_name") or block.get("name") or ""
        text = f"Loaded tool: {tool_name}" if tool_name else json.dumps(block, ensure_ascii=False)
        return {"type": "text", "text": text}
    return {"type": "text", "text": json.dumps(block, ensure_ascii=False)}


def translate_tool_result_content(tool_content: Any) -> Any:
    """Translate Anthropic tool_result.content to OpenAI tool message content.

    Strings pass through the suffix filter. Block lists are converted to OpenAI
    content parts (image -> image_url, tool_reference -> text, etc.) when images
    are present, or joined into text when all blocks are textual.
    """
    if isinstance(tool_content, str):
        return apply_tool_result_suffix_filter(tool_content)
    if isinstance(tool_content, list):
        has_image = any(
            isinstance(b, dict) and b.get("type") in ("image", "image_url")
            for b in tool_content
        )
        if not has_image:
            texts: List[str] = []
            for b in tool_content:
                part = _block_to_text_or_part(b)
                if part and part.get("type") == "text":
                    texts.append(apply_tool_result_suffix_filter(part.get("text", "")))
            return "\n\n".join(texts)

        parts: List[Dict[str, Any]] = []
        for b in tool_content:
            part = _block_to_text_or_part(b)
            if part is None:
                continue
            if part.get("type") == "text":
                part = {"type": "text", "text": apply_tool_result_suffix_filter(part.get("text", ""))}
            parts.append(part)
        return parts if parts else ""
    if tool_content is None:
        return ""
    return json.dumps(tool_content, ensure_ascii=False)


def translate_content_blocks(blocks: List[Dict]) -> Any:
    """Translate Anthropic content blocks to OpenAI format"""
    has_image = any(
        isinstance(b, dict) and b.get("type") in ("image", "image_url")
        for b in blocks
    )

    if not has_image:
        # Just combine text
        texts = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "thinking":
                texts.append(b.get("thinking", ""))
            elif b.get("type") == "tool_reference":
                part = _block_to_text_or_part(b)
                if part:
                    texts.append(part.get("text", ""))
        return "\n\n".join(texts) if texts else None

    # Handle mixed content with images
    parts = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") in ("text", "thinking", "image", "image_url", "tool_reference"):
            part = _block_to_text_or_part(b)
            if part is not None:
                parts.append(part)
    return parts if parts else None


def map_openai_stop_reason_to_anthropic(reason: Optional[str]) -> Optional[str]:
    """Map OpenAI stop reason to Anthropic format"""
    mapping = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "refusal",
    }
    return mapping.get(reason) if reason else None


def translate_openai_to_anthropic(response: Dict, model: Optional[str] = None) -> Dict:
    """Translate OpenAI response to Anthropic format.

    *model* is the model the request was sent to: reasoning is wrapped in a
    carrier for it so the client sends it back (see translate_anthropic_to_openai).
    """
    content = []
    stop_reason = None

    for choice in response.get("choices", []):
        message = choice.get("message", {})

        reasoning_text, reasoning_opaque = reasoning_fields(message)
        if reasoning_text or reasoning_opaque:
            content.append({
                "type": "thinking",
                "thinking": reasoning_text or "",
                "signature": build_chat_reasoning_signature(model or response.get("model", ""), reasoning_opaque),
            })

        # Handle text content
        if message.get("content"):
            content.append({"type": "text", "text": message["content"]})

        # Handle tool calls
        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                # Safely parse arguments - handle malformed JSON from incomplete streams
                args_str = tc["function"].get("arguments", "{}")
                try:
                    args_input = json.loads(args_str) if args_str else {}
                except json.JSONDecodeError:
                    # If arguments are malformed (e.g., incomplete stream), use raw string
                    args_input = {"_raw_arguments": args_str}
                content.append({
                    "type": "tool_use",
                    "id": tc.get("id"),
                    "name": tc["function"]["name"],
                    "input": args_input,
                })

        if choice.get("finish_reason"):
            stop_reason = choice["finish_reason"]

    usage = response.get("usage", {})
    cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

    return {
        "id": response.get("id", str(uuid.uuid4())),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": response.get("model", ""),
        "stop_reason": map_openai_stop_reason_to_anthropic(stop_reason),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0) - cached_tokens,
            "output_tokens": usage.get("completion_tokens", 0),
            **({"cache_read_input_tokens": cached_tokens} if cached_tokens else {}),
        },
    }


class AnthropicStreamState:
    """State for translating streaming responses to Anthropic format"""
    def __init__(self, model: str = ""):
        self.message_start_sent = False
        self.content_block_index = 0
        self.content_block_open = False
        self.tool_calls: Dict[int, Dict] = {}
        # Model the request was sent to; reasoning carriers are bound to it.
        self.model = model
        self.thinking_open = False
        self.reasoning_opaque = None
        self.reasoning_opaque_signed = False


def _close_open_block(events: List[Dict], stream_state: AnthropicStreamState) -> None:
    if stream_state.thinking_open:
        events.append({
            "type": "content_block_delta",
            "index": stream_state.content_block_index,
            "delta": {
                "type": "signature_delta",
                "signature": build_chat_reasoning_signature(stream_state.model, stream_state.reasoning_opaque),
            },
        })
        stream_state.reasoning_opaque_signed = stream_state.reasoning_opaque is not None
        stream_state.thinking_open = False
    if stream_state.content_block_open:
        events.append({"type": "content_block_stop", "index": stream_state.content_block_index})
        stream_state.content_block_index += 1
        stream_state.content_block_open = False


def _open_thinking_block(events: List[Dict], stream_state: AnthropicStreamState) -> None:
    _close_open_block(events, stream_state)
    events.append({
        "type": "content_block_start",
        "index": stream_state.content_block_index,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    })
    stream_state.content_block_open = True
    stream_state.thinking_open = True


def _translate_reasoning(delta: Dict, events: List[Dict], stream_state: AnthropicStreamState) -> None:
    """Gemini's reasoning_text/reasoning_opaque become a thinking block whose
    signature carries the opaque value back on the next request.

    Reasoning is handled before the chunk's text and tool calls: Gemini sends
    the opaque value in the same chunk as the first tool call, so the thinking
    block still precedes the tool_use block.
    """
    text, opaque = reasoning_fields(delta)
    if opaque:
        stream_state.reasoning_opaque = opaque
        stream_state.reasoning_opaque_signed = False
    if text:
        if not stream_state.thinking_open:
            _open_thinking_block(events, stream_state)
        events.append({
            "type": "content_block_delta",
            "index": stream_state.content_block_index,
            "delta": {"type": "thinking_delta", "thinking": text},
        })
    elif opaque and not stream_state.thinking_open and stream_state.content_block_index == 0 and not stream_state.content_block_open:
        _open_thinking_block(events, stream_state)


def translate_chunk_to_anthropic_events(chunk: Dict, stream_state: AnthropicStreamState) -> List[Dict]:
    """Translate OpenAI streaming chunk to Anthropic events"""
    events = []

    if not chunk.get("choices"):
        return events

    choice = chunk["choices"][0]
    delta = choice.get("delta", {})

    # Send message_start if not sent yet
    if not stream_state.message_start_sent:
        usage = chunk.get("usage", {})
        cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

        events.append({
            "type": "message_start",
            "message": {
                "id": chunk.get("id", str(uuid.uuid4())),
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": chunk.get("model", ""),
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0) - cached_tokens,
                    "output_tokens": 0,
                    **({"cache_read_input_tokens": cached_tokens} if cached_tokens else {}),
                },
            },
        })
        stream_state.message_start_sent = True

    _translate_reasoning(delta, events, stream_state)
    if stream_state.thinking_open and (delta.get("content") or delta.get("tool_calls")):
        _close_open_block(events, stream_state)

    # Handle text content
    if delta.get("content"):
        # Check if we need to close a tool block
        if stream_state.content_block_open and any(
            tc.get("anthropic_block_index") == stream_state.content_block_index
            for tc in stream_state.tool_calls.values()
        ):
            events.append({
                "type": "content_block_stop",
                "index": stream_state.content_block_index,
            })
            stream_state.content_block_index += 1
            stream_state.content_block_open = False

        if not stream_state.content_block_open:
            events.append({
                "type": "content_block_start",
                "index": stream_state.content_block_index,
                "content_block": {"type": "text", "text": ""},
            })
            stream_state.content_block_open = True

        events.append({
            "type": "content_block_delta",
            "index": stream_state.content_block_index,
            "delta": {"type": "text_delta", "text": delta["content"]},
        })

    # Handle tool calls
    if delta.get("tool_calls"):
        for tc in delta["tool_calls"]:
            tc_index = tc.get("index", 0)

            if tc.get("id") and tc.get("function", {}).get("name"):
                # New tool call starting
                if stream_state.content_block_open:
                    events.append({
                        "type": "content_block_stop",
                        "index": stream_state.content_block_index,
                    })
                    stream_state.content_block_index += 1
                    stream_state.content_block_open = False

                block_index = stream_state.content_block_index
                stream_state.tool_calls[tc_index] = {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "anthropic_block_index": block_index,
                }

                events.append({
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": {},
                    },
                })
                stream_state.content_block_open = True

            if tc.get("function", {}).get("arguments"):
                tc_info = stream_state.tool_calls.get(tc_index)
                if tc_info:
                    events.append({
                        "type": "content_block_delta",
                        "index": tc_info["anthropic_block_index"],
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc["function"]["arguments"],
                        },
                    })

    # Handle finish
    if choice.get("finish_reason"):
        _close_open_block(events, stream_state)
        if (
            stream_state.reasoning_opaque
            and not stream_state.reasoning_opaque_signed
            and (choice.get("finish_reason") == "tool_calls" or bool(stream_state.tool_calls))
        ):
            # On tool-calling turns, carry a late opaque value in a trailing
            # empty thinking block so Gemini's required thought signature still
            # round-trips. On text-only stop turns the signature is optional,
            # while a trailing thinking block after text breaks Anthropic
            # clients (e.g. Claude Code WebFetch and `claude -p`) that read the
            # final content block.
            _open_thinking_block(events, stream_state)
            _close_open_block(events, stream_state)

        usage = chunk.get("usage", {})
        cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

        events.append({
            "type": "message_delta",
            "delta": {
                "stop_reason": map_openai_stop_reason_to_anthropic(choice["finish_reason"]),
                "stop_sequence": None,
            },
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0) - cached_tokens,
                "output_tokens": usage.get("completion_tokens", 0),
                **({"cache_read_input_tokens": cached_tokens} if cached_tokens else {}),
            },
        })
        events.append({"type": "message_stop"})

    return events


def reconstruct_openai_response_from_chunks(chunks: List[Dict]) -> Dict:
    """Reconstruct a complete OpenAI response from streaming chunks"""
    if not chunks:
        return {}

    # Get metadata from first chunk
    first_chunk = chunks[0]
    response_id = first_chunk.get("id", "")
    model = first_chunk.get("model", "")
    created = first_chunk.get("created", 0)

    # Accumulate content and tool calls
    content_parts = []
    reasoning_parts = []
    reasoning_opaque = None
    tool_calls: Dict[int, Dict] = {}
    finish_reason = None
    usage = {}

    for chunk in chunks:
        if chunk.get("usage"):
            usage = chunk["usage"]

        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})

            reasoning_text, opaque = reasoning_fields(delta)
            if reasoning_text:
                reasoning_parts.append(reasoning_text)
            if opaque:
                reasoning_opaque = opaque

            if delta.get("content"):
                content_parts.append(delta["content"])

            if delta.get("tool_calls"):
                for tc in delta["tool_calls"]:
                    tc_index = tc.get("index", 0)
                    if tc_index not in tool_calls:
                        tool_calls[tc_index] = {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tc.get("id"):
                        tool_calls[tc_index]["id"] = tc["id"]
                    if tc.get("function", {}).get("name"):
                        tool_calls[tc_index]["function"]["name"] = tc["function"]["name"]
                    if tc.get("function", {}).get("arguments"):
                        tool_calls[tc_index]["function"]["arguments"] += tc["function"]["arguments"]

            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    # Build the reconstructed response
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }

    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls.keys())]
    if reasoning_parts:
        message["reasoning_text"] = "".join(reasoning_parts)
    if reasoning_opaque:
        message["reasoning_opaque"] = reasoning_opaque

    return {
        "id": response_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    }
