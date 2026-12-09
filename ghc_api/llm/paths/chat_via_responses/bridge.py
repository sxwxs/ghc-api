"""OpenAI Chat Completions <-> OpenAI Responses bridge.

Pure request/response translators and streaming state machine for the
``chat_via_responses`` path (``/v1/chat/completions`` served through Copilot's
``/v1/responses``). No dependency on Flask, ``requests``, or the cache.
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from ....copilot.models import supported_reasoning_efforts
from ...common.responses_payload import responses_usage_counts


def _message_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in ("text", "input_text", "output_text"):
                parts.append(part.get("text", ""))
            elif part_type == "image_url":
                image_url = part.get("image_url", {})
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if url:
                    parts.append(f"[image: {url}]")
        return "\n".join(part for part in parts if part)
    return str(content)


def _chat_content_to_responses_content(content, role: str = "user"):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts = []
    text_parts = []
    has_structured_part = False
    for part in content:
        if not isinstance(part, dict):
            continue

        part_type = part.get("type")
        if part_type in ("text", "input_text", "output_text"):
            text = part.get("text", "")
            if text:
                text_parts.append(text)
                parts.append({
                    "type": "output_text" if role == "assistant" else "input_text",
                    "text": text,
                })
        elif part_type == "image_url":
            image_url = part.get("image_url", {})
            if isinstance(image_url, dict):
                url = image_url.get("url")
                detail = image_url.get("detail")
            else:
                url = image_url
                detail = None
            if url:
                image_part = {
                    "type": "input_image",
                    "image_url": url,
                }
                if detail:
                    image_part["detail"] = detail
                parts.append(image_part)
                has_structured_part = True
        elif part_type == "input_image":
            parts.append(part)
            has_structured_part = True

    if has_structured_part:
        return parts
    return "\n".join(text_parts)


def _tool_arguments_to_string(arguments) -> str:
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments)
    except Exception:
        return str(arguments)


def _chat_tool_call_to_responses_item(tool_call: Dict) -> Dict | None:
    if not isinstance(tool_call, dict):
        return None
    if tool_call.get("type") != "function":
        return None

    function = tool_call.get("function")
    if not isinstance(function, dict) or not function.get("name"):
        return None

    return {
        "type": "function_call",
        "call_id": tool_call.get("id") or f"call_{uuid.uuid4().hex}",
        "name": function.get("name", ""),
        "arguments": _tool_arguments_to_string(function.get("arguments", "")),
    }


def _model_reasoning_effort(model_id: str, effort):
    """Use low for models that cannot turn reasoning off."""
    if effort == "none":
        supported = supported_reasoning_efforts(model_id)
        if "none" not in supported and "low" in supported:
            return "low"
    return effort


def _chat_completions_to_responses_payload(payload: Dict) -> Dict:
    responses_payload = {
        "model": payload.get("model"),
        "input": [],
        "stream": bool(payload.get("stream")),
    }

    instructions = []
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            continue

        role = message.get("role", "user")
        content = message.get("content")
        if role in ("system", "developer"):
            text = _message_text(content)
            if text:
                instructions.append(text)
            continue

        if role in ("tool", "function"):
            call_id = message.get("tool_call_id") or message.get("call_id") or message.get("name")
            if call_id:
                responses_payload["input"].append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _message_text(content),
                })
            continue

        if role == "assistant":
            assistant_content = _chat_content_to_responses_content(content, role="assistant")
            if assistant_content:
                responses_payload["input"].append({
                    "role": "assistant",
                    "content": assistant_content,
                })
            for tool_call in message.get("tool_calls", []) or []:
                responses_item = _chat_tool_call_to_responses_item(tool_call)
                if responses_item:
                    responses_payload["input"].append(responses_item)
            continue

        if role not in ("user",):
            role = "user"

        responses_content = _chat_content_to_responses_content(content, role=role)

        responses_payload["input"].append({
            "role": role,
            "content": responses_content,
        })

    if instructions:
        responses_payload["instructions"] = "\n\n".join(instructions)

    field_map = {
        "temperature": "temperature",
        "top_p": "top_p",
        "parallel_tool_calls": "parallel_tool_calls",
        "reasoning": "reasoning",
    }
    for source, target in field_map.items():
        if source in payload:
            responses_payload[target] = payload[source]

    reasoning = responses_payload.get("reasoning", {})
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort", payload.get("reasoning_effort"))
        if effort is not None:
            responses_payload["reasoning"] = {
                **reasoning, "effort": _model_reasoning_effort(responses_payload["model"], effort),
            }

    if payload.get("max_completion_tokens") is not None:
        responses_payload["max_output_tokens"] = payload["max_completion_tokens"]
    elif payload.get("max_tokens") is not None:
        responses_payload["max_output_tokens"] = payload["max_tokens"]

    # Copilot rejects output limits below 16 for Astra on the Responses endpoint.
    limit = responses_payload.get("max_output_tokens")
    if responses_payload["model"] == "gpt-6.2-astra" and type(limit) is int and 0 < limit < 16:
        responses_payload["max_output_tokens"] = 16

    if payload.get("stop") is not None:
        responses_payload["stop"] = payload["stop"]

    if payload.get("tools") is not None:
        responses_payload["tools"] = _chat_tools_to_responses_tools(payload["tools"])

    if payload.get("tool_choice") is not None:
        responses_payload["tool_choice"] = _chat_tool_choice_to_responses_tool_choice(payload["tool_choice"])

    return responses_payload


def _chat_tools_to_responses_tools(tools) -> list:
    if not isinstance(tools, list):
        return []

    translated_tools = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue

        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            function = tool["function"]
            if function.get("name"):
                translated_tools.append({
                    "type": "function",
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                })
        else:
            translated_tools.append(tool)

    return translated_tools


def _chat_tool_choice_to_responses_tool_choice(tool_choice):
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        if isinstance(function, dict) and function.get("name"):
            return {"type": "function", "name": function["name"]}
    return tool_choice


def _extract_responses_text(response_body: Dict) -> str:
    output_text = response_body.get("output_text")
    if isinstance(output_text, str):
        return output_text

    parts = []
    for item in response_body.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("output_text", "text"):
                parts.append(block.get("text", ""))
    return "".join(parts)


def _responses_usage_to_chat_usage(usage: Dict) -> Dict:
    input_tokens = usage.get("input_tokens", 0) if isinstance(usage, dict) else 0
    output_tokens = usage.get("output_tokens", 0) if isinstance(usage, dict) else 0
    result = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens", input_tokens + output_tokens) if isinstance(usage, dict) else input_tokens + output_tokens,
    }
    if isinstance(usage, dict) and usage.get("input_tokens_details"):
        result["prompt_tokens_details"] = usage["input_tokens_details"]
    return result


def _responses_to_chat_completion(response_body: Dict, original_model: str) -> Dict:
    usage = response_body.get("usage", {}) if isinstance(response_body, dict) else {}
    content = _extract_responses_text(response_body) if isinstance(response_body, dict) else ""
    tool_calls = _extract_responses_tool_calls(response_body) if isinstance(response_body, dict) else []
    message = {
        "role": "assistant",
        "content": content if content or not tool_calls else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": response_body.get("id", str(uuid.uuid4())) if isinstance(response_body, dict) else str(uuid.uuid4()),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": original_model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": _responses_usage_to_chat_usage(usage),
    }


def _extract_responses_tool_calls(response_body: Dict) -> list:
    tool_calls = []
    for item in response_body.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        tool_calls.append({
            "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {
                "name": item.get("name", ""),
                "arguments": item.get("arguments", ""),
            },
        })
    return tool_calls


def _chat_completion_chunk(chunk_id: str, model: str, delta: Dict = None,
                           finish_reason: str = None, usage: Dict = None) -> Dict:
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta or {},
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _normalize_stream_tool_calls(chunk: Dict, tool_index_map: Dict[int, int]) -> Dict:
    """Normalize native Copilot chat tool-call chunks to OpenAI client expectations."""
    for choice in chunk.get("choices", []) or []:
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue

        tool_calls = delta.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue

        if "content" not in delta:
            delta["content"] = None

        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue

            upstream_index = tool_call.get("index", 0)
            if not isinstance(upstream_index, int):
                upstream_index = 0
            if upstream_index not in tool_index_map:
                tool_index_map[upstream_index] = len(tool_index_map)
            tool_call["index"] = tool_index_map[upstream_index]

            function = tool_call.get("function")
            if isinstance(function, dict) and "name" in function and "arguments" not in function:
                function["arguments"] = ""

    return chunk


class ResponsesToChatStreamTranslator:
    """State machine translating OpenAI Responses SSE events into Chat Completions chunks."""

    def __init__(self, chunk_id: str, model: str) -> None:
        self.chunk_id = chunk_id
        self.model = model
        self.response_chunks: List[Dict[str, Any]] = []
        self.accumulated_text: List[str] = []
        self.response_data: Dict[str, Any] = {}
        self.tool_index_by_output_index: Dict[int, int] = {}
        self.saw_tool_call: bool = False
        self.role_sent: bool = False
        self.failed: bool = False
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.cache_creation_input_tokens: int = 0
        self.cache_read_input_tokens: int = 0

    def translate_event(self, event: Dict[str, Any]) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Process one parsed Responses SSE event.

        Returns ``(chunks_to_emit, error_payload_or_none)``.
        """
        out: List[Dict[str, Any]] = []
        event_type = event.get("type", "")

        if event_type == "response.output_text.delta":
            text_delta = event.get("delta", "")
            if text_delta:
                if not self.role_sent:
                    role_chunk = _chat_completion_chunk(
                        self.chunk_id, self.model, delta={"content": None, "role": "assistant"},
                    )
                    self.response_chunks.append(role_chunk)
                    self.role_sent = True
                    out.append(role_chunk)
                self.accumulated_text.append(text_delta)
                chunk = _chat_completion_chunk(self.chunk_id, self.model, delta={"content": text_delta})
                self.response_chunks.append(chunk)
                out.append(chunk)

        elif event_type == "response.output_item.added":
            item = event.get("item", {}) or {}
            if item.get("type") == "function_call":
                output_index = event.get("output_index", len(self.tool_index_by_output_index))
                tool_index = len(self.tool_index_by_output_index)
                self.tool_index_by_output_index[output_index] = tool_index
                self.saw_tool_call = True
                tool_delta: Dict[str, Any] = {
                    "content": None,
                    "tool_calls": [{
                        "index": tool_index,
                        "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}",
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": ""},
                    }],
                }
                if not self.role_sent:
                    tool_delta["role"] = "assistant"
                    self.role_sent = True
                chunk = _chat_completion_chunk(self.chunk_id, self.model, delta=tool_delta)
                self.response_chunks.append(chunk)
                out.append(chunk)

        elif event_type == "response.function_call_arguments.delta":
            output_index = event.get("output_index")
            if output_index in self.tool_index_by_output_index:
                chunk = _chat_completion_chunk(
                    self.chunk_id,
                    self.model,
                    delta={
                        "content": None,
                        "tool_calls": [{
                            "index": self.tool_index_by_output_index[output_index],
                            "function": {"arguments": event.get("delta", "")},
                        }],
                    },
                )
                self.response_chunks.append(chunk)
                out.append(chunk)

        elif event_type == "response.completed":
            self.response_data = event.get("response", {}) or {}
            usage = self.response_data.get("usage", {})
            chat_usage = _responses_usage_to_chat_usage(usage)
            counts = responses_usage_counts(usage)
            self.input_tokens = counts["input_tokens"]
            self.output_tokens = counts["output_tokens"]
            self.cache_creation_input_tokens = counts["cache_creation_input_tokens"]
            self.cache_read_input_tokens = counts["cache_read_input_tokens"]
            if not self.role_sent:
                role_chunk = _chat_completion_chunk(
                    self.chunk_id, self.model, delta={"content": None, "role": "assistant"},
                )
                self.response_chunks.append(role_chunk)
                self.role_sent = True
                out.append(role_chunk)
            finish_chunk = _chat_completion_chunk(
                self.chunk_id,
                self.model,
                delta={"content": None},
                finish_reason="tool_calls" if self.saw_tool_call else "stop",
                usage=chat_usage,
            )
            self.response_chunks.append(finish_chunk)
            out.append(finish_chunk)

        elif event_type == "response.failed":
            self.failed = True
            self.response_data = event.get("response", {}) or event
            error_payload = self.response_data.get("error") if isinstance(self.response_data, dict) else None
            if not error_payload:
                error_payload = {"message": "Responses API stream failed"}
            return out, error_payload

        elif event_type == "error":
            self.failed = True
            self.response_data = event
            nested = event.get("error")
            if isinstance(nested, dict) and nested:
                error_payload = nested
            else:
                error_payload = {k: v for k, v in event.items() if k != "type"} or {
                    "message": "Responses API stream error"
                }
            return out, error_payload

        return out, None

    def final_response_body(self, error_occurred: bool) -> Dict[str, Any]:
        if not self.response_data and self.accumulated_text:
            return _responses_to_chat_completion({
                "id": self.chunk_id,
                "output_text": "".join(self.accumulated_text),
                "usage": {
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                },
            }, self.model)
        if self.response_data and not error_occurred and self.response_data.get("object") != "chat.completion":
            return _responses_to_chat_completion(self.response_data, self.model)
        if error_occurred and not self.response_data:
            return {"error": "Stream interrupted"}
        return self.response_data
