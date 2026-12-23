"""Copilot Chat Completions conventions for Gemini (reasoning round trip, cache breakpoints, interaction headers).

The expected wire shapes follow the VS Code Copilot client (microsoft/vscode
extensions/copilot): CopilotChatEndpoint.getCompletionsCallback,
intents/node/cacheBreakpoints.ts and prompt/node/chatMLFetcher.ts.
"""

import copy
import json
import unittest
from contextlib import ExitStack
from unittest import mock

from support import isolated_request_cache
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.app import create_app
from ghc_api.storage.cache import RequestCache
from ghc_api.llm.paths.responses_via_chat.bridge import responses_to_chat_payload
from ghc_api.copilot.chat_conventions import (
    add_cache_breakpoints,
    build_chat_reasoning_signature,
    chat_reasoning_opaque,
    interaction_headers,
    is_chat_reasoning_for,
)
from ghc_api.llm.common.reasoning_carrier import (
    build_reasoning_carrier,
    strip_reasoning_carriers_from_messages_payload,
)
from ghc_api.llm.paths.messages_via_chat import handler as messages_via_chat_module
from ghc_api.state import state
from ghc_api.llm.paths.messages_via_chat.bridge import (
    AnthropicStreamState,
    translate_chunk_to_anthropic_events,
)
from ghc_api.llm.paths.messages_via_chat.bridge import (
    translate_anthropic_to_openai,
    translate_openai_to_anthropic,
)

MODEL = "gemini-4-neon"
MARK = {"copilot_cache_control": {"type": "ephemeral"}}
MODELS = {"data": [{
    "id": MODEL,
    "supported_endpoints": ["/chat/completions"],
    "capabilities": {"supports": {"reasoning_effort": ["low", "medium", "high", "xhigh"]}},
}]}


def _marked(messages):
    return [i for i, m in enumerate(messages) if "copilot_cache_control" in m]


class CacheBreakpointsTest(unittest.TestCase):
    def test_agent_loop_marks_last_tool_results_current_user_and_final_answers(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "tool_call_id": "a", "content": "ra"},
            {"role": "tool", "tool_call_id": "b", "content": "rb"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c"}]},
            {"role": "tool", "tool_call_id": "c", "content": "rc"},
        ]
        self.assertEqual(add_cache_breakpoints(messages), 4)
        # Last tool result of each round, the current user message, then the
        # final answer above it; never an assistant message with tool calls.
        self.assertEqual(_marked(messages), [2, 3, 6, 8])
        self.assertEqual(messages[8]["copilot_cache_control"], {"type": "ephemeral"})

    def test_leftover_markers_go_to_leading_system_and_user_messages(self):
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        self.assertEqual(add_cache_breakpoints(messages), 2)
        self.assertEqual(_marked(messages), [0, 1])

    def test_client_markers_count_against_the_limit_and_empty_messages_are_skipped(self):
        messages = [
            {"role": "system", "content": "sys", **MARK},
            {"role": "user", "content": "q", **MARK},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "r"}]},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "b"}]},
            {"role": "tool", "tool_call_id": "b", "content": "r2"},
        ]
        self.assertEqual(add_cache_breakpoints(messages), 2)
        self.assertEqual(_marked(messages), [0, 1, 4, 6])
        self.assertEqual(add_cache_breakpoints(messages), 0)


class InteractionHeadersTest(unittest.TestCase):
    def test_one_interaction_per_user_request(self):
        first = interaction_headers("session-1", 1, "req-a")
        self.assertEqual(first["X-Interaction-Type"], "conversation-agent")
        self.assertEqual(first["OpenAI-Intent"], "conversation-agent")
        self.assertEqual(first["X-Agent-Task-Id"], "req-a")
        self.assertEqual(first["X-Interaction-Id"], interaction_headers("session-1", 1, "req-b")["X-Interaction-Id"])
        self.assertNotEqual(first["X-Interaction-Id"], interaction_headers("session-1", 2)["X-Interaction-Id"])
        self.assertNotEqual(first["X-Interaction-Id"], interaction_headers("session-2", 1)["X-Interaction-Id"])
        self.assertNotIn("X-Interaction-Id", interaction_headers(None, 1))

    def test_mixed_tool_results_and_user_text_start_a_new_turn(self):
        prompt = {"role": "user", "content": "first"}
        result = {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}
        payload = {"messages": [prompt, {"role": "user", "content": [result]}]}
        self.assertEqual(messages_via_chat_module._count_user_turns(payload), 1)
        payload["messages"][-1]["content"].append({"type": "text", "text": "next"})
        self.assertEqual(messages_via_chat_module._count_user_turns(payload), 2)


class ReasoningCarrierTest(unittest.TestCase):
    def test_carrier_is_bound_to_model_and_chat_profile(self):
        signature = build_chat_reasoning_signature(MODEL, "sig-123")
        self.assertTrue(is_chat_reasoning_for(signature, MODEL))
        self.assertEqual(chat_reasoning_opaque(signature, MODEL), "sig-123")
        self.assertFalse(is_chat_reasoning_for(signature, "gemini-4-carbon"))
        responses_carrier = build_reasoning_carrier(model=MODEL, wire_profile="copilot_public_responses", encrypted_content="enc")
        self.assertFalse(is_chat_reasoning_for(responses_carrier, MODEL))
        self.assertFalse(is_chat_reasoning_for("native-anthropic-signature", MODEL))
        self.assertIsNone(chat_reasoning_opaque(build_chat_reasoning_signature(MODEL, None), MODEL))

    def test_text_only_reasoning_is_not_replayed_in_either_translator(self):
        # The official client sends reasoning_text only together with reasoning_opaque.
        response = translate_openai_to_anthropic({
            "choices": [{"message": {"content": "answer", "reasoning_text": "Plan"}, "finish_reason": "stop"}],
        }, MODEL)
        self.assertEqual([b["type"] for b in response["content"]], ["thinking", "text"])
        sent = translate_anthropic_to_openai({"model": MODEL, "messages": [
            {"role": "assistant", "content": response["content"]},
        ]})["messages"][0]
        self.assertEqual(sent, {"role": "assistant", "content": "answer"})

        sent = responses_to_chat_payload({"model": MODEL, "input": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan"}],
             "encrypted_content": build_chat_reasoning_signature(MODEL, None)},
            {"type": "message", "role": "assistant", "content": "answer"},
        ]})["messages"][0]
        self.assertEqual(sent, {"role": "assistant", "content": "answer"})

    def test_strip_keeps_only_selected_carriers(self):
        own = build_chat_reasoning_signature(MODEL, "sig")
        other = build_chat_reasoning_signature("gemini-4-carbon", "sig")
        payload = {"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "", "signature": own},
            {"type": "thinking", "thinking": "", "signature": other},
            {"type": "text", "text": "hi"},
        ]}]}
        kept, removed = strip_reasoning_carriers_from_messages_payload(payload, keep=lambda s: is_chat_reasoning_for(s, MODEL))
        self.assertEqual(removed, 1)
        self.assertEqual([b.get("signature") for b in kept["messages"][0]["content"]], [own, None])
        stripped, removed = strip_reasoning_carriers_from_messages_payload(payload)
        self.assertEqual(removed, 2)


def _stream(chunks, model=MODEL):
    state_ = AnthropicStreamState(model)
    events = []
    for chunk in chunks:
        events.extend(translate_chunk_to_anthropic_events(chunk, state_))
    return events


def _content_from_events(events):
    """Accumulate Anthropic stream events into message content, like the Anthropic SDK."""
    blocks = {}
    for event in events:
        if event["type"] == "content_block_start":
            blocks[event["index"]] = copy.deepcopy(event["content_block"])
        elif event["type"] == "content_block_delta":
            block, delta = blocks[event["index"]], event["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] += delta["thinking"]
            elif delta["type"] == "signature_delta":
                block["signature"] = delta["signature"]
            elif delta["type"] == "input_json_delta":
                block["_json"] = block.get("_json", "") + delta["partial_json"]
    content = []
    for index in sorted(blocks):
        block = blocks[index]
        if "_json" in block:
            block["input"] = json.loads(block.pop("_json"))
        content.append(block)
    return content


class AnthropicTranslationTest(unittest.TestCase):
    def test_opaque_with_first_tool_call_yields_thinking_before_tool_use(self):
        # Live Neon shape: the opaque value rides in the chunk of the first tool call.
        events = _stream([
            {"id": "c1", "choices": [{"delta": {"role": "assistant", "content": None, "reasoning_opaque": "SIG", "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "record", "arguments": '{"n":391}'}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        ])
        content = _content_from_events(events)
        self.assertEqual([b["type"] for b in content], ["thinking", "tool_use"])
        self.assertEqual(chat_reasoning_opaque(content[0]["signature"], MODEL), "SIG")
        self.assertEqual(content[1]["input"], {"n": 391})
        indexes = [e["index"] for e in events if e["type"] == "content_block_stop"]
        self.assertEqual(indexes, [0, 1])

    def test_reasoning_text_streams_as_thinking_and_late_opaque_is_omitted_on_text_stop(self):
        events = _stream([
            {"choices": [{"delta": {"role": "assistant", "reasoning_text": "**Plan**\n"}}]},
            {"choices": [{"delta": {"reasoning_text": "think"}}]},
            {"choices": [{"delta": {"content": "Answer"}}]},
            {"choices": [{"delta": {"reasoning_opaque": "LATE"}, "finish_reason": "stop"}]},
        ])
        content = _content_from_events(events)
        self.assertEqual([b["type"] for b in content], ["thinking", "text"])
        self.assertEqual(content[0]["thinking"], "**Plan**\nthink")
        self.assertIsNone(chat_reasoning_opaque(content[0]["signature"], MODEL))
        self.assertTrue(is_chat_reasoning_for(content[0]["signature"], MODEL))
        self.assertEqual(content[1]["text"], "Answer")

    def test_late_opaque_without_reasoning_text_is_omitted_on_text_stop(self):
        events = _stream([
            {"choices": [{"delta": {"role": "assistant", "content": "PONG"}}]},
            {"choices": [{"delta": {"reasoning_opaque": "LATE"}, "finish_reason": "stop"}]},
        ])
        content = _content_from_events(events)
        self.assertEqual([b["type"] for b in content], ["text"])
        self.assertEqual(content[0]["text"], "PONG")

    def test_late_opaque_gets_trailing_block_on_tool_calls(self):
        events = _stream([
            {"choices": [{"delta": {"role": "assistant", "content": "Checking"}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "record", "arguments": "{}"}},
            ]}}]},
            {"choices": [{"delta": {"reasoning_opaque": "LATE"}, "finish_reason": "tool_calls"}]},
        ])
        content = _content_from_events(events)
        self.assertEqual([b["type"] for b in content], ["text", "tool_use", "thinking"])
        self.assertEqual((content[2]["thinking"], chat_reasoning_opaque(content[2]["signature"], MODEL)), ("", "LATE"))

    def test_plain_stream_is_unchanged(self):
        events = _stream([
            {"choices": [{"delta": {"role": "assistant", "content": "Hi"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
        self.assertEqual([b["type"] for b in _content_from_events(events)], ["text"])

    def test_history_replays_own_reasoning_as_fields(self):
        streamed = _content_from_events(_stream([
            {"choices": [{"delta": {"role": "assistant", "reasoning_text": "why", "reasoning_opaque": "SIG", "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "record", "arguments": "{}"}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]))
        payload = {
            "model": MODEL, "max_tokens": 100, "output_config": {"effort": "high"},
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": streamed},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "foreign thought", "signature": "anthropic-sig"},
                    {"type": "text", "text": "done"},
                ]},
            ],
        }
        sent = translate_anthropic_to_openai(payload)
        assistant = sent["messages"][1]
        self.assertEqual(assistant["reasoning_opaque"], "SIG")
        self.assertEqual(assistant["reasoning_text"], "why")
        self.assertIsNone(assistant["content"])
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        # Reasoning from elsewhere keeps the previous behaviour (visible text, no fields).
        self.assertEqual(sent["messages"][3], {"role": "assistant", "content": "foreign thought\n\ndone"})
        self.assertEqual(sent["reasoning_effort"], "high")
        # Same history, same body: the prompt prefix is stable across requests.
        self.assertEqual(translate_anthropic_to_openai(payload), sent)

    def test_nonstreaming_response_carries_reasoning(self):
        result = translate_openai_to_anthropic({
            "choices": [{"message": {"content": "A", "reasoning_text": "t", "reasoning_opaque": "SIG"}, "finish_reason": "stop"}],
        }, MODEL)
        self.assertEqual([b["type"] for b in result["content"]], ["thinking", "text"])
        self.assertEqual(chat_reasoning_opaque(result["content"][0]["signature"], MODEL), "SIG")


class _Upstream:
    def __init__(self, chunks=None, body=None):
        self.chunks, self.body = chunks, body
        self.status_code, self.ok, self.text = 200, True, ""

    def json(self):
        return self.body

    def iter_lines(self, *args, **kwargs):
        for chunk in self.chunks:
            yield ("data: " + json.dumps(chunk)).encode()
            yield b""
        yield b"data: [DONE]"

    def iter_content(self, *args, **kwargs):
        for line in self.iter_lines():
            yield line + b"\n"

    def close(self):
        pass


class RouteTest(unittest.TestCase):
    """End to end through /v1/messages (translated path) and /v1/responses (Gemini bridge)."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for field, value in {
            "models": MODELS, "enable_auth": False, "sse_keepalive_interval": 0, "max_connection_retries": 0,
            "enable_responses_early_failure_retry": False, "auto_remove_encrypted_content_on_parse_error": False,
            "responses_pre_header_grace": 0, "enable_tool_call_recovery": False,
        }.items():
            self.stack.enter_context(mock.patch.object(state, field, value, create=True))
        cache = RequestCache()
        self.stack.enter_context(isolated_request_cache(cache))
        self.stack.enter_context(mock.patch.object(upstream_lib, "ensure_copilot_token"))
        self.stack.enter_context(mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://copilot.invalid"))
        self.stack.enter_context(mock.patch.object(upstream_lib, "get_copilot_headers", side_effect=lambda *a, **k: {"X-Request-Id": "req-1"}))
        self.post = mock.Mock()
        self.stack.enter_context(mock.patch.object(upstream_lib, "post", self.post))
        self.client = create_app().test_client()

    def test_claude_code_history_round_trips_neon_reasoning(self):
        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "reasoning_opaque": "SIG-1", "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "Read", "arguments": '{"p":"a"}'}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
        ])
        headers = {"X-Claude-Code-Session-Id": "sess-1"}
        request = {
            "model": MODEL, "max_tokens": 1000, "stream": True, "output_config": {"effort": "max"},
            "system": [{"type": "text", "text": "You are Claude Code."}],
            "tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"p": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "read a"}],
        }
        response = self.client.post("/v1/messages", json=request, headers=headers)
        events = [json.loads(line[6:]) for line in response.get_data(as_text=True).splitlines() if line.startswith("data: ")]
        content = _content_from_events(events)
        self.assertEqual([b["type"] for b in content], ["thinking", "tool_use"])
        first_sent = json.loads(self.post.call_args.kwargs["data"])
        first_headers = self.post.call_args.kwargs["headers"]
        # "max" is not a level Neon declares: dropped, as the official client does.
        self.assertNotIn("reasoning_effort", first_sent)
        self.assertEqual(_marked(first_sent["messages"]), [0, 1])
        self.assertEqual(first_headers["X-Initiator"], "user")
        self.assertEqual(first_headers["X-Interaction-Type"], "conversation-agent")
        self.assertEqual(first_headers["X-Agent-Task-Id"], "req-1")

        # Claude Code sends the history back with the next tool round.
        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]},
        ])
        request["output_config"] = {"effort": "high"}
        request["messages"] += [
            {"role": "assistant", "content": content},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "file a"}]},
        ]
        self.client.post("/v1/messages", json=request, headers=headers).get_data()
        sent = json.loads(self.post.call_args.kwargs["data"])
        second_headers = self.post.call_args.kwargs["headers"]
        self.assertEqual(sent["messages"][2]["reasoning_opaque"], "SIG-1")
        self.assertIsNone(sent["messages"][2]["content"])
        self.assertEqual(sent["reasoning_effort"], "high")
        self.assertEqual(sent["messages"][3]["role"], "tool")
        self.assertIn("copilot_cache_control", sent["messages"][3])
        self.assertEqual(second_headers["X-Initiator"], "agent")
        # Same user request, same interaction.
        self.assertEqual(second_headers["X-Interaction-Id"], first_headers["X-Interaction-Id"])

    def test_codex_bridge_round_trips_neon_reasoning(self):
        self.stack.enter_context(mock.patch.object(upstream_lib, "post", self.post))
        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "reasoning_text": "plan"}}]},
            {"choices": [{"delta": {"reasoning_opaque": "SIG-2", "tool_calls": [
                {"index": 0, "id": "call_9", "type": "function", "function": {"name": "shell", "arguments": "{}"}},
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
        ])
        request = {
            "model": MODEL, "stream": True, "prompt_cache_key": "conv-1", "instructions": "be brief",
            "include": ["reasoning.encrypted_content"],
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]}],
        }
        response = self.client.post("/v1/responses", json=request)
        events = [json.loads(line[6:]) for line in response.get_data(as_text=True).splitlines() if line.startswith("data: ")]
        types = [e["type"] for e in events]
        self.assertIn("response.reasoning_summary_text.delta", types)
        done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual([item["type"] for item in done], ["reasoning", "function_call"])
        self.assertEqual(done[0]["summary"], [{"type": "summary_text", "text": "plan"}])
        self.assertEqual(chat_reasoning_opaque(done[0]["encrypted_content"], MODEL), "SIG-2")
        self.assertIn("X-Interaction-Id", self.post.call_args.kwargs["headers"])

        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        ])
        request["input"] += [done[0], done[1], {"type": "function_call_output", "call_id": "call_9", "output": "a.txt"}]
        self.client.post("/v1/responses", json=request).get_data()
        sent = self.post.call_args.kwargs["json"]
        assistant = sent["messages"][2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_9")
        self.assertEqual((assistant["reasoning_opaque"], assistant["reasoning_text"]), ("SIG-2", "plan"))
        self.assertIn("copilot_cache_control", sent["messages"][3])

    def test_bridge_string_and_normalized_history_share_interaction_id(self):
        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        ])
        request = {"model": MODEL, "stream": True, "prompt_cache_key": "conv-1", "input": "Hi"}
        self.client.post("/v1/responses", json=request).get_data()
        first_id = self.post.call_args.kwargs["headers"]["X-Interaction-Id"]
        request["input"] = [
            {"type": "message", "content": "Hi"},
            {"type": "message", "role": "assistant", "content": "ok"},
        ]
        self.client.post("/v1/responses", json=request).get_data()
        self.assertEqual(first_id, self.post.call_args.kwargs["headers"]["X-Interaction-Id"])
        request["input"].append({"type": "message", "role": "user", "content": "next"})
        self.client.post("/v1/responses", json=request).get_data()
        self.assertNotEqual(first_id, self.post.call_args.kwargs["headers"]["X-Interaction-Id"])

    def test_bridge_attaches_trailing_reasoning_item_to_preceding_message(self):
        self.stack.enter_context(mock.patch.object(upstream_lib, "post", self.post))
        self.post.return_value = _Upstream(chunks=[
            {"choices": [{"delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        ])
        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": build_chat_reasoning_signature(MODEL, "LATE")}
        self.client.post("/v1/responses", json={"model": MODEL, "input": [
            {"type": "message", "role": "user", "content": "q"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]},
            reasoning,
            {"type": "message", "role": "user", "content": "q2"},
        ]}).get_data()
        sent = self.post.call_args.kwargs["json"]
        self.assertEqual(sent["messages"][1]["reasoning_opaque"], "LATE")
        self.assertNotIn("reasoning_opaque", sent["messages"][2])


if __name__ == "__main__":
    unittest.main()
