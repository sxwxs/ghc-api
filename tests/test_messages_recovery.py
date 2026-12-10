"""Recovery steps for rejected Anthropic Messages requests (``llm/common/messages_recovery.py``)."""

import json
from unittest import mock

import requests

from ghc_api.analytics.counters import counters
from ghc_api.llm.common import messages_recovery


def anthropic_orphan_error(tool_use_id):
    """Copilot's error body: the Anthropic error JSON is a string inside ``error.message``."""
    inner = {"type": "error", "error": {"type": "invalid_request_error", "message": (
        f"messages.2.content.0: unexpected `tool_use_id` found in `tool_result` blocks: {tool_use_id}. "
        "Each `tool_result` block must have a corresponding `tool_use` block in the previous message."
    )}}
    return json.dumps({"error": {"message": json.dumps(inner)}})


def test_orphaned_tool_use_id_is_extracted_whole():
    # Anthropic ids are base62; an "n" must not end the id.
    body = anthropic_orphan_error("toolu_01NnAbcn9xYz")
    assert messages_recovery.is_orphaned_tool_result_error(400, body)
    assert messages_recovery.extract_orphaned_tool_use_ids(body) == ["toolu_01NnAbcn9xYz"]


def test_orphaned_tool_use_ids_fall_back_to_every_toolu_id():
    body = "tool_result references toolu_one and toolu_two-2, then toolu_one again"
    assert messages_recovery.extract_orphaned_tool_use_ids(body) == ["toolu_one", "toolu_two-2"]


def test_only_a_400_about_tool_results_is_an_orphan_error():
    body = anthropic_orphan_error("toolu_1")
    assert not messages_recovery.is_orphaned_tool_result_error(500, body)
    assert not messages_recovery.is_orphaned_tool_result_error(400, '{"error": "bad"}')


def test_remove_orphaned_tool_results_strips_blocks_and_counts():
    before = counters.snapshot().get("mod.orphaned_tool_cleanup", 0)
    messages = [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "x"},
            {"type": "text", "text": "keep"},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "only"},
        ]},
    ]
    cleaned = messages_recovery.remove_orphaned_tool_results(messages, ["toolu_orphan"])
    assert cleaned == [{"role": "user", "content": [{"type": "text", "text": "keep"}]}]
    assert counters.snapshot().get("mod.orphaned_tool_cleanup", 0) == before + 1


def test_web_search_unsupported_error_detection():
    payload = {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}
    assert messages_recovery.has_web_search_tool(payload)
    assert not messages_recovery.has_web_search_tool({"tools": [{"type": "custom", "name": "f"}]})
    assert messages_recovery.is_web_search_unsupported_error(400, "Web search is not supported for this model")
    assert messages_recovery.is_web_search_unsupported_error(422, "web search unsupported")
    assert not messages_recovery.is_web_search_unsupported_error(500, "web search unsupported")
    assert not messages_recovery.is_web_search_unsupported_error(400, "some other error")


def test_web_search_fallback_injects_results_and_drops_the_tool():
    search = mock.Mock()
    search.return_value.json.return_value = {"results": [
        {"title": "Result", "link": "https://example.com/a", "description": "About it"},
    ]}
    payload = {
        "system": "base prompt",
        "messages": [
            {"role": "user", "content": "older question"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": [{"type": "text", "text": "latest news"}]},
        ],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}, {"name": "calc", "input_schema": {}}],
        "tool_choice": {"type": "tool", "name": "web_search"},
    }

    with mock.patch.object(messages_recovery.requests, "get", search):
        out = messages_recovery.apply_web_search_fallback(payload, "http://search.local/")

    search.assert_called_once_with(
        "http://search.local/search", params={"keyword": "latest news", "limit": 5}, timeout=30,
    )
    assert out["system"].startswith("base prompt\n\n[Web Search Results]")
    assert "1. Result\n   URL: https://example.com/a\n   About it" in out["system"]
    assert out["tools"] == [{"name": "calc", "input_schema": {}}]
    assert "tool_choice" not in out
    assert payload["system"] == "base prompt"


def test_web_search_fallback_without_results_still_removes_the_tool():
    payload = {
        "messages": [{"role": "user", "content": "question"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
    }
    failing = mock.Mock(side_effect=requests.exceptions.ConnectionError("down"))

    with mock.patch.object(messages_recovery.requests, "get", failing):
        out = messages_recovery.apply_web_search_fallback(payload, "http://search.local")

    assert out["system"] == [{"type": "text", "text": '[Web Search Results]\nNo results found for "question".'}]
    assert "tools" not in out
