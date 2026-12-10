"""``system_prompt_remove``, ``system_prompt_add`` and ``tool_result_suffix_remove`` on ``/v1/messages``."""

from unittest import mock

import pytest
from flask import Response

from ghc_api.app import create_app
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.llm.paths.messages_direct import handler as messages_direct
from ghc_api.llm.paths.messages_via_chat import handler as messages_via_chat
from ghc_api.llm.paths.messages_via_chat.bridge import translate_anthropic_to_openai, translate_tool_result_content
from ghc_api.llm.paths.messages_via_responses import handler as messages_via_responses
from ghc_api.llm.routes import messages as messages_route
from ghc_api.state import state

PATH_HANDLERS = {
    "direct": messages_direct,
    "responses": messages_via_responses,
    "chat": messages_via_chat,
}


@pytest.fixture
def filters(monkeypatch):
    monkeypatch.setattr(state, "system_prompt_remove", ["REMOVE-ME"])
    monkeypatch.setattr(state, "system_prompt_add", [])
    monkeypatch.setattr(state, "tool_result_suffix_remove", ["<tail>"])
    return state


def tool_result(content):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": content}]}


def test_system_prompt_remove_and_add_on_string_system(filters, monkeypatch):
    monkeypatch.setattr(state, "system_prompt_add", ["ADDED"])
    out = messages_route.apply_system_prompt_filters_to_payload({"system": "keep REMOVE-ME text"})
    assert out["system"] == "keep  text\n\nADDED"


def test_system_prompt_remove_and_add_on_block_list(filters, monkeypatch):
    monkeypatch.setattr(state, "system_prompt_add", ["ADDED", "already here"])
    system = [
        {"type": "text", "text": "a REMOVE-ME b", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "already here"},
    ]
    out = messages_route.apply_system_prompt_filters_to_payload({"system": system})
    assert out["system"] == [
        {"type": "text", "text": "a  b", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "already here"},
        {"type": "text", "text": "ADDED"},
    ]
    assert system[0]["text"] == "a REMOVE-ME b"


def test_system_prompt_add_creates_a_system_prompt(filters, monkeypatch):
    monkeypatch.setattr(state, "system_prompt_add", ["ADDED"])
    out = messages_route.apply_system_prompt_filters_to_payload({"messages": []})
    assert out["system"] == [{"type": "text", "text": "ADDED"}]


def test_tool_result_suffix_removed_from_string_and_text_blocks(filters):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
    payload = {"messages": [
        tool_result("output<tail>"),
        tool_result([{"type": "text", "text": "first<tail>"}, image, {"type": "text", "text": "second"}]),
        {"role": "user", "content": "plain text<tail>"},
    ]}
    out = messages_route.apply_tool_result_suffix_filter_to_payload(payload)
    assert out["messages"][0]["content"][0]["content"] == "output"
    assert out["messages"][1]["content"][0]["content"] == [
        {"type": "text", "text": "first"}, image, {"type": "text", "text": "second"},
    ]
    assert out["messages"][2] is payload["messages"][2]
    assert payload["messages"][0]["content"][0]["content"] == "output<tail>"


def test_tool_result_suffix_removed_once(filters):
    out = messages_route.apply_tool_result_suffix_filter_to_payload({"messages": [tool_result("x<tail><tail>")]})
    assert out["messages"][0]["content"][0]["content"] == "x<tail>"


def test_empty_strings_in_filter_lists_are_ignored(monkeypatch):
    monkeypatch.setattr(state, "system_prompt_remove", [""])
    monkeypatch.setattr(state, "system_prompt_add", [])
    monkeypatch.setattr(state, "tool_result_suffix_remove", [""])
    payload = {"system": "system text", "messages": [tool_result("output")]}
    assert messages_route.apply_system_prompt_filters_to_payload(payload) is payload
    assert messages_route.apply_tool_result_suffix_filter_to_payload(payload) is payload


def test_chat_bridge_does_not_filter_again(filters):
    assert translate_tool_result_content("x<tail>") == "x<tail>"
    assert translate_tool_result_content([{"type": "text", "text": "x<tail>"}]) == "x<tail>"
    sent = translate_anthropic_to_openai({"model": "m", "system": "REMOVE-ME", "messages": []})
    assert sent["messages"][0] == {"role": "system", "content": "REMOVE-ME"}


@pytest.mark.parametrize("path", sorted(PATH_HANDLERS))
def test_route_filters_every_path_the_same_way(filters, monkeypatch, path):
    monkeypatch.setattr(state, "enable_auth", False)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(messages_route, "translate_model_name", lambda model: model)
    monkeypatch.setattr(messages_route, "is_non_chat_model", lambda model: False)
    monkeypatch.setattr(messages_route, "select_path", lambda model: path)
    handle = mock.Mock(return_value=Response("{}", mimetype="application/json"))
    monkeypatch.setattr(PATH_HANDLERS[path].handler, "handle", handle)
    payload = {
        "model": "test-model",
        "max_tokens": 16,
        "system": "keep REMOVE-ME",
        "messages": [tool_result([{"type": "text", "text": "out<tail>"}])],
    }

    response = create_app().test_client().post("/v1/messages", json=payload)

    assert response.status_code == 200
    ctx = handle.call_args.args[0]
    assert ctx.payload["system"] == "keep "
    assert ctx.payload["messages"][0]["content"][0]["content"] == [{"type": "text", "text": "out"}]
    assert ctx.original_request_body == payload
