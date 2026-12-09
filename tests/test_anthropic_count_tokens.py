"""/v1/messages/count_tokens: Copilot answers first, a local estimate covers its failures."""

from unittest import mock

import pytest
import requests

from ghc_api.analytics.counters import counters
from ghc_api.app import create_app
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.llm.routes import messages as messages_routes
from ghc_api.state import state

TOOL_PAYLOAD = {
    "model": "claude-sonnet-4.6",
    "messages": [
        {"role": "user", "content": "list files"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {"path": "."}},
        ]},
    ],
    "tools": [{"name": "ls", "description": "List files",
               "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(state, "enable_auth", False)
    monkeypatch.setattr(state, "copilot_token", "copilot-token")
    monkeypatch.setattr(state, "models", {"data": [
        {"id": "claude-sonnet-4.6", "vendor": "Anthropic", "supported_endpoints": ["/v1/messages"]},
        {"id": "gpt-5.6-sol", "vendor": "OpenAI", "supported_endpoints": ["/responses"]},
    ]})
    # tiktoken downloads its encoding on first use; a clean CI runner has no cache and
    # tests are offline. Stub with the same len // 4 estimate count_tokens falls back to.
    monkeypatch.setattr(messages_routes, "count_tokens", lambda text, model="gpt-4": len(text) // 4)
    counters.reset()
    with mock.patch.object(upstream_lib, "ensure_copilot_token"):
        yield create_app().test_client()
    counters.reset()


def _response(status, body=None, text=None):
    response = mock.Mock(status_code=status, text=text if text is not None else str(body))
    if body is None:
        response.json.side_effect = ValueError("not JSON")
    else:
        response.json.return_value = body
    return response


def test_copilot_count_is_returned_and_request_matches_the_messages_path(client):
    payload = {
        "model": "claude-sonnet-4.6",
        "system": [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral", "scope": "x"}}],
        "messages": [{"role": "user", "content": "hi"}],
        "context_management": {"edits": []},
    }
    with mock.patch.object(upstream_lib, "post", return_value=_response(200, {"input_tokens": 42})) as post:
        response = client.post("/v1/messages/count_tokens", json=payload)

    assert response.status_code == 200
    assert response.get_json() == {"input_tokens": 42}
    (url,), kwargs = post.call_args
    assert url.endswith("/v1/messages/count_tokens")
    assert kwargs["timeout"] == messages_routes.COUNT_TOKENS_UPSTREAM_TIMEOUT
    # Same field filter as native /v1/messages: unknown fields and cache_control.scope are dropped.
    assert "context_management" not in kwargs["json"]
    assert kwargs["json"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["headers"]["X-Initiator"] == "agent"
    assert kwargs["headers"]["anthropic-version"] == "2023-06-01"
    assert "Copilot-Vision-Request" not in kwargs["headers"]
    assert counters.snapshot()["count_tokens.upstream"] == 1
    assert "count_tokens.local_fallback" not in counters.snapshot()


def test_non_claude_models_and_translated_names_are_sent_to_copilot(client, monkeypatch):
    monkeypatch.setattr(messages_routes, "translate_model_name", lambda name: "gpt-5.6-sol")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    with mock.patch.object(upstream_lib, "post", return_value=_response(200, {"input_tokens": 86})) as post:
        response = client.post("/v1/messages/count_tokens", json={
            "model": "some-alias", "messages": [{"role": "user", "content": [image]}],
        })

    assert response.get_json() == {"input_tokens": 86}
    kwargs = post.call_args.kwargs
    assert kwargs["json"]["model"] == "gpt-5.6-sol"
    assert kwargs["headers"]["Copilot-Vision-Request"] == "true"


@pytest.mark.parametrize("upstream_result", [
    _response(400, {"error": {"message": "model not supported for vision"}}),
    _response(500, None, text="boom"),
    _response(200, None, text="<html>"),
    _response(200, {"input_tokens": "12"}),
    requests.ConnectionError("connection reset"),
], ids=["http-400", "http-500", "non-json", "bad-shape", "transport-error"])
def test_copilot_failure_falls_back_to_the_local_estimate(client, upstream_result):
    kwargs = {"side_effect": upstream_result} if isinstance(upstream_result, Exception) else {"return_value": upstream_result}
    with mock.patch.object(upstream_lib, "post", **kwargs):
        response = client.post("/v1/messages/count_tokens", json=TOOL_PAYLOAD)

    assert response.status_code == 200, response.get_data(as_text=True)
    # Regression (#112): the local estimate counts tool schemas and tool_use inputs. Claude adds a
    # fixed tool-use overhead of 346 tokens before counting the schemas.
    assert response.get_json()["input_tokens"] > 346
    assert counters.snapshot()["count_tokens.local_fallback"] == 1
    assert "count_tokens.upstream" not in counters.snapshot()


def test_unknown_model_is_not_sent_to_copilot(client):
    with mock.patch.object(upstream_lib, "post") as post:
        response = client.post("/v1/messages/count_tokens", json={
            "model": "no-such-model", "messages": [{"role": "user", "content": "hi"}],
        })

    assert response.get_json() == {"input_tokens": 1}
    post.assert_not_called()
