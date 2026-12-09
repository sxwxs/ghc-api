"""/v1/messages/count_tokens is answered by Copilot's own count_tokens endpoint."""

from unittest import mock

import pytest
import requests

from ghc_api.app import create_app
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.llm.routes import messages as messages_routes
from ghc_api.state import state


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(state, "enable_auth", False)
    monkeypatch.setattr(state, "copilot_token", "copilot-token")
    with mock.patch.object(upstream_lib, "ensure_copilot_token"):
        yield create_app().test_client()


def _response(status, text):
    return mock.Mock(status_code=status, text=text)


def test_copilot_answer_is_returned_and_request_matches_the_messages_path(client):
    payload = {
        "model": "claude-sonnet-4.6",
        "system": [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral", "scope": "x"}}],
        "messages": [{"role": "user", "content": "hi"}],
        "context_management": {"edits": []},
    }
    with mock.patch.object(upstream_lib, "post", return_value=_response(200, '{"input_tokens": 42}')) as post:
        response = client.post("/v1/messages/count_tokens", json=payload)

    assert response.status_code == 200
    assert response.get_json() == {"input_tokens": 42}
    (url,), kwargs = post.call_args
    assert url == f"{upstream_lib.get_copilot_base_url()}/v1/messages/count_tokens"
    assert kwargs["timeout"] == messages_routes.COUNT_TOKENS_UPSTREAM_TIMEOUT
    # Same field filter as native /v1/messages: unknown fields and cache_control.scope are dropped.
    assert "context_management" not in kwargs["json"]
    assert kwargs["json"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["headers"]["X-Initiator"] == "agent"
    assert kwargs["headers"]["anthropic-version"] == "2023-06-01"
    assert "Copilot-Vision-Request" not in kwargs["headers"]


def test_translated_model_name_and_vision_header_are_sent(client, monkeypatch):
    monkeypatch.setattr(messages_routes, "translate_model_name", lambda name: "gpt-5.6-sol")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    with mock.patch.object(upstream_lib, "post", return_value=_response(200, '{"input_tokens": 86}')) as post:
        response = client.post("/v1/messages/count_tokens", json={
            "model": "some-alias", "messages": [{"role": "user", "content": [image]}],
        })

    assert response.get_json() == {"input_tokens": 86}
    assert post.call_args.kwargs["json"]["model"] == "gpt-5.6-sol"
    assert post.call_args.kwargs["headers"]["Copilot-Vision-Request"] == "true"


def test_copilot_error_is_passed_through_unchanged(client):
    body = '{"error":{"message":"The requested model is not supported.","code":"model_not_supported"}}'
    with mock.patch.object(upstream_lib, "post", return_value=_response(400, body)):
        response = client.post("/v1/messages/count_tokens", json={
            "model": "no-such-model", "messages": [{"role": "user", "content": "hi"}],
        })

    assert response.status_code == 400
    assert response.get_data(as_text=True) == body
    assert response.mimetype == "application/json"


@pytest.mark.parametrize("target, failure", [
    ("post", requests.ConnectionError("connection reset")),
    ("ensure_copilot_token", RuntimeError("Failed to get Copilot token: HTTP 401.")),
], ids=["transport", "token-refresh"])
def test_unreachable_copilot_is_an_anthropic_502(client, target, failure):
    with mock.patch.object(upstream_lib, target, side_effect=failure):
        response = client.post("/v1/messages/count_tokens", json={
            "model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "hi"}],
        })

    assert response.status_code == 502
    error = response.get_json()
    assert error["type"] == "error"
    assert error["error"]["type"] == "api_error"
    assert str(failure) in error["error"]["message"]
    assert "input_tokens" not in error


@pytest.mark.parametrize("data", ["not json", "[]"])
def test_body_that_is_not_a_json_object_is_rejected_without_calling_copilot(client, data):
    with mock.patch.object(upstream_lib, "post") as post:
        response = client.post("/v1/messages/count_tokens", data=data, content_type="application/json")

    assert response.status_code == 400
    assert response.get_json()["type"] == "error"
    post.assert_not_called()
