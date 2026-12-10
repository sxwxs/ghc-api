import inspect
import json
from unittest import mock

import pytest
from flask import Flask, Response

from ghc_api.copilot import upstream as upstream_lib
from ghc_api.llm.paths.chat_direct import handler as chat_direct
from ghc_api.llm.paths.chat_via_responses import handler as chat_via_responses
from ghc_api.llm.paths.responses_direct import handler as responses_direct
from ghc_api.llm.routes import chat as chat_route
from ghc_api.llm.routes import responses as responses_route
from ghc_api.state import state
from ghc_api.storage.cache import cache as request_cache


@pytest.fixture
def client(monkeypatch):
    app = Flask(__name__)
    app.register_blueprint(chat_route.chat_bp)
    app.register_blueprint(responses_route.responses_bp)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", mock.Mock())
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", mock.Mock(return_value={}))
    monkeypatch.setattr(
        upstream_lib, "get_copilot_base_url", lambda: "https://upstream.test"
    )
    monkeypatch.setattr(responses_route, "supports_responses_api", lambda model: True)
    for route in (chat_route, responses_route):
        monkeypatch.setattr(route, "translate_model_name", lambda model: model)
    monkeypatch.setattr(
        chat_route, "_should_route_chat_completions_via_responses", lambda model: False
    )
    monkeypatch.setattr(state, "max_connection_retries", 0)
    monkeypatch.setattr(state, "sse_keepalive_interval", 0)
    monkeypatch.setattr(request_cache, "add_request", mock.Mock())
    upstream = mock.Mock(
        status_code=200, ok=True, text='{"id":"test","usage":{}}'
    )
    upstream.json.return_value = {"id": "test", "usage": {}}
    monkeypatch.setattr(upstream_lib, "post", mock.Mock(return_value=upstream))
    return app.test_client()


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
def test_nonstream_omits_service_tier_and_preserves_original(client, path):
    payload = {"model": "test-model", "stream": False, "temperature": 0.5, "service_tier": "priority"}
    if "responses" in path:
        payload["input"] = "hello"
    else:
        payload["messages"] = [{"role": "user", "content": "hello"}]

    response = client.post(path, json=payload)

    assert response.status_code == 200, response.data
    expected = {key: value for key, value in payload.items() if key != "service_tier"}
    sent_kwargs = upstream_lib.post.call_args.kwargs
    forwarded = sent_kwargs["json"] if "json" in sent_kwargs else json.loads(sent_kwargs["data"].decode("utf-8"))
    assert forwarded == expected
    cached = request_cache.add_request.call_args.args[1]
    assert cached["original_request_body"] == payload
    assert cached["request_body"] == expected
    assert response.json == {"id": "test", "usage": {}}


@pytest.mark.parametrize("keepalive", [0, 15])
def test_streaming_responses_omits_service_tier_before_post(client, monkeypatch, keepalive):
    monkeypatch.setattr(state, "sse_keepalive_interval", keepalive)
    monkeypatch.setattr(state, "responses_pre_header_grace", 1)
    handler = mock.Mock()
    handler.stream.return_value = Response(
        "data: test\n\n", mimetype="text/event-stream"
    )
    factory = mock.Mock(return_value=handler)
    factory_signature = inspect.signature(responses_direct._build_responses_stream_handler)
    monkeypatch.setattr(responses_direct, "_build_responses_stream_handler", factory)
    payload = {
        "model": "test-model",
        "input": "hello",
        "stream": True,
        "service_tier": "priority",
    }

    response = client.post("/v1/responses", json=payload)

    assert response.status_code == 200, response.data
    assert response.data == b"data: test\n\n"
    expected = {key: value for key, value in payload.items() if key != "service_tier"}
    assert upstream_lib.post.call_args.kwargs["json"] == expected
    assert upstream_lib.post.call_args.kwargs["stream"] is True
    factory_args = factory_signature.bind(*factory.call_args.args, **factory.call_args.kwargs).arguments
    assert factory_args["original_request_body"] == payload


@pytest.mark.parametrize(
    "via_responses,stream",
    [(False, True), (True, False), (True, True)],
)
def test_chat_omits_service_tier_before_delegation(
    client, monkeypatch, via_responses, stream
):
    monkeypatch.setattr(
        chat_route, "_should_route_chat_completions_via_responses",
        lambda model: via_responses,
    )
    forward = mock.Mock(return_value=Response("test"))
    path = chat_via_responses if via_responses else chat_direct
    monkeypatch.setattr(path.handler, "handle", forward)
    payload = {
        "model": "test-model",
        "messages": [],
        "stream": stream,
        "service_tier": "priority",
    }

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200, response.data
    expected = {key: value for key, value in payload.items() if key != "service_tier"}
    ctx = forward.call_args.args[0]
    assert ctx.payload == expected
    assert ctx.original_request_body == payload
