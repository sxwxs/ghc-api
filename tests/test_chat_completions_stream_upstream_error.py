import json
from unittest import mock

import pytest
import requests

from ghc_api.app import create_app
from ghc_api.cache import RequestCache
from ghc_api.routes import openai
from ghc_api.state import state


class _FakeUpstreamResponse:
    def __init__(self, status_code, body="", headers=None, chunks=None):
        self.status_code = status_code
        self.text = body
        self.headers = headers or {}
        self._chunks = chunks or []
        self.closed = False

    def iter_lines(self):
        for item in self._chunks:
            yield ("data: " + json.dumps(item)).encode("utf-8")
            yield b""
        if self._chunks:
            yield b"data: [DONE]"

    def close(self):
        self.closed = True


@pytest.fixture
def chat_client(monkeypatch):
    cache = RequestCache()
    monkeypatch.setattr(openai, "cache", cache)
    monkeypatch.setattr(openai, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(openai, "get_copilot_headers", lambda enable_vision=False: {"Authorization": "Bearer test"})
    monkeypatch.setattr(openai, "get_copilot_base_url", lambda: "https://copilot.invalid")
    monkeypatch.setattr(openai, "log_error_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(state, "sse_keepalive_interval", 0)
    monkeypatch.setattr(state, "max_connection_retries", 3)
    app = create_app()
    return app.test_client(), cache


def _only_record(cache: RequestCache):
    request_id = next(iter(cache.cache.keys()))
    return cache.get_record(request_id)


def test_streaming_chat_completions_preserves_413_json_error(chat_client):
    client, cache = chat_client
    error_body = json.dumps({"error": {"message": "Request body too large", "code": "request_too_large"}})
    upstream = _FakeUpstreamResponse(413, body=error_body, headers={"Content-Type": "application/json"})

    with mock.patch.object(openai.requests, "post", return_value=upstream) as post:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert post.call_count == 1
    assert response.status_code == 413
    assert response.content_type.startswith("application/json")
    assert response.get_json() == {"error": {"message": "Request body too large", "code": "request_too_large"}}
    assert upstream.closed

    record = _only_record(cache)
    assert record["status_code"] == 413
    assert record["state"] == "error"
    assert record["response_size"] == len(error_body)
    assert record["response_body"] == {"error": {"message": "Request body too large", "code": "request_too_large"}}


def test_streaming_chat_completions_preserves_413_plain_text_error(chat_client):
    client, cache = chat_client
    upstream = _FakeUpstreamResponse(
        413,
        body="413 Request Entity Too Large",
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )

    with mock.patch.object(openai.requests, "post", return_value=upstream):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert response.status_code == 413
    assert response.content_type.startswith("text/plain")
    assert response.get_data(as_text=True) == "413 Request Entity Too Large"
    assert upstream.closed

    record = _only_record(cache)
    assert record["status_code"] == 413
    assert record["response_body"] == "413 Request Entity Too Large"
    assert record["response_size"] == len("413 Request Entity Too Large")


def test_streaming_chat_completions_preserves_400_and_429_errors(chat_client):
    client, cache = chat_client
    for status_code, message in [(400, "Invalid request"), (429, "Rate limit exceeded")]:
        error_body = json.dumps({"error": {"message": message}})
        upstream = _FakeUpstreamResponse(status_code, body=error_body, headers={"Content-Type": "application/json"})

        with mock.patch.object(openai.requests, "post", return_value=upstream):
            response = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4.1", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
            )

        assert response.status_code == status_code
        assert response.get_json() == {"error": {"message": message}}
        assert upstream.closed


def test_streaming_chat_completions_initial_connection_error_returns_504(chat_client):
    client, cache = chat_client
    with mock.patch.object(openai.requests, "post", side_effect=requests.exceptions.ReadTimeout("timed out")):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert response.status_code == 504
    assert response.get_json() == {"error": "Upstream connection error: ReadTimeout"}

    record = _only_record(cache)
    assert record["status_code"] == 504
    assert record["state"] == "error"


def test_streaming_chat_completions_gemini_retry_upstream_http_error_emits_sse_error(chat_client):
    client, cache = chat_client
    empty_chunk = {
        "id": "empty",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"content": None, "role": "assistant"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 80}},
    }
    first = _FakeUpstreamResponse(200, chunks=[empty_chunk])
    second = _FakeUpstreamResponse(
        429,
        body=json.dumps({"error": {"message": "Too many requests", "code": "rate_limit"}}),
        headers={"Content-Type": "application/json"},
    )

    with mock.patch.object(openai.requests, "post", side_effect=[first, second]) as post:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert post.call_count == 2
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    events = [
        json.loads(line[6:])
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert events == [{"error": {"message": "Too many requests", "code": "rate_limit"}}]
    assert "[DONE]" not in body
    assert first.closed and second.closed

    record = _only_record(cache)
    assert record["status_code"] == 429
    assert record["response_body"] == {"error": {"message": "Too many requests", "code": "rate_limit"}}
    assert (record["input_tokens"], record["cache_read_input_tokens"], record["output_tokens"]) == (20, 80, 20)


def test_chat_completions_posts_compact_utf8_json_without_ascii_escaping(chat_client):
    client, cache = chat_client
    cjk_text = "你好世界，这是一段中文测试文本。" * 20
    payload = {
        "model": "gemini-4-neon",
        "messages": [{"role": "user", "content": cjk_text}],
        "stream": True,
    }
    ok_chunk = {
        "id": "chatcmpl-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
    upstream = _FakeUpstreamResponse(200, chunks=[ok_chunk])

    with mock.patch.object(openai.requests, "post", return_value=upstream) as post:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert post.call_count == 1
    sent_kwargs = post.call_args.kwargs
    assert "json" not in sent_kwargs
    raw_body = sent_kwargs["data"]
    assert isinstance(raw_body, bytes)
    assert sent_kwargs["headers"]["Content-Type"] == "application/json"
    # UTF-8 compact JSON must not \uXXXX-escape CJK characters and must be smaller than default json.dumps
    assert b"\\u4f60" not in raw_body
    assert "你好世界".encode("utf-8") in raw_body
    assert len(raw_body) < len(json.dumps(payload).encode("utf-8"))
    assert json.loads(raw_body.decode("utf-8")) == payload

    record = _only_record(cache)
    assert record["request_size"] == len(raw_body)


def test_non_streaming_chat_completions_preserves_413_plain_text_content_type(chat_client):
    client, _ = chat_client
    upstream = _FakeUpstreamResponse(
        413,
        body="Request Entity Too Large\n",
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )
    upstream.ok = False

    with mock.patch.object(openai.requests, "post", return_value=upstream):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
        )

    assert response.status_code == 413
    assert response.content_type.startswith("text/plain")
    assert response.get_data(as_text=True) == "Request Entity Too Large\n"


@pytest.mark.parametrize("stream", [False, True])
def test_configured_body_limit_returns_413_before_contacting_upstream(chat_client, monkeypatch, stream):
    client, cache = chat_client
    payload = {
        "model": "gemini-4-neon", "stream": stream,
        "messages": [{"role": "user", "content": "你好" * 50}],
    }
    wire_size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    monkeypatch.setattr(state, "chat_completions_max_body_bytes", wire_size - 1)

    with mock.patch.object(openai.requests, "post") as post, \
            mock.patch.object(openai, "ensure_copilot_token", side_effect=RuntimeError("refresh failed")) as refresh, \
            mock.patch.object(openai, "get_copilot_headers") as headers:
        response = client.post("/v1/chat/completions", json=payload)

    post.assert_not_called()
    refresh.assert_not_called()
    headers.assert_not_called()
    assert response.status_code == 413
    error = response.get_json()["error"]
    assert error["code"] == "request_too_large"
    assert str(wire_size) in error["message"]
    record = _only_record(cache)
    assert record["status_code"] == 413
    assert record["state"] == "error"
    assert record["request_size"] == wire_size
    assert record["response_size"] == len(response.data)
    assert record["response_body"] == response.get_json()
    assert record["upstream_request_sent"] is False
    assert cache.request_count == 1
    assert cache.bytes_sent == cache.bytes_received == 0
    assert cache.model_stats["gemini-4-neon"]["bytes_sent"] == 0
    assert cache.endpoint_stats["/v1/chat/completions"]["bytes_received"] == 0
    assert cache.get_user_provider_model_token_snapshot() == {}


@pytest.mark.parametrize("limit_enabled", [False, True])
def test_body_limit_uses_compact_utf8_size_and_allows_exact_boundary(chat_client, monkeypatch, limit_enabled):
    client, cache = chat_client
    payload = {
        "model": "gemini-4-neon", "stream": True,
        "messages": [{"role": "user", "content": "你好" * 50}],
    }
    wire = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    monkeypatch.setattr(state, "chat_completions_max_body_bytes", len(wire) if limit_enabled else 0)
    chunk = {"id": "1", "model": "gemini-4-neon", "choices": [
        {"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"},
    ]}
    with mock.patch.object(openai.requests, "post", return_value=_FakeUpstreamResponse(200, chunks=[chunk])) as post:
        response = client.post("/v1/chat/completions", json=payload)
        assert b"[DONE]" in response.data
    assert response.status_code == 200
    actual_wire = post.call_args.kwargs["data"]
    assert json.loads(actual_wire) == payload
    assert len(actual_wire) == len(wire)
    assert _only_record(cache)["request_size"] == len(actual_wire)


def test_body_limit_does_not_apply_to_chat_routed_via_responses(chat_client, monkeypatch):
    client, _ = chat_client
    monkeypatch.setattr(state, "chat_completions_max_body_bytes", 1)
    monkeypatch.setattr(openai, "_should_route_chat_completions_via_responses", lambda model: True)
    with mock.patch.object(openai, "chat_completions_via_responses", return_value=("routed", 200)) as route:
        response = client.post("/v1/chat/completions", json={"model": "test", "messages": [], "stream": True})
    assert response.status_code == 200
    route.assert_called_once()


def test_runtime_body_limit_can_be_updated_and_validated(chat_client, monkeypatch):
    client, _ = chat_client
    monkeypatch.setattr(state, "chat_completions_max_body_bytes", 0)
    assert client.get("/api/runtime-config").get_json()["chat_completions_max_body_bytes"] == 0
    assert client.post("/api/runtime-config", json={"chat_completions_max_body_bytes": 4194304}).status_code == 200
    for invalid in (-1, True, 1.5, "100", None):
        response = client.post("/api/runtime-config", json={"chat_completions_max_body_bytes": invalid})
        assert response.status_code == 400
        assert state.chat_completions_max_body_bytes == 4194304
    response = client.post("/api/runtime-config", json={
        "chat_completions_max_body_bytes": 0, "sse_keepalive_interval": -1,
    })
    assert response.status_code == 400
    assert state.chat_completions_max_body_bytes == 4194304
    assert client.post("/api/runtime-config", json={"chat_completions_max_body_bytes": 0}).status_code == 200
