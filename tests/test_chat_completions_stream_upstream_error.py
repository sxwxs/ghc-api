import json
from unittest import mock

import pytest
import requests

from support import request_cache_modules
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.app import create_app
from ghc_api.storage.cache import RequestCache
from ghc_api.llm.paths.chat_direct import handler as chat_direct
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
    for module in request_cache_modules():
        monkeypatch.setattr(module, "cache", cache)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda enable_vision=False: {"Authorization": "Bearer test"})
    monkeypatch.setattr(upstream_lib, "get_copilot_base_url", lambda: "https://copilot.invalid")
    monkeypatch.setattr(chat_direct, "log_error_request", lambda *args, **kwargs: None)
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

    with mock.patch.object(upstream_lib, "post", return_value=upstream) as post:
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

    with mock.patch.object(upstream_lib, "post", return_value=upstream):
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

        with mock.patch.object(upstream_lib, "post", return_value=upstream):
            response = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4.1", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
            )

        assert response.status_code == status_code
        assert response.get_json() == {"error": {"message": message}}
        assert upstream.closed


def test_streaming_chat_completions_initial_connection_error_returns_504(chat_client):
    client, cache = chat_client
    with mock.patch.object(upstream_lib, "post", side_effect=requests.exceptions.ReadTimeout("timed out")):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert response.status_code == 504
    assert response.get_json() == {"error": "Upstream connection error: ReadTimeout"}

    record = _only_record(cache)
    assert record["status_code"] == 504
    assert record["state"] == "error"


def test_streaming_chat_completions_error_body_read_failure_returns_504(chat_client):
    client, cache = chat_client

    class _BrokenErrorBody(_FakeUpstreamResponse):
        @property
        def text(self):
            raise requests.exceptions.ChunkedEncodingError("connection dropped mid-body")

        @text.setter
        def text(self, value):
            pass

    upstream = _BrokenErrorBody(413, headers={"Content-Type": "application/json"})

    with mock.patch.object(upstream_lib, "post", return_value=upstream):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert response.status_code == 504
    assert response.get_json() == {"error": "Upstream connection error: ChunkedEncodingError"}
    assert upstream.closed

    # The request must be finalized, not left in flight in the live view.
    record = _only_record(cache)
    assert record["status_code"] == 504
    assert record["state"] == "error"


def test_streaming_chat_completions_error_log_failure_still_returns_upstream_error(chat_client, monkeypatch):
    client, cache = chat_client
    error_body = json.dumps({"error": {"message": "Rate limited"}})
    upstream = _FakeUpstreamResponse(429, body=error_body, headers={"Content-Type": "application/json"})
    monkeypatch.setattr(chat_direct, "log_error_request", mock.Mock(side_effect=OSError("disk full")))

    with mock.patch.object(upstream_lib, "post", return_value=upstream):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )

    assert response.status_code == 429
    assert response.get_json() == {"error": {"message": "Rate limited"}}
    assert upstream.closed

    record = _only_record(cache)
    assert record["status_code"] == 429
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

    with mock.patch.object(upstream_lib, "post", side_effect=[first, second]) as post:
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

    with mock.patch.object(upstream_lib, "post", return_value=upstream) as post:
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


def test_chat_completions_forwards_and_logs_lone_surrogate_as_json_escape(chat_client):
    client, cache = chat_client
    # A client that truncated an emoji mid-pair sends an unpaired high surrogate.
    raw_request = (
        b'{"model":"gemini-4-neon","stream":true,'
        b'"messages":[{"role":"user","content":"'
        + "中文 cut ".encode("utf-8")
        + b'\\ud83d"}]}'
    )
    ok_chunk = {
        "id": "chatcmpl-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
    upstream = _FakeUpstreamResponse(200, chunks=[ok_chunk])

    with mock.patch.object(upstream_lib, "post", return_value=upstream) as post:
        response = client.post("/v1/chat/completions", data=raw_request, content_type="application/json")
        response.get_data()  # finish the stream so the request is logged

    assert response.status_code == 200
    # Forwarded escaped for the lone surrogate while keeping CJK compact UTF-8.
    raw_body = post.call_args.kwargs["data"]
    assert "中文 cut ".encode("utf-8") + b'\\ud83d"' in raw_body
    assert json.loads(raw_body)["messages"][0]["content"] == "中文 cut \ud83d"

    # Read back from the request log, not from memory: the write must not fail.
    record = _only_record(cache)
    assert record is not None
    assert record["state"] == "completed"
    assert record["request_size"] == len(raw_body)
    assert record["request_body"]["messages"][0]["content"] == "中文 cut \ud83d"
    assert record["original_request_body"]["messages"][0]["content"] == "中文 cut \ud83d"


def test_non_streaming_chat_completions_preserves_413_plain_text_content_type(chat_client):
    client, _ = chat_client
    upstream = _FakeUpstreamResponse(
        413,
        body="Request Entity Too Large\n",
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )
    upstream.ok = False

    with mock.patch.object(upstream_lib, "post", return_value=upstream):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
        )

    assert response.status_code == 413
    assert response.content_type.startswith("text/plain")
    assert response.get_data(as_text=True) == "Request Entity Too Large\n"
