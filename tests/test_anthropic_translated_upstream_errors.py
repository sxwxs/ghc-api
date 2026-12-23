import json
import threading
import time

import pytest
import requests
from flask import Flask

from support import request_cache_modules
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.storage.cache import RequestCache
from ghc_api.llm.common import messages_recovery as web_search_fallback
from ghc_api.llm.paths.messages_via_chat import handler as messages_via_chat
from ghc_api.llm.routes import messages as anthropic
from ghc_api.state import state


def upstream_response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = body.encode("utf-8")
    response._content_consumed = True
    response.headers["Content-Type"] = "application/json; charset=utf-8"
    return response


@pytest.fixture
def translated(monkeypatch):
    cache = RequestCache()
    for module in request_cache_modules():
        monkeypatch.setattr(module, "cache", cache)
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda *_: {})
    monkeypatch.setattr(upstream_lib, "get_copilot_base_url", lambda: "https://example.invalid")
    monkeypatch.setattr(messages_via_chat, "log_error_request", lambda *args: None)
    monkeypatch.setattr(state, "sse_keepalive_interval", 0)
    monkeypatch.setattr(state, "enable_web_search_proxy", False)
    monkeypatch.setattr(state, "max_connection_retries", 0)
    return Flask(__name__), cache


def invoke(stream):
    payload = {"model": "gemini-4-neon", "max_tokens": 8, "stream": stream,
               "messages": [{"role": "user", "content": "你好世界"}]}
    return anthropic.handle_translated_request(
        payload, "request-id", time.time(), "gemini-4-neon", "gemini-4-neon",
        original_request_body=payload, request_headers={},
    )


def test_streamed_upstream_400_is_an_anthropic_error_and_is_recorded(translated, monkeypatch):
    app, cache = translated
    error = {"error": {"message": "invalid request body", "code": "invalid_request_body"}}
    upstream = upstream_response(400, json.dumps(error))
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs)
        return upstream

    monkeypatch.setattr(upstream_lib, "post", post)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)

    assert result.startswith("event: error\n")
    event = json.loads(result.split("data: ", 1)[1])
    assert event == {"type": "error", "error": {"type": "invalid_request_error", "message": "invalid request body"}}
    assert b"\\u4f60" not in sent[0]["data"]
    assert "你好世界".encode() in sent[0]["data"]
    assert json.loads(sent[0]["data"])["messages"][0]["content"] == "你好世界"
    record = cache.get_record("request-id")
    assert record["status_code"] == 400
    assert record["response_body"] == event
    assert record["upstream_response_body"] == error
    assert record["request_size"] == len(sent[0]["data"])
    assert record["response_size"] == len(upstream.content)


def test_streamed_plain_text_error_and_connection_errors_are_valid_events(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream_response(413, "body too large"))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    event = json.loads(result.split("data: ", 1)[1])
    assert event["error"] == {"type": "request_too_large", "message": "body too large"}
    assert cache.get_record("request-id")["response_body"] == event

    def timeout(*args, **kwargs):
        raise requests.exceptions.ReadTimeout()
    monkeypatch.setattr(upstream_lib, "post", timeout)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    event = json.loads(result.split("data: ", 1)[1])
    assert event["error"]["message"] == "Upstream connection failed"
    assert cache.get_record("request-id")["status_code"] == 504


def test_non_streaming_upstream_error_is_translated_and_recorded(translated, monkeypatch):
    app, cache = translated
    error = {"error": {"message": "prompt too long", "code": "context_length_exceeded"}}
    upstream = upstream_response(400, json.dumps(error))
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream)
    with app.test_request_context("/v1/messages", method="POST"):
        response, status = invoke(False)
        result = response.get_json()
    assert status == 400
    assert result == {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt too long"}}
    record = cache.get_record("request-id")
    assert record["upstream_response_body"] == error
    assert record["response_body"] == result


def test_error_after_keepalive_is_still_delivered(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "sse_keepalive_interval", 0.01)

    def slow_post(*args, **kwargs):
        time.sleep(0.04)
        return upstream_response(429, json.dumps({"error": {"message": "try later"}}))

    monkeypatch.setattr(upstream_lib, "post", slow_post)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert result.startswith("event: ping\n")
    assert '"type": "rate_limit_error"' in result
    assert '"message": "try later"' in result
    assert cache.get_record("request-id")["status_code"] == 429


@pytest.mark.parametrize("fallback", [False, True])
def test_slow_error_body_emits_pings(translated, monkeypatch, fallback):
    app, cache = translated
    gate = threading.Event()
    monkeypatch.setattr(state, "sse_keepalive_interval", 0.01)
    monkeypatch.setattr(state, "enable_web_search_proxy", fallback)
    monkeypatch.setattr(web_search_fallback, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(web_search_fallback, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(web_search_fallback, "apply_web_search_fallback", lambda payload, endpoint: payload)

    class SlowResponse(requests.Response):
        @property
        def text(self):
            gate.wait(2)
            return super().text

    slow = SlowResponse()
    slow.status_code = 429
    slow._content = b'{"error":{"message":"try later"}}'
    slow._content_consumed = True
    responses = iter(([upstream_response(400, "search unsupported")] if fallback else []) + [slow])
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: next(responses))
    try:
        with app.test_request_context("/v1/messages", method="POST"):
            response = invoke(True)
            iterator = iter(response.response)
            assert next(iterator).startswith("event: ping\n")
            gate.set()
            result = "".join(iterator)
        assert '"message": "try later"' in result
        assert cache.get_record("request-id")["status_code"] == 429
    finally:
        gate.set()


def test_streamed_success_keeps_translated_events(translated, monkeypatch):
    app, cache = translated
    chunk = {"id": "chat-1", "model": "gemini-4-neon", "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None},
    ]}
    upstream = upstream_response(200, "data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert "event: message_start" in result
    assert '"text": "Hello"' in result
    assert cache.get_record("request-id")["status_code"] == 200


def test_fallback_error_is_reported_and_retry_payload_is_recorded(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "enable_web_search_proxy", True)
    monkeypatch.setattr(web_search_fallback, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(web_search_fallback, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(web_search_fallback, "apply_web_search_fallback", lambda payload, endpoint: payload)
    new_payload = {"model": "gemini-4-neon", "messages": [{"role": "user", "content": "搜索"}], "stream": True}
    monkeypatch.setattr(messages_via_chat, "translate_anthropic_to_openai", lambda _: new_payload)
    responses = iter([
        upstream_response(400, "search unsupported"),
        upstream_response(429, json.dumps({"error": {"message": "try later"}})),
    ])
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: next(responses))
    # Invoke the streaming helper directly so the monkeypatched translator is
    # only used by the search fallback.
    with app.test_request_context("/v1/messages", method="POST"):
        response = messages_via_chat.stream_messages_via_chat(
            {"model": "gemini-4-neon", "messages": [], "stream": True}, {}, "retry-id",
            {"model": "gemini-4-neon"}, 1, time.time(), "gemini-4-neon", "gemini-4-neon",
        )
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert '"message": "try later"' in result
    record = cache.get_record("retry-id")
    assert record["status_code"] == 429
    assert record["request_body"] == new_payload
    assert record["request_size"] == len(messages_via_chat._translated_chat_body(new_payload))


@pytest.mark.parametrize("body, message", [
    ('{"detail":"prompt scan limit exceeded"}', "prompt scan limit exceeded"),
    ('{"error":"upstream rejected the request"}', "upstream rejected the request"),
    ('{"error":{"detail":"nested scan limit"}}', "nested scan limit"),
])
def test_structured_error_message_is_preserved(translated, monkeypatch, body, message):
    app, cache = translated
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream_response(413, body))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    event = json.loads(result.split("data: ", 1)[1])
    assert event["error"]["message"] == message
    assert cache.get_record("request-id")["response_body"] == event


def test_sse_error_after_output_is_reported(translated, monkeypatch):
    app, cache = translated
    chunk = {"id": "chat-1", "model": "gemini-4-neon", "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None},
    ]}
    error = {"error": {"message": "stream failed", "code": "provider_error"}}
    upstream = upstream_response(200, f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(error)}\n\n")
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert '"text": "Hello"' in result
    assert 'event: error\n' in result
    assert '"message": "stream failed"' in result
    record = cache.get_record("request-id")
    assert record["status_code"] == 502
    assert record["upstream_response_body"] == error
    assert record["response_size"] == len(json.dumps(chunk)) + len(json.dumps(error).encode("utf-8"))


def test_close_after_terminal_error_keeps_upstream_status(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream_response(400, '{"error":{"message":"invalid"}}'))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        iterator = iter(response.response)
        assert next(iterator).startswith("event: error\n")
        iterator.close()
    assert cache.get_record("request-id")["status_code"] == 400


def test_disconnect_waiting_for_headers_closes_late_response(translated, monkeypatch):
    import threading

    app, cache = translated
    gate = threading.Event()
    closed = threading.Event()
    monkeypatch.setattr(state, "sse_keepalive_interval", 0.01)
    upstream = upstream_response(200, "")
    monkeypatch.setattr(upstream, "close", closed.set)

    def slow_post(*args, **kwargs):
        gate.wait(2)
        return upstream

    monkeypatch.setattr(upstream_lib, "post", slow_post)
    try:
        with app.test_request_context("/v1/messages", method="POST"):
            response = invoke(True)
            iterator = iter(response.response)
            assert next(iterator).startswith("event: ping\n")
            iterator.close()
        assert cache.get_record("request-id")["status_code"] == 499
    finally:
        gate.set()
    assert closed.wait(2)


def test_non_streaming_retry_exhaustion_returns_error(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "enable_web_search_proxy", True)
    monkeypatch.setattr(web_search_fallback, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(web_search_fallback, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(web_search_fallback, "apply_web_search_fallback", lambda payload, endpoint: payload)
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return upstream_response(400, '{"error":{"message":"search unsupported"}}')

    monkeypatch.setattr(upstream_lib, "post", post)
    with app.test_request_context("/v1/messages", method="POST"):
        response, status = invoke(False)
    assert len(calls) == 4
    assert status == 400
    assert response.get_json()["error"]["message"] == "search unsupported"
    assert cache.get_record("request-id")["status_code"] == 400


def test_error_body_read_failure_closes_response(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "enable_web_search_proxy", True)
    monkeypatch.setattr(web_search_fallback, "has_web_search_tool", lambda _: True)

    class BrokenResponse:
        status_code = 400
        ok = False
        closed = False

        @property
        def text(self):
            raise requests.exceptions.ReadTimeout("body timed out")

        def close(self):
            self.closed = True

    upstream = BrokenResponse()
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        result = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert '"message": "Upstream connection failed"' in result
    assert upstream.closed
    assert cache.get_record("request-id")["status_code"] == 504


@pytest.mark.parametrize("close_after_error", [False, True])
def test_interrupted_stream_records_error_after_partial_output(translated, monkeypatch, close_after_error):
    app, cache = translated
    chunk = {"id": "chat-1", "model": "gemini-4-neon", "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None},
    ]}

    class InterruptedResponse:
        status_code = 200
        ok = True

        def iter_lines(self):
            yield ("data: " + json.dumps(chunk)).encode()
            raise requests.exceptions.ChunkedEncodingError("stream interrupted")

        def close(self):
            pass

    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: InterruptedResponse())
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        iterator = iter(response.response)
        parts = []
        for part in iterator:
            parts.append(part)
            if close_after_error and part.startswith("event: error\n"):
                iterator.close()
                break
    assert any("stream interrupted" in part for part in parts)
    record = cache.get_record("request-id")
    assert record["status_code"] == 500
    assert record["response_body"]["error"]["message"] == "stream interrupted"


def test_translated_chat_body_escapes_only_lone_surrogates():
    payload = {"messages": [{"role": "user", "content": "中文 cut \ud83d"}]}
    raw = messages_via_chat._translated_chat_body(payload)
    assert "中文 cut ".encode("utf-8") + b'\\ud83d"' in raw
    assert json.loads(raw) == payload


def _sse_stream(chunks, done=True):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return upstream_response(200, "".join(lines))


def _parse_anthropic_sse(body: str):
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def test_gemini_empty_stream_retries_once_and_sums_usage(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 2)
    empty = {
        "id": "empty-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 80}},
    }
    good = [
        {"id": "ans-2", "model": "gemini-4-neon", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]},
        {
            "id": "ans-2",
            "model": "gemini-4-neon",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 40}},
        },
    ]
    responses = [_sse_stream([empty]), _sse_stream(good)]
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["data"])
        return responses[len(calls) - 1]

    monkeypatch.setattr(upstream_lib, "post", post)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)

    assert len(calls) == 2
    assert calls[0] == calls[1]
    events = _parse_anthropic_sse(body)
    starts = [e for e in events if e["type"] == "message_start"]
    assert len(starts) == 1
    assert starts[0]["message"]["id"] == "ans-2"
    assert any(e.get("delta", {}).get("text") == "Hi" for e in events)
    assert events[-1]["type"] == "message_stop"
    record = cache.get_record("request-id")
    assert record["status_code"] == 200
    assert (record["input_tokens"], record["cache_read_input_tokens"], record["output_tokens"]) == (30, 120, 34)


def test_gemini_exhausted_empty_streams_emit_anthropic_error_and_keep_usage(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 2)
    empty = {
        "id": "empty-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 80}},
    }
    responses = iter([_sse_stream([empty]), _sse_stream([empty])])
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        return next(responses)

    monkeypatch.setattr(upstream_lib, "post", post)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)

    assert len(calls) == 2
    events = _parse_anthropic_sse(body)
    assert events == [{
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "Upstream Gemini stream ended without output or a finish reason.",
        },
    }]
    record = cache.get_record("request-id")
    assert record["status_code"] == 502
    assert (record["input_tokens"], record["cache_read_input_tokens"], record["output_tokens"]) == (40, 160, 60)


def test_gemini_empty_stream_guards_non_gemini_and_partial_output(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 2)
    empty = {
        "id": "empty-1",
        "model": "gpt-4.1",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}},
    }
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        return _sse_stream([empty])

    monkeypatch.setattr(upstream_lib, "post", post)
    payload = {"model": "gpt-4.1", "max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with app.test_request_context("/v1/messages", method="POST"):
        response = anthropic.handle_translated_request(
            payload, "non-gemini-id", time.time(), "gpt-4.1", "gpt-4.1",
            original_request_body=payload, request_headers={},
        )
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert len(calls) == 1
    assert "event: error" not in body
    assert cache.get_record("non-gemini-id")["status_code"] == 200

    # Incomplete Gemini stream (no [DONE]) must flush without replaying.
    calls.clear()
    monkeypatch.setattr(upstream_lib, "post", lambda *a, **kw: (calls.append(1) or _sse_stream([empty], done=False)))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert len(calls) == 1
    assert "event: message_start" in body
    assert "event: error" not in body

    # Stream with visible output followed by an empty chunk must not replay.
    calls.clear()
    partial = {
        "id": "partial-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "partial"}}],
    }
    monkeypatch.setattr(upstream_lib, "post", lambda *a, **kw: (calls.append(1) or _sse_stream([partial, empty])))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert len(calls) == 1
    assert '"text": "partial"' in body
    assert "event: error" not in body


def test_gemini_empty_stream_failed_retry_preserves_first_attempt_usage(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 1)
    monkeypatch.setattr(messages_via_chat.time, "sleep", lambda _: None)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    empty = {
        "id": "empty-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 80}},
    }

    # Retry failing with ConnectionError keeps first attempt's usage.
    calls = []

    def post_conn_err(url, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _sse_stream([empty])
        raise requests.exceptions.ConnectionError("reset on retry")

    monkeypatch.setattr(upstream_lib, "post", post_conn_err)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    record = cache.get_record("request-id")
    assert record["status_code"] == 504
    assert (record["input_tokens"], record["cache_read_input_tokens"], record["output_tokens"]) == (20, 80, 30)

    # Retry failing with HTTP 429 also keeps first attempt's usage.
    responses = iter([_sse_stream([empty]), upstream_response(429, '{"error":{"message":"rate limited"}}')])
    monkeypatch.setattr(upstream_lib, "post", lambda *a, **kw: next(responses))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)
    assert '"message": "rate limited"' in body
    record = cache.get_record("request-id")
    assert record["status_code"] == 429
    assert (record["input_tokens"], record["cache_read_input_tokens"], record["output_tokens"]) == (20, 80, 30)


def test_streamed_connection_error_retries_and_refreshes_auth_header(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 2)
    monkeypatch.setattr(state, "copilot_token", "stale-token")
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda *_: {"Authorization": "Bearer stale-token"})
    monkeypatch.setattr(messages_via_chat.time, "sleep", lambda _: None)

    def refresh_token():
        state.copilot_token = "fresh-token"

    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", refresh_token)
    good_chunk = {
        "id": "ok-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Recovered"}, "finish_reason": "stop"}],
    }
    sent_auth = []

    def post(url, **kwargs):
        sent_auth.append(kwargs["headers"].get("Authorization"))
        if len(sent_auth) == 1:
            raise requests.exceptions.ConnectionError("transient reset")
        return _sse_stream([good_chunk])

    monkeypatch.setattr(upstream_lib, "post", post)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(True)
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)

    assert sent_auth == ["Bearer stale-token", "Bearer fresh-token"]
    assert '"text": "Recovered"' in body
    assert cache.get_record("request-id")["status_code"] == 200


def test_streamed_orphaned_tool_result_recovers_even_if_error_log_fails(translated, monkeypatch):
    app, cache = translated
    logged_errors = []

    def failing_log(*args):
        logged_errors.append(args)
        raise OSError("disk full")

    monkeypatch.setattr(messages_via_chat, "log_error_request", failing_log)

    orphan_err = json.dumps({
        "error": {
            "message": "unexpected `tool_use_id` found in `tool_result` blocks: toolu_orphan. Each `tool_result` block must have a corresponding `tool_use` block."
        }
    })
    good_chunk = {
        "id": "ok-2",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Cleaned"}, "finish_reason": "stop"}],
    }
    sent_bodies = []
    responses = iter([upstream_response(400, orphan_err), _sse_stream([good_chunk])])

    def post(url, **kwargs):
        sent_bodies.append(json.loads(kwargs["data"].decode("utf-8")))
        return next(responses)

    monkeypatch.setattr(upstream_lib, "post", post)
    payload = {
        "model": "gemini-4-neon",
        "max_tokens": 16,
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "stale"},
                    {"type": "text", "text": "continue"},
                ],
            }
        ],
    }
    with app.test_request_context("/v1/messages", method="POST"):
        response = anthropic.handle_translated_request(
            payload, "orphan-id", time.time(), "gemini-4-neon", "gemini-4-neon",
            original_request_body=payload, request_headers={},
        )
        body = "".join(part.decode() if isinstance(part, bytes) else part for part in response.response)

    assert len(logged_errors) == 1
    assert len(sent_bodies) == 2
    assert any(m.get("role") == "tool" for m in sent_bodies[0]["messages"])
    assert not any(m.get("role") == "tool" for m in sent_bodies[1]["messages"])
    assert '"text": "Cleaned"' in body
    assert cache.get_record("orphan-id")["status_code"] == 200

