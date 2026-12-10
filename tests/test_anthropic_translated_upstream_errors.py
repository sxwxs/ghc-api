import json
import threading
import time

import pytest
import requests
from flask import Flask

from support import request_cache_modules
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.storage.cache import RequestCache
from ghc_api.llm.common import messages_recovery
from ghc_api.llm.common.handler import RequestContext
from ghc_api.llm.paths.messages_via_chat import handler as messages_via_chat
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
    return Flask(__name__), cache


def invoke(stream):
    payload = {"model": "gemini-4-neon", "max_tokens": 8, "stream": stream,
               "messages": [{"role": "user", "content": "你好世界"}]}
    return messages_via_chat.handler.handle(RequestContext(
        request_id="request-id", start_time=time.time(),
        original_model="gemini-4-neon", translated_model="gemini-4-neon",
        payload=payload, original_request_body=payload, request_headers={},
    ))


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


def test_non_streaming_success_is_translated_and_recorded(translated, monkeypatch):
    app, cache = translated
    completion = {
        "id": "chatcmpl-1",
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
    }
    monkeypatch.setattr(upstream_lib, "post", lambda *args, **kwargs: upstream_response(200, json.dumps(completion)))
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(False)
        result = response.get_json()
    assert response.status_code == 200
    assert result["type"] == "message"
    assert result["content"] == [{"type": "text", "text": "hi"}]
    record = cache.get_record("request-id")
    assert record["status_code"] == 200
    assert record["response_body"] == result
    assert record["input_tokens"] == 8
    assert record["output_tokens"] == 3
    assert record["cache_read_input_tokens"] == 4


def test_non_streaming_connection_failure_is_an_anthropic_504(translated, monkeypatch):
    app, cache = translated
    monkeypatch.setattr(state, "max_connection_retries", 0)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)

    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError("upstream down")

    monkeypatch.setattr(upstream_lib, "post", refuse)
    with app.test_request_context("/v1/messages", method="POST"):
        response = invoke(False)
    assert response.status_code == 504
    assert response.get_json() == {"type": "error", "error": {
        "type": "api_error",
        "message": "Upstream connection error after 1 attempts: ConnectionError",
    }}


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
    monkeypatch.setattr(messages_recovery, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(messages_recovery, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(messages_recovery, "apply_web_search_fallback", lambda payload, endpoint: payload)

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
    monkeypatch.setattr(messages_recovery, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(messages_recovery, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(messages_recovery, "apply_web_search_fallback", lambda payload, endpoint: payload)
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
    monkeypatch.setattr(messages_recovery, "has_web_search_tool", lambda _: True)
    monkeypatch.setattr(messages_recovery, "is_web_search_unsupported_error", lambda status, text: status == 400)
    monkeypatch.setattr(messages_recovery, "apply_web_search_fallback", lambda payload, endpoint: payload)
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
    monkeypatch.setattr(messages_recovery, "has_web_search_tool", lambda _: True)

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
