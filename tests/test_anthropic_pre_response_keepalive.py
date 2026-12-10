import json
import time
import unittest
from unittest import mock

import requests
from flask import Flask

from support import isolated_request_cache
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.storage.cache import RequestCache
from ghc_api.llm.paths.messages_direct import handler as messages_direct
from ghc_api.llm.paths.messages_via_chat import handler as messages_via_chat
from ghc_api.state import state


class _FakeStreamResponse:
    status_code = 200
    ok = True
    text = ""

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        yield from self._lines

    def close(self):
        pass


class _FakeErrorResponse:
    ok = False

    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body

    def close(self):
        pass


def _collect_response(response):
    return "".join(
        chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        for chunk in response.response
    )


class DirectAnthropicPreResponseKeepaliveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = Flask(__name__)
        self.cache = RequestCache()
        self._patches = [
            isolated_request_cache(self.cache),
            mock.patch.object(state, "sse_keepalive_interval", 0.05),
            mock.patch.object(state, "enable_tool_call_recovery", False),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in reversed(self._patches):
            patcher.stop()

    def _payload(self):
        return {
            "model": "claude-opus-4",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "stream": True,
        }

    def _upstream_response(self):
        message_start = json.dumps({
            "type": "message_start",
            "message": {"model": "claude-opus-4", "usage": {"input_tokens": 1}},
        })
        return _FakeStreamResponse([
            b"event: message_start",
            f"data: {message_start}".encode(),
            b"data: [DONE]",
        ])

    def test_slow_upstream_headers_emit_ping_before_real_events(self):
        def slow_post(*args, **kwargs):
            time.sleep(0.12)
            return self._upstream_response()

        with mock.patch.object(upstream_lib, "post", side_effect=slow_post):
            with self.app.test_request_context("/v1/messages", method="POST"):
                response = messages_direct.handle_direct_anthropic_request(
                    self._payload(),
                    request_id="req-pre-header",
                    start_time=time.time(),
                    original_model="claude-opus-4",
                    translated_model="claude-opus-4",
                    original_request_body=self._payload(),
                    request_headers={},
                )
                body = _collect_response(response)

        self.assertTrue(body.startswith('event: ping\ndata: {"type": "ping"}\n\n'))
        self.assertIn("event: message_start\n", body)
        self.assertIn('"type": "message_start"', body)

    def test_fast_upstream_headers_do_not_emit_pre_response_ping(self):
        with mock.patch.object(upstream_lib, "post", return_value=self._upstream_response()):
            with self.app.test_request_context("/v1/messages", method="POST"):
                response = messages_direct.handle_direct_anthropic_request(
                    self._payload(),
                    request_id="req-fast-header",
                    start_time=time.time(),
                    original_model="claude-opus-4",
                    translated_model="claude-opus-4",
                    original_request_body=self._payload(),
                    request_headers={},
                )
                body = _collect_response(response)

        self.assertNotIn('event: ping\ndata: {"type": "ping"}\n\n', body)
        self.assertIn("event: message_start\n", body)

    def _stream_direct(self, request_id, post):
        with mock.patch.object(upstream_lib, "post", side_effect=post), \
                mock.patch.object(upstream_lib, "ensure_copilot_token"), \
                mock.patch.object(messages_direct, "log_error_request"), \
                mock.patch.object(messages_direct, "log_connection_retry"), \
                mock.patch.object(state, "max_connection_retries", 0), \
                mock.patch.object(state, "enable_web_search_proxy", False):
            with self.app.test_request_context("/v1/messages", method="POST"):
                response = messages_direct.handle_direct_anthropic_request(
                    self._payload(),
                    request_id=request_id,
                    start_time=time.time(),
                    original_model="claude-opus-4",
                    translated_model="claude-opus-4",
                    original_request_body=self._payload(),
                    request_headers={},
                )
                return _collect_response(response)

    def test_slow_upstream_error_is_sent_as_an_event_and_recorded(self):
        error = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad request"}}

        def slow_post(*args, **kwargs):
            time.sleep(0.12)
            return _FakeErrorResponse(400, error)

        body = self._stream_direct("req-slow-error", slow_post)

        self.assertTrue(body.startswith('event: ping\ndata: {"type": "ping"}\n\n'))
        self.assertIn(f"event: error\ndata: {json.dumps(error)}\n\n", body)
        record = self.cache.get_record("req-slow-error")
        self.assertEqual(record["status_code"], 400)
        self.assertEqual(record["response_body"], error)
        self.assertEqual(record["endpoint"], "/v1/messages")

    def test_slow_connection_failure_is_recorded_as_504(self):
        def slow_failure(*args, **kwargs):
            time.sleep(0.12)
            raise requests.exceptions.ConnectionError("upstream down")

        body = self._stream_direct("req-slow-connection-error", slow_failure)

        self.assertIn("event: error\n", body)
        record = self.cache.get_record("req-slow-connection-error")
        self.assertEqual(record["status_code"], 504)
        self.assertEqual(
            record["response_body"]["error"]["message"],
            "Upstream connection error after 1 attempts: ConnectionError",
        )

    def test_translated_stream_slow_upstream_headers_emit_ping(self):
        def slow_post(*args, **kwargs):
            time.sleep(0.12)
            return _FakeStreamResponse([b"data: [DONE]"])

        with mock.patch.object(upstream_lib, "post", side_effect=slow_post):
            with self.app.test_request_context("/v1/messages", method="POST"):
                response = messages_via_chat.stream_messages_via_chat(
                    openai_payload={
                        "model": "gpt-5",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": True,
                    },
                    headers={},
                    request_id="req-translated-pre-header",
                    anthropic_payload=self._payload(),
                    request_size=10,
                    start_time=time.time(),
                    original_model="claude-via-openai",
                    translated_model="gpt-5",
                    original_request_body=self._payload(),
                    request_headers={},
                )
                body = _collect_response(response)

        self.assertTrue(body.startswith('event: ping\ndata: {"type": "ping"}\n\n'))


if __name__ == "__main__":
    unittest.main()
