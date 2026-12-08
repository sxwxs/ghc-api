import json
import queue
import threading
import time
import unittest
from unittest import mock

import requests

from ghc_api.lib import upstream as upstream_lib
from ghc_api.app import create_app
from ghc_api.cache import RequestCache
from ghc_api.paths import responses_direct as responses_direct_path
from ghc_api.routes import openai as openai_routes
from ghc_api.sse import base as base_module
from ghc_api.state import state


class _FakeStreamResponse:
    def __init__(self, lines=(), status_code=200, text="", close_event=None):
        self._lines = lines
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = text
        self._close_event = close_event
        self.closed = False

    def iter_lines(self):
        yield from self._lines

    def close(self):
        self.closed = True
        if self._close_event is not None:
            self._close_event.set()

    def json(self):
        return json.loads(self.text)


class _CompletedResult:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def get(self, timeout=None):
        if self.error is not None:
            raise self.error
        return self.result

    def cancel(self):
        if self.result is not None:
            self.result.close()


class ResponsesPreResponseKeepaliveTest(unittest.TestCase):
    def setUp(self):
        self.saved_models = state.models
        self.saved_retries = state.enable_responses_early_failure_retry
        self.saved_connection_retries = state.max_connection_retries
        self.saved_auto_remove = state.auto_remove_encrypted_content_on_parse_error
        self.saved_keepalive = state.sse_keepalive_interval
        self.saved_grace = state.responses_pre_header_grace
        state.models = {"data": [
            {"id": "gpt-5", "supported_endpoints": ["/responses"]},
        ]}
        state.enable_responses_early_failure_retry = False
        # Which path a request takes is decided entirely by these two values
        # against the upstream delay, so every test pins them explicitly rather
        # than depending on the shipped defaults.
        state.sse_keepalive_interval = 1
        state.responses_pre_header_grace = 0.05
        self.cache = RequestCache()
        self.app = create_app()

    def tearDown(self):
        state.models = self.saved_models
        state.enable_responses_early_failure_retry = self.saved_retries
        state.max_connection_retries = self.saved_connection_retries
        state.auto_remove_encrypted_content_on_parse_error = self.saved_auto_remove
        state.sse_keepalive_interval = self.saved_keepalive
        state.responses_pre_header_grace = self.saved_grace

    def test_stream_sends_headers_and_keepalive_before_upstream_headers(self):
        completed = json.dumps({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        })
        first_chunk_seen = threading.Event()
        released = threading.Event()

        def slow_post(*args, **kwargs):
            # Block until the client actually received the keepalive, so this
            # asserts ordering instead of racing a sleep against a deadline.
            first_chunk_seen.wait(5)
            released.set()
            return _FakeStreamResponse([
                b"event: response.completed",
                f"data: {completed}".encode(),
                b"data: [DONE]",
            ])

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(upstream_lib, "post", side_effect=slow_post),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=False,
                )
                first_chunk = next(response.response)
                first_chunk = (
                    first_chunk.decode("utf-8")
                    if isinstance(first_chunk, bytes)
                    else first_chunk
                )
                self.assertFalse(
                    released.is_set(),
                    "the first downstream chunk must be written before the upstream POST returns",
                )
                first_chunk_seen.set()
                remaining = "".join(
                    chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                    for chunk in response.response
                )

        self.assertEqual(first_chunk, ": keepalive\n\n")
        self.assertIn("event: response.completed\n", remaining)
        self.assertIn("data: [DONE]\n\n", remaining)
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 200)
        self.assertEqual(entry["state"], RequestCache.STATE_COMPLETED)

    def test_fast_connection_failure_uses_streaming_504_path(self):
        state.max_connection_retries = 0
        connection_error = requests.exceptions.ConnectionError("upstream unavailable")

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_connection_retry"),
            mock.patch.object(
                responses_direct_path,
                "_start_responses_post",
                return_value=_CompletedResult(error=connection_error),
            ),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=True,
                )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(body.startswith(": keepalive\n\n"))
        self.assertIn("event: error\n", body)
        self.assertNotIn("response.failed", body)
        self.assertIn('"code": "upstream_connection_error"', body)
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 504)
        self.assertEqual(entry["state"], RequestCache.STATE_ERROR)

    def test_fast_unexpected_failure_uses_streaming_500_path(self):
        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(
                responses_direct_path,
                "_start_responses_post",
                return_value=_CompletedResult(error=ValueError("unexpected")),
            ),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=True,
                )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn('"code": "proxy_error"', body)
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 500)

    def test_fast_upstream_error_preserves_http_status_and_body(self):
        error_body = json.dumps({"error": {"message": "rate limited"}})
        upstream = _FakeStreamResponse(status_code=429, text=error_body)

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_error_request"),
            mock.patch.object(
                responses_direct_path,
                "_start_responses_post",
                return_value=_CompletedResult(result=upstream),
            ),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.get_data(as_text=True), error_body)
        self.assertNotIn(": keepalive", response.get_data(as_text=True))
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 429)

    def test_fast_encrypted_content_error_retries_into_stream(self):
        state.auto_remove_encrypted_content_on_parse_error = True
        error_body = json.dumps({
            "error": {
                "message": "Encrypted function output content could not be decrypted or decoded.",
                "code": "invalid_request_body",
            },
        })
        failed = _FakeStreamResponse(status_code=400, text=error_body)
        completed = json.dumps({
            "type": "response.completed",
            "response": {"status": "completed", "usage": {}},
        })
        succeeded = _FakeStreamResponse(lines=[
            b"event: response.completed",
            f"data: {completed}".encode(),
            b"data: [DONE]",
        ])
        payload = {
            "model": "gpt-5",
            "stream": True,
            "input": [
                {"type": "message", "role": "user", "content": "keep"},
                {"type": "encrypted_content", "encrypted_content": "bad"},
            ],
        }

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_error_request"),
            mock.patch.object(
                responses_direct_path,
                "_start_responses_post",
                return_value=_CompletedResult(result=failed),
            ),
            mock.patch.object(upstream_lib, "post", return_value=succeeded),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7] as post:
            with self.app.test_client() as client:
                response = client.post("/v1/responses", json=payload)
                body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("event: response.completed\n", body)
        self.assertTrue(failed.closed)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.kwargs["json"]["input"], [payload["input"][0]])
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 200)

    def test_fast_connection_failure_retries_successfully(self):
        state.max_connection_retries = 1
        completed = json.dumps({
            "type": "response.completed",
            "response": {"status": "completed", "usage": {}},
        })
        succeeded = _FakeStreamResponse(lines=[
            b"event: response.completed",
            f"data: {completed}".encode(),
            b"data: [DONE]",
        ])

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_connection_retry"),
            mock.patch.object(responses_direct_path.time, "sleep"),
            mock.patch.object(
                responses_direct_path,
                "_start_responses_post",
                side_effect=[
                    _CompletedResult(error=requests.exceptions.ConnectionError("first")),
                    _CompletedResult(result=succeeded),
                ],
            ),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7] as start_post:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                )
                body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("event: response.completed\n", body)
        self.assertEqual(start_post.call_count, 2)
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 200)

    def test_disconnect_closes_eventual_upstream_response(self):
        release_upstream = threading.Event()
        response_closed = threading.Event()
        upstream = _FakeStreamResponse(close_event=response_closed)

        def delayed_post(*args, **kwargs):
            release_upstream.wait(2)
            return upstream

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(upstream_lib, "post", side_effect=delayed_post),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=False,
                )
                first_chunk = next(response.response)
                if isinstance(first_chunk, bytes):
                    first_chunk = first_chunk.decode("utf-8")
                self.assertEqual(first_chunk, ": keepalive\n\n")
                response.close()
                release_upstream.set()
                self.assertTrue(response_closed.wait(1))

        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 499)
        self.assertEqual(entry["state"], RequestCache.STATE_ERROR)
        # Finalized (and counted) exactly once, not just relabelled.
        self.assertEqual(self.cache.request_count, 1)

    def test_keepalive_disabled_restores_the_blocking_path(self):
        """sse_keepalive_interval = 0 is the documented "inject nothing" switch
        (README) and the only runtime way to turn this behavior off, so it must
        keep the pre-header path from running at all - including for an upstream
        that is slow enough to trip the grace.
        """
        state.sse_keepalive_interval = 0
        error_body = {"error": {"message": "bad request"}}

        def slow_post(*args, **kwargs):
            time.sleep(0.2)
            return _FakeStreamResponse(status_code=400, text=json.dumps(error_body))

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_error_request"),
            mock.patch.object(upstream_lib, "post", side_effect=slow_post),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=True,
                )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(body), error_body)
        self.assertNotIn("keepalive", body)

    def test_slow_upstream_error_emits_a_terminal_error_event(self):
        """Once the grace has expired the HTTP status is gone, but the synthetic
        event must be ``error`` and not ``response.failed``:
        RetryingResponsesResponse replays an early ``response.failed``, so a
        chained ghc-api would retry a permanent failure three more times.
        """
        error_body = {"error": {"message": "rate limited", "code": "rate_limit"}}

        def slow_post(*args, **kwargs):
            time.sleep(0.2)
            return _FakeStreamResponse(status_code=429, text=json.dumps(error_body))

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "log_error_request"),
            mock.patch.object(upstream_lib, "post", side_effect=slow_post),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            with self.app.test_client() as client:
                response = client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=True,
                )

        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(body.startswith(": keepalive\n\n"))
        self.assertIn("event: error\n", body)
        self.assertNotIn("response.failed", body)
        payload = json.loads(body.split("event: error\ndata: ", 1)[1].split("\n\n", 1)[0])
        self.assertEqual(payload["type"], "error")
        self.assertEqual(payload["code"], "upstream_error")
        self.assertIn("rate limited", payload["message"])
        self.assertIsNone(payload["param"])
        self.assertEqual(payload["sequence_number"], 0)
        entry = next(iter(self.cache.cache.values()))
        self.assertEqual(entry["status_code"], 429, "the cache must keep the true status")
        self.assertEqual(entry["state"], RequestCache.STATE_ERROR)

    def test_grace_is_capped_by_the_keepalive_interval(self):
        """A grace longer than the keepalive interval would delay the first
        keepalive past the interval the operator configured."""
        state.sse_keepalive_interval = 1
        state.responses_pre_header_grace = 5.0
        recorded = {}

        class _RecordingResult:
            def get(self, timeout=None):
                recorded["timeout"] = timeout
                raise queue.Empty()

            def cancel(self):
                pass

        patches = [
            mock.patch.object(responses_direct_path, "cache", self.cache),
            mock.patch.object(base_module, "cache", self.cache),
            mock.patch.object(upstream_lib, "ensure_copilot_token"),
            mock.patch.object(upstream_lib, "get_copilot_headers", return_value={}),
            mock.patch.object(upstream_lib, "get_copilot_base_url", return_value="https://upstream.test"),
            mock.patch.object(responses_direct_path, "_start_responses_post", return_value=_RecordingResult()),
            mock.patch.object(responses_direct_path, "_stream_pending_responses_request", return_value="streamed"),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            with self.app.test_client() as client:
                client.post(
                    "/v1/responses",
                    json={"model": "gpt-5", "stream": True, "input": []},
                    buffered=True,
                )

        self.assertEqual(recorded["timeout"], 1)


if __name__ == "__main__":
    unittest.main()
