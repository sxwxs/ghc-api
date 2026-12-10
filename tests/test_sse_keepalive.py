"""Tests for ghc_api.llm.common.keepalive.iter_lines_with_keepalive.

The helper reads upstream lines on a background thread and yields a KEEPALIVE
sentinel whenever the stream is idle longer than the configured interval, so the
proxy can emit a client-side ping instead of blocking until the next byte.
"""

import threading
import time
import unittest

import requests

from ghc_api.analytics.counters import counters
from ghc_api.llm.common.keepalive import (
    BackgroundResult,
    KEEPALIVE,
    iter_lines_with_keepalive,
    wait_result_with_keepalive,
)


class _SlowResponse:
    """iter_lines() that sleeps before yielding its (single) line."""

    def __init__(self, delay, line=b"data: hello"):
        self._delay = delay
        self._line = line

    def iter_lines(self):
        time.sleep(self._delay)
        yield self._line

    def close(self):
        pass


class _ImmediateResponse:
    def __init__(self, lines):
        self._lines = lines
        self.closed = False

    def iter_lines(self):
        yield from self._lines

    def close(self):
        self.closed = True


class _RaisingResponse:
    def __init__(self, exc):
        self._exc = exc

    def iter_lines(self):
        raise self._exc
        yield  # pragma: no cover - makes this a generator

    def close(self):
        pass


class _ClosableResult:
    def __init__(self):
        self.closed = threading.Event()

    def close(self):
        self.closed.set()


class KeepaliveTest(unittest.TestCase):
    def _drain_with_return(self, gen):
        out = []
        while True:
            try:
                out.append(next(gen))
            except StopIteration as stop:
                return out, stop.value

    def test_idle_stream_yields_keepalive_before_real_line(self):
        # Line arrives after 0.3s but the keepalive interval is 0.1s, so at least
        # one KEEPALIVE must be emitted before the real line.
        resp = _SlowResponse(delay=0.3, line=b"data: hello")
        out = []
        for item in iter_lines_with_keepalive(resp, interval=0.1):
            out.append(item)
        self.assertIn(KEEPALIVE, out)
        # The real line is delivered, and it comes after the keepalive(s).
        self.assertEqual(out[-1], b"data: hello")
        self.assertIs(out[0], KEEPALIVE)

    def test_interval_zero_is_pure_passthrough(self):
        lines = [b"data: a", b"data: b", b"data: [DONE]"]
        resp = _ImmediateResponse(lines)
        out = list(iter_lines_with_keepalive(resp, interval=0))
        self.assertEqual(out, lines)
        self.assertNotIn(KEEPALIVE, out)
        self.assertTrue(resp.closed)

    def test_interval_zero_closes_response_on_early_consumer_exit(self):
        resp = _ImmediateResponse([b"data: a", b"data: b"])
        stream = iter_lines_with_keepalive(resp, interval=0)

        self.assertEqual(next(stream), b"data: a")
        stream.close()

        self.assertTrue(resp.closed)

    def test_negative_interval_is_pure_passthrough(self):
        lines = [b"data: a"]
        out = list(iter_lines_with_keepalive(_ImmediateResponse(lines), interval=-5))
        self.assertEqual(out, lines)

    def test_fast_stream_yields_no_keepalive(self):
        lines = [b"data: a", b"data: b"]
        out = list(iter_lines_with_keepalive(_ImmediateResponse(lines), interval=5))
        self.assertEqual(out, lines)

    def test_upstream_exception_is_reraised_in_consumer(self):
        resp = _RaisingResponse(requests.exceptions.ReadTimeout("slow"))
        with self.assertRaises(requests.exceptions.ReadTimeout):
            list(iter_lines_with_keepalive(resp, interval=5))

    def test_reader_thread_is_daemon_and_terminates(self):
        before = threading.active_count()
        list(iter_lines_with_keepalive(_ImmediateResponse([b"x"]), interval=5))
        # Give the daemon thread a moment to wind down after the sentinel.
        time.sleep(0.05)
        self.assertLessEqual(threading.active_count(), before + 1)

    def test_background_result_yields_keepalive_until_result_is_ready(self):
        def slow_result():
            time.sleep(0.25)
            return "ready"

        pending = BackgroundResult(slow_result)
        out, result = self._drain_with_return(
            wait_result_with_keepalive(pending, interval=0.1)
        )

        self.assertIn(KEEPALIVE, out)
        self.assertEqual(result, "ready")

    def test_background_result_returns_without_keepalive_when_ready_fast(self):
        pending = BackgroundResult(lambda: "ready")
        out, result = self._drain_with_return(
            wait_result_with_keepalive(pending, interval=5)
        )

        self.assertEqual(out, [])
        self.assertEqual(result, "ready")

    def test_background_result_reraises_exception_in_consumer(self):
        pending = BackgroundResult(lambda: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("boom")
        ))

        with self.assertRaises(requests.exceptions.ConnectionError):
            list(wait_result_with_keepalive(pending, interval=5))

    def test_cancel_closes_eventual_background_result(self):
        release = threading.Event()
        result = _ClosableResult()

        def delayed_result():
            release.wait(1)
            return result

        pending = BackgroundResult(delayed_result)
        pending.cancel()
        release.set()

        self.assertTrue(result.closed.wait(1))

    def test_cancel_closes_already_queued_background_result(self):
        result = _ClosableResult()
        result_ready = threading.Event()

        def ready_result():
            result_ready.set()
            return result

        pending = BackgroundResult(ready_result)
        self.assertTrue(result_ready.wait(1))

        pending.cancel()

        self.assertTrue(result.closed.wait(1))

    def test_cancel_after_get_leaves_the_live_result_alone(self):
        """Once a consumer has taken the result it owns it; a late cancel (the
        route's cleanup path always runs) must not close a stream in use."""
        result = _ClosableResult()
        pending = BackgroundResult(lambda: result)

        self.assertIs(pending.get(timeout=1), result)
        started = time.monotonic()
        pending.cancel()

        self.assertLess(time.monotonic() - started, 0.05, "cancel() must never block")
        self.assertFalse(result.closed.is_set())

    def test_cancel_is_idempotent(self):
        result = _ClosableResult()
        pending = BackgroundResult(lambda: result)

        pending.cancel()
        pending.cancel()
        pending.cancel()

        self.assertTrue(result.closed.wait(1))

    def test_counters_track_started_inflight_and_cancelled(self):
        """In-flight upstream work started here lives outside the WSGI thread
        pool, so these counters are the only thing that makes its occupancy
        visible (dashboard renders unknown counter keys automatically)."""
        counters.reset()
        gate = threading.Event()
        result = _ClosableResult()

        pending = BackgroundResult(lambda: (gate.wait(5), result)[1], label="unittest")
        snapshot = counters.snapshot()
        self.assertEqual(snapshot.get("bg.unittest.started"), 1)
        self.assertEqual(snapshot.get("bg.unittest.inflight"), 1)

        pending.cancel()
        gate.set()

        self.assertTrue(result.closed.wait(1))
        deadline = time.time() + 1
        while time.time() < deadline and counters.snapshot().get("bg.unittest.inflight") != 0:
            time.sleep(0.01)
        snapshot = counters.snapshot()
        self.assertEqual(snapshot.get("bg.unittest.inflight"), 0)
        self.assertEqual(snapshot.get("bg.unittest.cancelled"), 1)
        self.assertEqual(snapshot.get("bg.unittest.orphan_closed"), 1)
        counters.reset()

    def test_done_reports_background_call_completion(self):
        gate = threading.Event()
        pending = BackgroundResult(lambda: (gate.wait(5), "ready")[1])

        self.assertFalse(pending.done)
        gate.set()

        deadline = time.time() + 2
        while not pending.done and time.time() < deadline:
            time.sleep(0.001)
        self.assertTrue(pending.done)
        self.assertEqual(pending.get(timeout=1), "ready")


if __name__ == "__main__":
    unittest.main()
