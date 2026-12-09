"""Configured-proxy retries of an exactly matched upstream rate-limit error."""

import copy
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests
import yaml

from ghc_api.app import create_app
from ghc_api.storage.cache import cache
from ghc_api.analytics.counters import counters
from ghc_api.proxy.client import ProxyRequestError
from ghc_api.proxy.affinity import ProxyAffinityStore
from ghc_api.proxy.client import ProxyRuntime, retry_after_seconds
from ghc_api.proxy.config import ProxyConfigError, ProxyRegistry, parse_proxy_config
from ghc_api.proxy import routes as proxy_routes
from ghc_api.state import state


RATE_LIMITED = {"error": {"message": "Upstream rate limited.", "type": "rate_limit_error", "code": "rate_limited"}}

RULE = {
    "match": {
        "status_code": 429,
        "body": {"error.type": "rate_limit_error", "error.code": "rate_limited"},
    },
}

BASE_CONFIG = {
    "proxies": {
        "demo": {
            "apis": {
                "messages": {
                    "upstream_url": "https://gateway.example.test/v1/messages",
                    "rate_limit_retry": RULE,
                },
            },
            "models": {"demo-model": {}},
        },
    },
}


def config_with(rule=None, drop_rule=False):
    data = copy.deepcopy(BASE_CONFIG)
    api = data["proxies"]["demo"]["apis"]["messages"]
    if drop_rule:
        del api["rate_limit_retry"]
    elif rule is not None:
        api["rate_limit_retry"] = rule
    return data


def rule_with(**overrides):
    rule = copy.deepcopy(RULE)
    rule.update(overrides)
    return rule


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, lines=None, content=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self.headers = headers or {"Content-Type": "application/json"}
        self._lines = lines or []
        self.closed = False
        if content is not None:
            self.content = content
        else:
            self.content = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.text = self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.content)

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        self.closed = True


def rate_limited(headers=None):
    return FakeResponse(status_code=429, payload=RATE_LIMITED, headers=headers)


class FakeClock:
    """Each upstream call takes ``latency`` seconds; ``sleep`` advances time."""

    def __init__(self, latency=0.0):
        self.now = 0.0
        self.latency = latency
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def responses(self, *responses):
        pending = list(responses)

        def post(*args, **kwargs):
            self.now += self.latency
            response = pending.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        return post


class RateLimitRetryConfigTest(unittest.TestCase):
    def rule(self, rule):
        return parse_proxy_config(config_with(rule)).profiles["demo"].apis["messages"].rate_limit_retry

    def test_parses_rule_with_defaults(self):
        rule = self.rule(RULE)
        self.assertEqual(rule.status_code, 429)
        self.assertEqual(
            rule.body_match,
            ((("error", "type"), "rate_limit_error"), (("error", "code"), "rate_limited")),
        )
        self.assertEqual(rule.max_retries, 8)
        self.assertEqual(rule.initial_delay_seconds, 5.0)
        self.assertEqual(rule.max_delay_seconds, 60.0)
        self.assertEqual(rule.max_total_wait_seconds, 210.0)
        self.assertTrue(rule.honor_retry_after)

    def test_absent_or_disabled_rule_means_no_retries(self):
        self.assertIsNone(
            parse_proxy_config(config_with(drop_rule=True)).profiles["demo"].apis["messages"].rate_limit_retry
        )
        self.assertIsNone(self.rule(rule_with(enabled=False)))

    def test_disabled_rule_is_still_validated(self):
        with self.assertRaises(ProxyConfigError):
            self.rule({"enabled": False, "match": {"status_code": 429}})

    def test_rejects_imprecise_or_mistyped_rules(self):
        invalid = {
            "missing match": {"max_retries": 3},
            "missing body": {"match": {"status_code": 429}},
            "empty body": {"match": {"status_code": 429, "body": {}}},
            "status only as string": {"match": {"status_code": "429", "body": {"error.code": "x"}}},
            "success status": {"match": {"status_code": 200, "body": {"error.code": "x"}}},
            "boolean status": {"match": {"status_code": True, "body": {"error.code": "x"}}},
            "empty path segment": {"match": {"status_code": 429, "body": {"error..code": "x"}}},
            "list value": {"match": {"status_code": 429, "body": {"error.code": ["x"]}}},
            "null value": {"match": {"status_code": 429, "body": {"error.code": None}}},
            "unknown rule key": rule_with(max_retry=3),
            "unknown match key": {"match": {"status_code": 429, "body": {"error.code": "x"}, "headers": {}}},
            "zero retries": rule_with(max_retries=0),
            "zero delay": rule_with(initial_delay_seconds=0),
            "max delay below initial": rule_with(initial_delay_seconds=10, max_delay_seconds=5),
            "budget above client timeouts": rule_with(max_total_wait_seconds=601),
            "non-boolean retry-after flag": rule_with(honor_retry_after="yes"),
        }
        for name, rule in invalid.items():
            with self.subTest(name), self.assertRaises(ProxyConfigError):
                self.rule(rule)


class RetryAfterParsingTest(unittest.TestCase):
    def test_parses_milliseconds_seconds_and_dates(self):
        self.assertEqual(retry_after_seconds({"retry-after-ms": "1500", "Retry-After": "9"}), 1.5)
        self.assertEqual(retry_after_seconds({"Retry-After": "12"}), 12.0)
        self.assertEqual(retry_after_seconds({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}), 0.0)
        self.assertGreater(retry_after_seconds({"Retry-After": "Fri, 31 Dec 2100 23:59:59 GMT"}), 0)

    def test_ignores_absent_or_invalid_values(self):
        for headers in ({}, {"Retry-After": ""}, {"Retry-After": "soon"}, {"Retry-After": "-1"},
                        {"retry-after-ms": "nan"}):
            with self.subTest(headers=headers):
                self.assertIsNone(retry_after_seconds(headers))
        self.assertEqual(retry_after_seconds({"retry-after-ms": "bad", "Retry-After": "3"}), 3.0)


class RateLimitRetryRuntimeTest(unittest.TestCase):
    def setUp(self):
        counters.reset()
        self.addCleanup(counters.reset)

    def post(self, *responses, rule=None, drop_rule=False, jitter=1.0, latency=0.0, sleep=None):
        profile = parse_proxy_config(config_with(rule, drop_rule)).profiles["demo"]
        api, model, model_api = profile.resolve("messages", "demo-model")
        clock = FakeClock(latency)
        runtime = ProxyRuntime(
            registry=ProxyRegistry(Path("missing-config.yaml")),
            sleep=sleep or clock.sleep, clock=clock, random_fn=lambda: jitter,
        )
        with mock.patch("ghc_api.proxy.client.requests.post", side_effect=clock.responses(*responses)) as post:
            result = runtime.post(profile, api, model, model_api, {"model": "demo-model"}, True,
                                  request_id="req-1")
        return result, post, clock

    def test_retries_matched_error_until_the_upstream_accepts(self):
        first, second, final = rate_limited(), rate_limited(), FakeResponse(payload={"id": "msg-1"})
        result, post, clock = self.post(first, second, final)

        self.assertIs(result.response, final)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(clock.sleeps, [5.0, 10.0])
        self.assertTrue(first.closed and second.closed)
        self.assertFalse(final.closed)
        self.assertEqual(result.rate_limit_retry, {
            "retries": 2, "waited_seconds": 15.0, "stopped_by": None, "retry_after_seconds": None,
        })
        bodies = [call.kwargs["json"] for call in post.call_args_list]
        self.assertEqual(bodies, [bodies[0]] * 3)
        self.assertTrue(all(call.kwargs["stream"] for call in post.call_args_list))

    def test_jitter_shortens_the_backoff_by_at_most_half(self):
        _, _, clock = self.post(rate_limited(), rate_limited(), FakeResponse(payload={}), jitter=0.0)
        self.assertEqual(clock.sleeps, [2.5, 5.0])

    def test_backoff_is_capped_by_max_delay(self):
        rule = rule_with(initial_delay_seconds=40, max_delay_seconds=60, max_total_wait_seconds=600)
        _, _, clock = self.post(rate_limited(), rate_limited(), rate_limited(), FakeResponse(payload={}),
                                rule=rule)
        self.assertEqual(clock.sleeps, [40.0, 60.0, 60.0])

    def test_only_the_exact_error_is_retried(self):
        other_code = {"error": {"message": "slow down", "type": "rate_limit_error", "code": "quota_exceeded"}}
        anthropic_shape = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
        wrong_type = {"error": {"type": "rate_limit_error", "code": 429}}
        cases = {
            "different code": FakeResponse(status_code=429, payload=other_code),
            "missing field": FakeResponse(status_code=429, payload=anthropic_shape),
            "same value, other JSON type": FakeResponse(status_code=429, payload=wrong_type),
            "other status": FakeResponse(status_code=503, payload=RATE_LIMITED),
            "not JSON": FakeResponse(status_code=429, content=b"Too Many Requests"),
            "JSON array": FakeResponse(status_code=429, content=b"[1]"),
            "success": FakeResponse(payload=RATE_LIMITED),
        }
        for name, response in cases.items():
            with self.subTest(name):
                result, post, clock = self.post(response)
                self.assertIs(result.response, response)
                self.assertEqual(post.call_count, 1)
                self.assertEqual(clock.sleeps, [])
                self.assertIsNone(result.rate_limit_retry)
                self.assertFalse(response.closed)

    def test_without_a_rule_the_error_is_returned_unchanged(self):
        response = rate_limited()
        result, post, clock = self.post(response, drop_rule=True)
        self.assertIs(result.response, response)
        self.assertEqual(post.call_count, 1)
        self.assertIsNone(result.rate_limit_retry)

    def test_gives_up_after_max_retries_and_returns_the_last_error_intact(self):
        last = rate_limited()
        result, post, clock = self.post(rate_limited(), rate_limited(), last, rule=rule_with(max_retries=2))

        self.assertIs(result.response, last)
        self.assertFalse(last.closed)
        self.assertEqual(json.loads(last.content), RATE_LIMITED)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(result.rate_limit_retry["stopped_by"], "max_retries")
        self.assertEqual(result.rate_limit_retry["retries"], 2)

    def test_never_sleeps_past_the_total_wait_budget(self):
        # Waits 5 and 10 (t=17 with 1s upstream latency); the next 20 would end at 38 > 30.
        rule = rule_with(max_total_wait_seconds=30)
        result, post, clock = self.post(rate_limited(), rate_limited(), rate_limited(), rule=rule, latency=1.0)

        self.assertEqual(clock.sleeps, [5.0, 10.0])
        self.assertEqual(post.call_count, 3)
        self.assertEqual(result.rate_limit_retry, {
            "retries": 2, "waited_seconds": 15.0, "stopped_by": "max_total_wait", "retry_after_seconds": None,
        })

    def test_retry_after_extends_the_backoff(self):
        _, _, clock = self.post(
            rate_limited({"Retry-After": "30"}), rate_limited({"retry-after-ms": "1500"}),
            FakeResponse(payload={}),
        )
        self.assertEqual(clock.sleeps, [30.0, 10.0])

    def test_retry_after_beyond_the_budget_returns_at_once(self):
        response = rate_limited({"Retry-After": "300"})
        result, post, clock = self.post(response)

        self.assertIs(result.response, response)
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(result.rate_limit_retry, {
            "retries": 0, "waited_seconds": 0.0, "stopped_by": "max_total_wait", "retry_after_seconds": 300.0,
        })

    def test_counters_show_retries_and_their_outcome(self):
        self.post(rate_limited(), rate_limited(), FakeResponse(payload={}))
        self.assertEqual(counters.snapshot(), {
            "proxy.rate_limit_retry": 2,
            "proxy.rate_limit_retry_succeeded": 1,
            "proxy.rate_limit_retry_waiting": 0,
        })

        counters.reset()
        self.post(rate_limited(), rate_limited(), rate_limited(), rule=rule_with(max_retries=2))
        self.assertEqual(counters.snapshot(), {
            "proxy.rate_limit_retry": 2,
            "proxy.rate_limit_retry_gave_up": 1,
            "proxy.rate_limit_retry_waiting": 0,
        })

        counters.reset()
        self.post(rate_limited({"Retry-After": "300"}))
        self.assertEqual(counters.snapshot(), {"proxy.rate_limit_retry_gave_up": 1})

        counters.reset()
        self.post(rate_limited(), FakeResponse(status_code=500, payload={"error": "boom"}))
        self.assertEqual(counters.snapshot(), {
            "proxy.rate_limit_retry": 1,
            "proxy.rate_limit_retry_waiting": 0,
        })

        counters.reset()
        self.post(FakeResponse(payload={}), rate_limited())
        self.assertEqual(counters.snapshot(), {})

    def test_waiting_gauge_covers_the_retry_and_survives_a_failed_attempt(self):
        seen = []

        def sleep(seconds):
            seen.append(counters.snapshot()["proxy.rate_limit_retry_waiting"])

        with self.assertRaises(ProxyRequestError):
            self.post(rate_limited(), rate_limited(), requests.exceptions.ConnectionError("down"), sleep=sleep)

        self.assertEqual(seen, [1, 1])
        self.assertEqual(counters.snapshot()["proxy.rate_limit_retry_waiting"], 0)
        self.assertEqual(counters.snapshot()["proxy.rate_limit_retry"], 2)

    def test_retry_after_can_be_ignored(self):
        _, _, clock = self.post(
            rate_limited({"Retry-After": "300"}), FakeResponse(payload={}),
            rule=rule_with(honor_retry_after=False),
        )
        self.assertEqual(clock.sleeps, [5.0])


class RateLimitRetryRouteTest(unittest.TestCase):
    def setUp(self):
        self.saved_enable_auth = state.enable_auth
        state.enable_auth = False
        self._reset_cache()
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        config_path = root / "proxies.yaml"
        config_path.write_text(yaml.safe_dump(config_with(rule_with(max_retries=2))), encoding="utf-8")
        self.clock = FakeClock()
        runtime = ProxyRuntime(
            registry=ProxyRegistry(config_path),
            affinity_store=ProxyAffinityStore(root / "affinity.json"),
            sleep=self.clock.sleep, clock=self.clock, random_fn=lambda: 1.0,
        )
        self.runtime_patch = mock.patch.object(proxy_routes, "proxy_runtime", runtime)
        self.runtime_patch.start()
        self.app = create_app()

    def tearDown(self):
        self.runtime_patch.stop()
        self.temp_dir.cleanup()
        state.enable_auth = self.saved_enable_auth
        self._reset_cache()
        counters.reset()

    @staticmethod
    def _reset_cache():
        with cache.lock:
            cache.cache.clear()

    def send(self, *responses):
        with mock.patch("ghc_api.proxy.client.requests.post", side_effect=self.clock.responses(*responses)):
            with self.app.test_client() as client:
                response = client.post("/proxy/demo/v1/messages", json={
                    "model": "demo-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 16,
                    "stream": True,
                })
                body = response.get_data(as_text=True)
        records = [cache.get_record(request_id) for request_id in cache.cache]
        self.assertEqual(len(records), 1)
        return response, body, records[0]

    def test_client_only_sees_the_stream_after_internal_retries(self):
        stream = FakeResponse(
            headers={"Content-Type": "text/event-stream"},
            lines=[b"event: message_stop", b'data: {"type":"message_stop"}'],
            content=b"unused",
        )
        response, body, record = self.send(rate_limited({"Retry-After": "7"}), stream)

        self.assertEqual(response.status_code, 200)
        self.assertIn("event: message_stop", body)
        self.assertNotIn("rate_limited", body)
        self.assertEqual(record["status_code"], 200)
        self.assertEqual(record["upstream_rate_limit_retry"], {
            "retries": 1, "waited_seconds": 7.0, "stopped_by": None, "retry_after_seconds": 7.0,
        })

    def test_final_error_is_passed_through_with_its_retry_hint(self):
        headers = {"Content-Type": "application/json", "Retry-After": "7", "x-ratelimit-remaining-requests": "0",
                   "x-request-id": "abc"}
        response, body, record = self.send(rate_limited(headers), rate_limited(headers), rate_limited(headers))

        self.assertEqual(response.status_code, 429)
        self.assertEqual(json.loads(body), RATE_LIMITED)
        self.assertEqual(response.headers["Retry-After"], "7")
        self.assertEqual(self.clock.sleeps, [7.0, 10.0])
        self.assertEqual(record["status_code"], 429)
        self.assertEqual(record["upstream_rate_limit_retry"]["stopped_by"], "max_retries")
        self.assertEqual(record["upstream_rate_limit_headers"],
                         {"retry-after": "7", "x-ratelimit-remaining-requests": "0"})

    def test_unmatched_errors_keep_their_hint_headers_without_a_retry_record(self):
        error = FakeResponse(status_code=503, payload={"error": {"message": "busy"}},
                             headers={"Content-Type": "application/json", "retry-after-ms": "2500"})
        response, _, record = self.send(error)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after-ms"], "2500")
        self.assertNotIn("Retry-After", response.headers)
        self.assertEqual(self.clock.sleeps, [])
        self.assertNotIn("upstream_rate_limit_retry", record)
        self.assertEqual(record["upstream_rate_limit_headers"], {"retry-after-ms": "2500"})


@unittest.skipUnless(shutil.which("node"), "Node.js is required for dashboard UI checks")
class RateLimitRetryRequestDetailTest(unittest.TestCase):
    def test_overview_formats_the_retry_record(self):
        with create_app().test_client() as client:
            html = client.get("/requests").get_data(as_text=True)
        script = html.rsplit("<script>", 1)[-1].split("</script>", 1)[0]
        checked = subprocess.run(["node", "--check"], input=script, text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("formatRateLimitRetry(data.upstream_rate_limit_retry)", script)

        function = re.search(r"function formatRateLimitRetry\(retry\) \{[\s\S]*?\n        \}", script).group(0)
        cases = [
            {"retries": 1, "waited_seconds": 5.0, "stopped_by": None, "retry_after_seconds": None},
            {"retries": 8, "waited_seconds": 190.3, "stopped_by": "max_total_wait", "retry_after_seconds": 30},
            {"retries": 0, "waited_seconds": 0, "stopped_by": "max_total_wait", "retry_after_seconds": 300.0},
        ]
        program = f"{function}\nconsole.log(JSON.stringify({json.dumps(cases)}.map(formatRateLimitRetry)));"
        result = subprocess.run(["node", "-e", program], text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [
            "1 retry, waited 5s",
            "8 retries, waited 190.3s, gave up (max_total_wait), upstream Retry-After 30s",
            "0 retries, waited 0s, gave up (max_total_wait), upstream Retry-After 300s",
        ])


if __name__ == "__main__":
    unittest.main()
