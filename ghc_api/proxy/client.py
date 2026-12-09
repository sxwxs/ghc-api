"""HTTP client runtime for isolated configured upstream proxies."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import requests

from ..analytics.counters import counters
from .affinity import ProxyAffinityStore, affinity_key
from .auth import ProxyAuthError, ProxyAuthProvider
from .config import (
    ProxyApiConfig,
    ProxyModelApiConfig,
    ProxyModelConfig,
    ProxyProfileConfig,
    ProxyRateLimitRetryConfig,
    ProxyRegistry,
)


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ProxyRequestError(RuntimeError):
    """Raised before an upstream HTTP response can be returned."""


@dataclass
class ProxyUpstreamResult:
    response: requests.Response
    payload: dict
    # Request-log sidecar, set only when a rate_limit_retry rule matched.
    rate_limit_retry: Optional[Dict[str, Any]] = None


# Upstream response headers that tell a client when it may retry.
RETRY_HINT_HEADERS = ("retry-after", "retry-after-ms")

# Dashboard "Proxy Activity" counters, so retries are never silent.
COUNTER_RETRY = "proxy.rate_limit_retry"
COUNTER_RETRY_SUCCEEDED = "proxy.rate_limit_retry_succeeded"
COUNTER_RETRY_GAVE_UP = "proxy.rate_limit_retry_gave_up"
# A gauge: requests between their first matched error and their final response.
COUNTER_RETRY_WAITING = "proxy.rate_limit_retry_waiting"


def rate_limit_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    """The upstream's rate-limit and retry-hint response headers, lower-cased."""
    return {
        name.lower(): value
        for name, value in headers.items()
        if "ratelimit" in name.lower() or name.lower() in (*RETRY_HINT_HEADERS, "x-should-retry")
    }


def retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
    """Seconds requested by ``retry-after-ms`` or ``Retry-After``; None if absent or invalid."""
    values = {name.lower(): value.strip() for name, value in headers.items()}
    if "retry-after-ms" in values:
        try:
            milliseconds = float(values["retry-after-ms"])
        except ValueError:
            milliseconds = math.nan
        if math.isfinite(milliseconds) and milliseconds >= 0:
            return milliseconds / 1000
    raw = values.get("retry-after")
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def matches_rate_limit_rule(rule: ProxyRateLimitRetryConfig, response: requests.Response) -> bool:
    """Whether ``response`` is exactly the error ``rule`` describes.

    The status must be equal and every configured JSON path must hold a value
    of the same type and value. Anything else, including a body that is not
    JSON, does not match.
    """
    if response.status_code != rule.status_code:
        return False
    try:
        # requests keeps the bytes, so the route can still read the body.
        body = json.loads(response.content)
    except (ValueError, requests.exceptions.RequestException):
        return False
    for path, expected in rule.body_match:
        value = body
        for segment in path:
            if not isinstance(value, dict) or segment not in value:
                return False
            value = value[segment]
        if type(value) is not type(expected) or value != expected:
            return False
    return True


def rate_limit_backoff_seconds(
    rule: ProxyRateLimitRetryConfig, retry_index: int, random_fn: Callable[[], float]
) -> float:
    """Exponential backoff with jitter in [50%, 100%] so parallel sessions spread out."""
    base = min(rule.max_delay_seconds, rule.initial_delay_seconds * 2 ** min(retry_index, 32))
    return base * (0.5 + 0.5 * random_fn())


def _resolve_header_value(value: str) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        env_value = os.environ.get(name)
        if env_value is None:
            raise ProxyRequestError(f"Required environment variable '{name}' is not set")
        return env_value

    return _ENV_PATTERN.sub(replace, value)


def _merge_headers(*header_sets: Dict[str, str], overridden_names: Optional[set] = None) -> Dict[str, str]:
    merged: Dict[str, str] = {"Content-Type": "application/json"}
    for headers in header_sets:
        for name, value in headers.items():
            # A runtime value replaces this header entirely; do not resolve an
            # unused environment placeholder that could fail the request.
            if overridden_names and name.lower() in overridden_names:
                continue
            # A later level replaces an earlier one whatever its spelling.
            _set_header(merged, name, _resolve_header_value(value))
    return merged


def _set_header(headers: Dict[str, str], name: str, value: str) -> None:
    """Set `name` to `value`, dropping any differently-cased duplicate."""
    for existing in list(headers):
        if existing != name and existing.lower() == name.lower():
            del headers[existing]
    headers[name] = value


def _beta_tokens(*values: str) -> list:
    """Comma-separated anthropic-beta values as one ordered, de-duplicated token list."""
    tokens = []
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def transform_payload(
    payload: dict,
    api: ProxyApiConfig,
    model: ProxyModelConfig,
    model_api: ProxyModelApiConfig,
) -> dict:
    upstream_payload = copy.deepcopy(payload)
    if api.request_model == "omit":
        upstream_payload.pop("model", None)
    elif api.request_model == "upstream":
        upstream_payload["model"] = model_api.upstream_model
    else:
        upstream_payload["model"] = model.id
    return upstream_payload


class ProxyRuntime:
    def __init__(
        self,
        registry: Optional[ProxyRegistry] = None,
        affinity_store: Optional[ProxyAffinityStore] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.registry = registry or ProxyRegistry()
        self.affinity_store = affinity_store or ProxyAffinityStore()
        self._sleep = sleep
        self._clock = clock
        self._random = random_fn
        self._auth_lock = threading.Lock()
        self._auth_providers: Dict[str, Tuple[Tuple, ProxyAuthProvider]] = {}

    def _auth_provider(self, profile: ProxyProfileConfig) -> ProxyAuthProvider:
        fingerprint = profile.auth.fingerprint()
        with self._auth_lock:
            current = self._auth_providers.get(profile.name)
            if current is None or current[0] != fingerprint:
                current = (fingerprint, ProxyAuthProvider(profile.auth))
                self._auth_providers[profile.name] = current
            return current[1]

    def _build_headers(
        self,
        profile: ProxyProfileConfig,
        api: ProxyApiConfig,
        model: ProxyModelConfig,
        model_api: ProxyModelApiConfig,
        auth_provider: ProxyAuthProvider,
        affinity_token: Optional[str],
        dynamic_headers: Dict[str, str],
        client_anthropic_betas: Tuple[str, ...] = (),
    ) -> Dict[str, str]:
        token = auth_provider.get_token()
        overridden_names = {name.lower() for name in dynamic_headers}
        if token:
            overridden_names.add(profile.auth.header.lower())
        headers = _merge_headers(
            profile.headers, api.headers, model.headers, model_api.headers,
            overridden_names=overridden_names,
        )
        if client_anthropic_betas:
            # Configured tokens stay first; the client's are added, not substituted.
            configured = next((value for name, value in headers.items() if name.lower() == "anthropic-beta"), "")
            betas = _beta_tokens(configured, *client_anthropic_betas)
            if betas:
                _set_header(headers, "anthropic-beta", ",".join(betas))
        for name, value in dynamic_headers.items():
            # Dynamic values win even when a static header uses different casing.
            _set_header(headers, name, value)
        if profile.affinity.enabled and affinity_token:
            # Affinity takes precedence over dynamic bindings.
            _set_header(headers, profile.affinity.request_header, affinity_token)
        if token:
            # Credentials always win, including over routing headers.
            value = token if profile.auth.type == "header_command" else f"Bearer {token}"
            _set_header(headers, profile.auth.header, value)
        return headers

    def _capture_affinity(
        self,
        profile: ProxyProfileConfig,
        key: Optional[str],
        response: requests.Response,
    ) -> None:
        if not profile.affinity.enabled or key is None:
            return
        token = response.headers.get(profile.affinity.response_header)
        if token:
            self.affinity_store.set(key, token, profile.affinity.persist)

    def _post_with_retries(
        self,
        profile: ProxyProfileConfig,
        api: ProxyApiConfig,
        model: ProxyModelConfig,
        model_api: ProxyModelApiConfig,
        payload: dict,
        stream: bool,
        affinity_key_value: Optional[str],
        initial_affinity_token: Optional[str],
        dynamic_headers: Dict[str, str],
        client_anthropic_betas: Tuple[str, ...] = (),
    ) -> requests.Response:
        auth_provider = self._auth_provider(profile)
        connection_attempt = 0
        auth_retry_attempted = False
        affinity_token = initial_affinity_token

        while True:
            if profile.affinity.enabled and affinity_key_value is not None:
                affinity_token = self.affinity_store.get(affinity_key_value) or affinity_token
            headers = self._build_headers(
                profile, api, model, model_api, auth_provider, affinity_token, dynamic_headers,
                client_anthropic_betas,
            )
            try:
                response = requests.post(
                    api.upstream_url,
                    headers=headers,
                    json=payload,
                    stream=stream,
                    timeout=api.timeout_seconds,
                )
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                if connection_attempt >= api.max_connection_retries:
                    raise ProxyRequestError(
                        f"Configured upstream connection failed after {connection_attempt + 1} attempt(s): "
                        f"{type(exc).__name__}"
                    ) from exc
                time.sleep(min(2 ** connection_attempt, 8))
                connection_attempt += 1
                continue

            self._capture_affinity(profile, affinity_key_value, response)

            if (
                response.status_code == 401
                and profile.auth.type in ("bearer_command", "header_command")
                and not auth_retry_attempted
            ):
                auth_retry_attempted = True
                auth_provider.invalidate()
                response.close()
                continue

            return response

    def post(
        self,
        profile: ProxyProfileConfig,
        api: ProxyApiConfig,
        model: ProxyModelConfig,
        model_api: ProxyModelApiConfig,
        payload: dict,
        stream: bool,
        dynamic_headers: Optional[Dict[str, str]] = None,
        client_anthropic_betas: Tuple[str, ...] = (),
        request_id: str = "",
    ) -> ProxyUpstreamResult:
        """Send the request and return the upstream response.

        The route has not answered the client yet, so a response matching the
        API's ``rate_limit_retry`` rule can be retried here without the client
        ever seeing it. Errors inside a successful stream are never retried.
        """
        upstream_payload = transform_payload(payload, api, model, model_api)
        rule = api.rate_limit_retry
        started = self._clock()
        retries = 0
        waited = 0.0
        retry_after: Optional[float] = None
        label = f"[Configured Proxy] Request {request_id} ({profile.name}/{api.name})"

        def result(response: requests.Response, stopped_by: Optional[str] = None) -> ProxyUpstreamResult:
            record = None
            if stopped_by:
                counters.incr(COUNTER_RETRY_GAVE_UP)
            elif retries and 200 <= response.status_code < 300:
                counters.incr(COUNTER_RETRY_SUCCEEDED)
            if retries or stopped_by:
                record = {
                    "retries": retries,
                    "waited_seconds": round(waited, 1),
                    "stopped_by": stopped_by,
                    # From the last matched response: shows whether the upstream sends one.
                    "retry_after_seconds": retry_after,
                }
            return ProxyUpstreamResult(response=response, payload=upstream_payload, rate_limit_retry=record)

        waiting = False
        try:
            while True:
                response = self._post_once(
                    profile, api, model, model_api, upstream_payload, stream,
                    dynamic_headers or {}, client_anthropic_betas,
                )
                if rule is None or not matches_rate_limit_rule(rule, response):
                    return result(response)

                retry_after = retry_after_seconds(response.headers)
                stopped_by: Optional[str] = None
                delay = 0.0
                if retries >= rule.max_retries:
                    stopped_by = "max_retries"
                else:
                    delay = rate_limit_backoff_seconds(rule, retries, self._random)
                    if rule.honor_retry_after and retry_after is not None:
                        delay = max(delay, retry_after)
                    if self._clock() - started + delay > rule.max_total_wait_seconds:
                        stopped_by = "max_total_wait"
                hint = "none" if retry_after is None else f"{retry_after:g}s"
                if stopped_by is not None:
                    print(
                        f"{label}: upstream {response.status_code} matched rate_limit_retry; giving up after "
                        f"{retries} retr{'y' if retries == 1 else 'ies'} and {waited:.0f}s "
                        f"(stopped by {stopped_by}, Retry-After: {hint})"
                    )
                    return result(response, stopped_by)

                print(
                    f"{label}: upstream {response.status_code} matched rate_limit_retry; retry "
                    f"{retries + 1}/{rule.max_retries} in {delay:.1f}s (Retry-After: {hint}, "
                    f"waited {waited:.0f}s of {rule.max_total_wait_seconds:g}s)"
                )
                if not waiting:
                    waiting = True
                    counters.incr(COUNTER_RETRY_WAITING)
                counters.incr(COUNTER_RETRY)
                response.close()
                self._sleep(delay)
                waited += delay
                retries += 1
        finally:
            if waiting:
                counters.incr(COUNTER_RETRY_WAITING, -1)

    def _post_once(
        self,
        profile: ProxyProfileConfig,
        api: ProxyApiConfig,
        model: ProxyModelConfig,
        model_api: ProxyModelApiConfig,
        upstream_payload: dict,
        stream: bool,
        dynamic_headers: Dict[str, str],
        client_anthropic_betas: Tuple[str, ...],
    ) -> requests.Response:
        """One upstream request, including connection and 401 retries."""
        key: Optional[str] = None
        affinity_token: Optional[str] = None

        if profile.affinity.enabled:
            key = affinity_key(profile, api, model, model_api)
            affinity_token = self.affinity_store.get(key)

        try:
            if key is not None and affinity_token is None:
                discovery_lock = self.affinity_store.discovery_lock(key)
                with discovery_lock:
                    affinity_token = self.affinity_store.get(key)
                    return self._post_with_retries(
                        profile,
                        api,
                        model,
                        model_api,
                        upstream_payload,
                        stream,
                        key,
                        affinity_token,
                        dynamic_headers,
                        client_anthropic_betas,
                    )
            return self._post_with_retries(
                profile,
                api,
                model,
                model_api,
                upstream_payload,
                stream,
                key,
                affinity_token,
                dynamic_headers,
                client_anthropic_betas,
            )
        except ProxyAuthError as exc:
            raise ProxyRequestError(str(exc)) from exc
