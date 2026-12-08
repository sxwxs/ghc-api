"""HTTP client runtime for isolated configured upstream proxies."""

from __future__ import annotations

import copy
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import requests

from .affinity import ProxyAffinityStore, affinity_key
from .auth import ProxyAuthError, ProxyAuthProvider
from .config import (
    ProxyApiConfig,
    ProxyModelApiConfig,
    ProxyModelConfig,
    ProxyProfileConfig,
    ProxyRegistry,
)


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ProxyRequestError(RuntimeError):
    """Raised before an upstream HTTP response can be returned."""


@dataclass
class ProxyUpstreamResult:
    response: requests.Response
    payload: dict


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
    ) -> None:
        self.registry = registry or ProxyRegistry()
        self.affinity_store = affinity_store or ProxyAffinityStore()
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
    ) -> ProxyUpstreamResult:
        upstream_payload = transform_payload(payload, api, model, model_api)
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
                    response = self._post_with_retries(
                        profile,
                        api,
                        model,
                        model_api,
                        upstream_payload,
                        stream,
                        key,
                        affinity_token,
                        dynamic_headers or {},
                        client_anthropic_betas,
                    )
            else:
                response = self._post_with_retries(
                    profile,
                    api,
                    model,
                    model_api,
                    upstream_payload,
                    stream,
                    key,
                    affinity_token,
                    dynamic_headers or {},
                    client_anthropic_betas,
                )
        except ProxyAuthError as exc:
            raise ProxyRequestError(str(exc)) from exc

        return ProxyUpstreamResult(response=response, payload=upstream_payload)
