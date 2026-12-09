"""Base handler for an LLM path (both non-streaming and streaming).

A path handler knows one (client protocol x upstream protocol) route and owns
its full lifecycle:

1. ``prepare_upstream(ctx)``  -- build the upstream request payload, headers,
   URL / send callable.
2. ``send(ctx, req)``         -- send upstream with connection retries
   (through ``copilot.upstream.post_with_retries``).
3. ``recover(ctx, req, resp)``-- optional path-specific retry with a modified
   request (e.g. web-search fallback, orphaned tool_result cleanup,
   encrypted-content removal). Returns a new prepared request, or ``None`` to
   stop recovering.
4. ``handle_stream`` / ``handle_non_stream`` -- translate or forward the
   upstream response back to the client and record it in the cache.

The base class controls only the sequence above; no protocol switches live here."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import requests
from flask import jsonify

from ...copilot import upstream
from ...state import state
from ...storage.cache import cache
from ...storage.diagnostics import log_connection_retry


@dataclass
class RequestContext:
    """Common per-request metadata handed from a Flask route to a path handler."""

    request_id: str
    start_time: float
    original_model: str
    translated_model: str
    payload: Dict[str, Any]
    original_request_body: Any
    request_headers: Dict[str, str]
    client_ip: Optional[str] = None
    user_id: str = "anonymous"
    original_request_raw: Optional[bytes] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedRequest:
    """Upstream HTTP request assembled by a path handler."""

    body_for_cache: Any
    request_size: int
    send: Callable[[bool], requests.Response]  # takes ``stream`` flag
    headers: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


class PathHandler:
    """Base class for one LLM path (client protocol x upstream protocol)."""

    endpoint: str = ""
    retry_endpoint: str = ""
    log_prefix: str = "[LLM]"
    max_recovery_attempts: int = 1

    def handle(self, ctx: RequestContext) -> Any:
        """Run the path end-to-end and return a Flask Response."""
        if self.is_streaming(ctx):
            return self.handle_stream(ctx)
        return self.handle_non_stream(ctx)

    def is_streaming(self, ctx: RequestContext) -> bool:
        return bool(ctx.payload.get("stream"))

    # ------------------------------------------------------------- overridables

    def prepare_upstream(self, ctx: RequestContext) -> PreparedRequest:
        raise NotImplementedError

    def recover(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
        attempt: int,
    ) -> Optional[PreparedRequest]:
        """Return a replacement :class:`PreparedRequest` to retry, or ``None``."""
        return None

    def handle_stream(self, ctx: RequestContext) -> Any:
        raise NotImplementedError

    def format_success(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Return ``(flask_response, cache_kwargs)`` for a 2xx non-streaming response."""
        raise NotImplementedError

    def format_upstream_error(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        response: requests.Response,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Return ``(flask_response, cache_kwargs)`` for a non-2xx upstream response."""
        raise NotImplementedError

    def format_transport_error(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        error: Exception,
        attempts: int,
    ) -> Any:
        """Return a Flask response when all connection retries fail."""
        return (
            jsonify({
                "error": (
                    f"Upstream connection error after {attempts} attempts: "
                    f"{type(error).__name__}"
                )
            }),
            504,
        )

    def sleep_fn(self) -> Callable[[float], None]:
        return time.sleep

    def retry_logger(self) -> Callable[..., None]:
        return log_connection_retry

    # ---------------------------------------------------------- shared sequence

    def send_with_retries(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        *,
        stream: bool,
    ) -> Tuple[Optional[requests.Response], Optional[Exception], int]:
        retries = max(0, state.max_connection_retries)
        response, err = upstream.post_with_retries(
            lambda: prepared.send(stream),
            request_id=ctx.request_id,
            endpoint=self.retry_endpoint or self.endpoint,
            log_prefix=self.log_prefix,
            max_retries=retries,
            sleep_fn=self.sleep_fn(),
            retry_logger=self.retry_logger(),
        )
        return response, err, retries + 1

    def handle_non_stream(self, ctx: RequestContext) -> Any:
        prepared = self.prepare_upstream(ctx)
        response: Optional[requests.Response] = None
        for recovery_attempt in range(self.max_recovery_attempts + 1):
            response, err, attempts = self.send_with_retries(ctx, prepared, stream=False)
            if err is not None:
                return self.format_transport_error(ctx, prepared, err, attempts)

            assert response is not None
            if response.ok:
                flask_resp, extra = self.format_success(ctx, prepared, response)
                self._record(ctx, prepared, response.status_code, extra)
                return flask_resp

            if recovery_attempt < self.max_recovery_attempts:
                next_req = self.recover(ctx, prepared, response, recovery_attempt)
                if next_req is not None:
                    prepared = next_req
                    continue

            flask_resp, extra = self.format_upstream_error(ctx, prepared, response)
            self._record(ctx, prepared, response.status_code, extra)
            return flask_resp

        raise AssertionError("unreachable")  # pragma: no cover

    def _record(
        self,
        ctx: RequestContext,
        prepared: PreparedRequest,
        status_code: int,
        fields: Dict[str, Any],
    ) -> None:
        if fields.pop("_skip_cache", False):
            return
        record = build_record(
            request_headers=ctx.request_headers,
            client_ip=ctx.client_ip,
            original_request_body=ctx.original_request_body,
            request_body=prepared.body_for_cache,
            model=ctx.original_model,
            translated_model=ctx.translated_model,
            endpoint=self.endpoint,
            request_size=prepared.request_size,
            user_id=ctx.user_id,
            status_code=status_code,
            start_time=ctx.start_time,
            **fields,
        )
        cache.add_request(ctx.request_id, record)


def build_record(
    *,
    request_headers: Optional[Dict],
    client_ip: Optional[str],
    original_request_body: Any,
    request_body: Any,
    model: str,
    translated_model: str,
    endpoint: str,
    request_size: int,
    user_id: str = "anonymous",
    response_body: Any = None,
    status_code: Optional[int] = None,
    response_size: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    duration: Optional[float] = None,
    start_time: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the standard dict expected by ``cache.add_request`` / ``start_request``."""
    rec: Dict[str, Any] = {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": request_body,
        "model": model,
        "translated_model": translated_model if translated_model != model else None,
        "endpoint": endpoint,
        "request_size": request_size,
        "user_id": user_id,
    }
    if status_code is not None:
        rec["status_code"] = status_code
        rec["response_body"] = response_body
        rec["response_size"] = response_size
        rec["input_tokens"] = input_tokens
        rec["output_tokens"] = output_tokens
        if cache_creation_input_tokens:
            rec["cache_creation_input_tokens"] = cache_creation_input_tokens
        if cache_read_input_tokens:
            rec["cache_read_input_tokens"] = cache_read_input_tokens
        if duration is None and start_time is not None:
            duration = round(time.time() - start_time, 2)
        if duration is not None:
            rec["duration"] = duration
    elif start_time is not None:
        rec["started_at"] = start_time
    if extra:
        rec.update(extra)
    return rec
