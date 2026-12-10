"""Who sent a request: client IP, authenticated user id, client session id,
and credential redaction for logs."""

from __future__ import annotations

from typing import Any, Dict, Optional


def get_client_ip(request) -> str:
    """Extract the client IP from a Flask request, honoring common proxy headers.

    X-Forwarded-For is preferred, but a second proxy layer can overwrite it with a
    loopback address (e.g. nginx using $remote_addr). When XFF is loopback, fall
    back to X-Real-IP, which carries the genuine client address in that setup.
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client = forwarded_for.split(",")[0].strip()
        if client and not client.startswith("127."):
            return client
    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        return real_ip.strip()
    return request.remote_addr or "unknown"


# Header names (lower-case) whose value is a credential and must never reach
# the request cache, the dashboard, an export or requests/*.jl.
# 'x-apikey' is the spelling the Microsoft Web Search v3 API uses: a client
# that points at /v3/search/web by "only changing the base URL" still sends
# its own key in that header, and this proxy must not write it down.
REDACTED_HEADERS = frozenset({
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "x-apikey",
    "api-key",
    "ocp-apim-subscription-key",
    "cookie",
    "set-cookie",
    "x-auth-token",
    "x-access-token",
    "x-github-token",
})


def is_credential_header_name(name: Any) -> bool:
    """True when a header's value must be treated as a credential.

    Single source of truth for 'this header carries a secret': used both by
    redact_auth_headers() before anything is persisted and by the configured
    proxy when validating which header names may be bound to client-supplied
    values."""
    if not isinstance(name, str):
        return False
    lower = name.lower().strip()
    return (
        lower in REDACTED_HEADERS
        or lower.endswith("-access-token")
        or lower.endswith("-auth-token")
        or lower.endswith("-api-key")
        or lower.endswith("-secret")
    )


def redact_auth_headers(headers: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of `headers` with auth values replaced by '***REDACTED***'.
    Used before persisting request headers to the cache, so the dashboard
    request-detail view can't expose other users' tokens."""
    if not isinstance(headers, dict):
        return headers
    redacted = dict(headers)
    for key in list(redacted.keys()):
        if is_credential_header_name(key):
            redacted[key] = "***REDACTED***"
    return redacted


def current_user_id() -> str:
    """User id set by the auth gate for this request; ``anonymous`` outside a request."""
    from flask import g

    return getattr(g, "user_id", "anonymous") or "anonymous"


def claude_code_session_id(
    request_headers: Optional[Dict[str, Any]],
    request_body: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Client session id: ``X-Claude-Code-Session-Id``, else Anthropic ``metadata.user_id``."""
    if isinstance(request_headers, dict):
        for key, value in request_headers.items():
            if str(key).lower() == "x-claude-code-session-id" and isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(request_body, dict):
        metadata = request_body.get("metadata")
        if isinstance(metadata, dict):
            user_id = metadata.get("user_id")
            if isinstance(user_id, str) and user_id.strip():
                return user_id.strip()
    return None
