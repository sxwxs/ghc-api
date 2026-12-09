"""Expose GitHub Copilot's native web_search through the existing gateway."""

import ipaddress
import re
import threading
from urllib.parse import urlsplit

import requests
from flask import Blueprint, Response, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from ..copilot.upstream import get_copilot_base_url
from ..state import state


copilot_search_bp = Blueprint("copilot_search", __name__)
MCP_PATH = "/v1/copilot/mcp"
MAX_BODY_BYTES = 128 * 1024
_active_requests = threading.BoundedSemaphore(4)
_forward_request_headers = frozenset({"accept", "content-type", "last-event-id"})
_forward_response_headers = frozenset({
    "content-type", "mcp-session-id", "mcp-protocol-version", "retry-after",
    "cache-control", "x-accel-buffering",
})


def _authority(value):
    """Parse a Host authority without DNS lookups, wildcards or URL parts."""
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        return None
    try:
        parsed = urlsplit("//" + value)
        if (parsed.netloc != value or parsed.path or parsed.query or parsed.fragment
                or parsed.username is not None or parsed.password is not None
                or not parsed.hostname or value.endswith(":")):
            return None
        host, port = parsed.hostname.lower(), parsed.port
        if port == 0:
            return None
        if value.startswith("["):
            host = str(ipaddress.IPv6Address(host))
        elif not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host) or any(
                not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
                for label in host.split(".")) or len(host) > 253:
            return None
        return host, port
    except ValueError:
        return None


def _origin(value):
    """Return a canonical browser origin, without accepting paths or wildcards."""
    if not isinstance(value, str) or not value or any(c.isspace() for c in value) or "?" in value or "#" in value:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in ("http", "https") or parsed.path or parsed.query or parsed.fragment:
            return None
        authority = _authority(parsed.netloc)
        if not authority:
            return None
        host, port = authority
        return parsed.scheme, host, port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None


def apply_copilot_mcp_config(config, target):
    """Validate configured allowlists before making them effective."""
    values = {}
    for key, parse in (("copilot_mcp_allowed_hosts", _authority), ("copilot_mcp_allowed_origins", _origin)):
        if key not in config:
            continue
        entries = config[key]
        if not isinstance(entries, list) or any(parse(entry) is None for entry in entries):
            raise ValueError(f"{key} must be a list of valid, explicit {'hosts' if parse is _authority else 'origins'}")
        values[key] = list(entries)
    for key, value in values.items():
        setattr(target, key, value)


def _trusted_request():
    host = _authority(request.headers.get("Host"))
    allowed_hosts = (_authority(item) for item in state.copilot_mcp_allowed_hosts)
    if not host or not any(allowed and allowed[0] == host[0] and
                           (allowed[1] is None or allowed[1] == host[1]) for allowed in allowed_hosts):
        return False
    origin = request.headers.get("Origin")
    if origin is not None:
        parsed_origin = _origin(origin)
        if not parsed_origin or parsed_origin not in (_origin(item) for item in state.copilot_mcp_allowed_origins):
            return False
    elif request.headers.get("Sec-Fetch-Site", "").lower() in ("cross-site", "same-site"):
        # Browser navigations and subresource GETs may omit Origin. Native MCP
        # clients normally send neither Origin nor browser Fetch Metadata.
        return False
    return True


def _upstream_url():
    """Only send the server-held GitHub token to a GitHub Copilot host."""
    try:
        origin = urlsplit(get_copilot_base_url())
        host = origin.hostname or ""
        trusted = (re.fullmatch(r"api(?:\.[a-z0-9-]+)*\.githubcopilot\.com", host, re.I)
                   or re.fullmatch(r"copilot-api\.[a-z0-9-]+\.ghe\.com", host, re.I))
        if (origin.scheme != "https" or not trusted or origin.username or origin.password
                or origin.port not in (None, 443) or origin.path not in ("", "/")
                or origin.query or origin.fragment):
            return None
        return "https://" + host + "/mcp/readonly"
    except ValueError:
        return None


def _error(message, status):
    return jsonify({"error": {"message": message, "type": "copilot_web_search_error"}}), status


def check_copilot_mcp_upload_limit():
    # A terminated unknown-length stream can stop at the limit without raising.
    if not request.content_length and getattr(request.stream, "is_exhausted", False):
        raise RequestEntityTooLarge()


def _close_upstream(upstream):
    try:
        upstream.close()
    finally:
        _active_requests.release()


class _UpstreamBody:
    """Release the slot on completion, disconnect, or close before iteration."""

    def __init__(self, upstream):
        self._upstream = upstream
        self._lock = threading.Lock()

    def __iter__(self):
        try:
            if self._upstream is not None:
                yield from self._upstream.iter_content(chunk_size=64 * 1024)
        finally:
            self.close()

    def close(self):
        with self._lock:
            upstream, self._upstream = self._upstream, None
        if upstream is not None:
            _close_upstream(upstream)


@copilot_search_bp.route(MCP_PATH, methods=["GET", "POST", "DELETE"])
def copilot_search_mcp():
    """Forward MCP transport without exposing or accepting upstream credentials.

    GitHub decides the tool schema, search implementation and result format. We
    enable only web_search, pass MCP session headers through, and replace the
    caller's gateway authentication with the gateway's GitHub OAuth credential.
    """
    if not _trusted_request():
        return _error("Untrusted Host or Origin for Copilot web search.", 403)
    token = state.github_token
    if not isinstance(token, str) or not token or "\n" in token or "\r" in token:
        return _error("GitHub Copilot is not signed in on this gateway.", 503)
    upstream_url = _upstream_url()
    if not upstream_url:
        return _error("The configured Copilot endpoint cannot be used for web search.", 503)

    if not _active_requests.acquire(blocking=False):
        response, status = _error("Copilot web search is busy; try again shortly.", 503)
        response.headers["Retry-After"] = "1"
        return response, status

    headers = {"Authorization": "Bearer " + token, "X-MCP-Tools": "web_search", "X-MCP-Host": "ghc-api"}
    for name, value in request.headers.items():
        lowered = name.lower()
        if value and (lowered in _forward_request_headers or lowered.startswith("mcp-")):
            headers[name] = value

    try:
        data = request.get_data() if request.method == "POST" else None
        if request.method == "POST":
            check_copilot_mcp_upload_limit()
        upstream = requests.request(
            request.method, upstream_url, headers=headers,
            data=data,
            timeout=(15, 120), stream=True, allow_redirects=False,
        )
    except requests.RequestException:
        _active_requests.release()
        return _error("Could not connect to GitHub Copilot web search.", 502)
    except Exception:
        _active_requests.release()
        raise

    if upstream.status_code in (401, 403):
        _close_upstream(upstream)
        return _error("GitHub Copilot rejected the gateway's login or web search access.", 503)
    if 300 <= upstream.status_code < 400:
        _close_upstream(upstream)
        return _error("GitHub Copilot web search returned an unexpected redirect.", 502)

    # WSGI does not iterate bodies for HEAD or 204, so a generator's finally
    # would not run and its concurrency slot would otherwise be retained.
    if request.method == "HEAD" or upstream.status_code == 204:
        response_headers = {name: value for name, value in upstream.headers.items()
                            if name.lower() in _forward_response_headers}
        _close_upstream(upstream)
        return Response(status=upstream.status_code, headers=response_headers)

    response_headers = {name: value for name, value in upstream.headers.items()
                        if name.lower() in _forward_response_headers}
    response = Response(_UpstreamBody(upstream), status=upstream.status_code, headers=response_headers,
                        direct_passthrough=True)
    if upstream.headers.get("content-type", "").lower().startswith("text/event-stream"):
        response.headers["X-Accel-Buffering"] = "no"
        response.headers["Cache-Control"] = "no-cache"
    return response
