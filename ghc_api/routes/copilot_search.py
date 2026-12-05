"""Expose GitHub Copilot's native web_search through the existing gateway."""

import re
import threading
from urllib.parse import urlsplit

import requests
from flask import Blueprint, Response, jsonify, request, stream_with_context

from ..api_helpers import get_copilot_base_url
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


def _close_upstream(upstream):
    try:
        upstream.close()
    finally:
        _active_requests.release()


@copilot_search_bp.route(MCP_PATH, methods=["GET", "POST", "DELETE"])
def copilot_search_mcp():
    """Forward MCP transport without exposing or accepting upstream credentials.

    GitHub decides the tool schema, search implementation and result format. We
    enable only web_search, pass MCP session headers through, and replace the
    caller's gateway authentication with the gateway's GitHub OAuth credential.
    """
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
        upstream = requests.request(
            request.method, upstream_url, headers=headers,
            data=request.get_data() if request.method == "POST" else None,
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

    # WSGI must not iterate a body for 204, so a generator's finally would not
    # run and its concurrency slot would otherwise be retained indefinitely.
    if upstream.status_code == 204:
        response_headers = {name: value for name, value in upstream.headers.items()
                            if name.lower() in _forward_response_headers}
        _close_upstream(upstream)
        return Response(status=204, headers=response_headers)

    @stream_with_context
    def generate():
        try:
            yield from upstream.iter_content(chunk_size=64 * 1024)
        finally:
            _close_upstream(upstream)

    response_headers = {name: value for name, value in upstream.headers.items()
                        if name.lower() in _forward_response_headers}
    response = Response(generate(), status=upstream.status_code, headers=response_headers,
                        direct_passthrough=True)
    if upstream.headers.get("content-type", "").lower().startswith("text/event-stream"):
        response.headers["X-Accel-Buffering"] = "no"
        response.headers["Cache-Control"] = "no-cache"
    return response
