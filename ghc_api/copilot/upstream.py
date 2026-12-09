"""Talking to GitHub Copilot: base URL, headers, token refresh, and the HTTP call.

``post`` is the only function the LLM paths use to reach Copilot, and the
place tests patch to stub it. Call everything here through the module
(``from ..copilot import upstream`` then ``upstream.post(...)``), not through
``from ..copilot.upstream import post``: a name imported directly is bound at
import time, and a test patch on this module would not reach it."""

import time
import uuid
from typing import Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from ..state import state
from ..storage.diagnostics import log_connection_retry, log_upstream_error


# API Configuration
GITHUB_API_BASE_URL = "https://api.github.com"


def post(url: str, **kwargs) -> requests.Response:
    """Send one HTTP POST upstream. Same signature as ``requests.post``."""
    return requests.post(url, **kwargs)


def post_with_retries(
    send: Callable[[], requests.Response],
    *,
    request_id: str,
    endpoint: str,
    log_prefix: str = "",
    max_retries: Optional[int] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    refresh_token: bool = True,
    retry_logger: Callable[..., None] = log_connection_retry,
) -> Tuple[Optional[requests.Response], Optional[Exception]]:
    """Call ``send()`` with exponential backoff on connection/read-timeout errors.

    Returns ``(response, None)`` on success or ``(None, last_error)`` once all
    attempts are exhausted.
    """
    retries = max(0, state.max_connection_retries if max_retries is None else max_retries)
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return send(), None
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
            last_error = exc
            retry_logger(request_id, endpoint, attempt, retries, exc)
            if refresh_token:
                ensure_copilot_token()
            if attempt < retries:
                if log_prefix:
                    print(
                        f"{log_prefix} Connection error (attempt {attempt + 1}/{retries + 1}) "
                        f"for request {request_id}: {type(exc).__name__}: {exc}"
                    )
                sleep_fn(min(2 ** attempt, 8))
            elif log_prefix:
                print(
                    f"{log_prefix} Connection error (final attempt) "
                    f"for request {request_id}: {type(exc).__name__}: {exc}"
                )
    return None, last_error


def get_copilot_base_url() -> str:
    """Get the Copilot API base URL based on account type or override."""
    if state.copilot_api_base_url:
        return state.copilot_api_base_url.rstrip("/")
    if state.account_type == "individual":
        return "https://api.githubcopilot.com"
    return f"https://api.{state.account_type}.githubcopilot.com"


def get_github_api_base_url() -> str:
    """Get the GitHub API base URL, allowing an explicit local override."""
    return (state.github_api_base_url or GITHUB_API_BASE_URL).rstrip("/")


def get_github_headers() -> Dict[str, str]:
    """Get headers for GitHub API requests"""
    return {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"token {state.github_token}",
        "Editor-Version": f"vscode/{state.vscode_version}",
        "Editor-Plugin-Version": state.editor_plugin_version,
        "User-Agent": state.user_agent,
        "X-GitHub-Api-Version": state.api_version,
        "X-VSCode-User-Agent-Library-Version": "electron-fetch",
    }


def get_copilot_headers(enable_vision: bool = False) -> Dict[str, str]:
    """Get headers for Copilot API requests"""
    headers = {
        "Authorization": f"Bearer {state.copilot_token}",
        "Content-Type": "application/json",
        "Copilot-Integration-Id": "vscode-chat",
        "Editor-Version": f"vscode/{state.vscode_version}",
        "Editor-Plugin-Version": state.editor_plugin_version,
        "User-Agent": state.user_agent,
        "OpenAI-Intent": "conversation-panel",
        "X-GitHub-Api-Version": state.api_version,
        "X-Request-Id": str(uuid.uuid4()),
        "X-VSCode-User-Agent-Library-Version": "electron-fetch",
    }
    if enable_vision:
        headers["Copilot-Vision-Request"] = "true"
    return headers


def refresh_copilot_token(force: bool = False) -> None:
    """Refresh the Copilot token from GitHub and record the latest outcome."""
    with state.token_lock:
        if not force and state.copilot_token and time.time() < state.token_expires_at - 60:
            return

        state.token_refresh_last_attempt_at = time.time()
        token_endpoint = f"{get_github_api_base_url()}/copilot_internal/v2/token"
        response = None
        print("Refreshing Copilot token...")
        try:
            response = requests.get(
                token_endpoint,
                headers=get_github_headers(),
                timeout=30,
            )
            if not response.ok:
                response_text = (response.text or "").strip()
                if len(response_text) > 500:
                    response_text = response_text[:500] + "... (response truncated)"
                detail = f" {response_text}" if response_text else ""
                raise RuntimeError(
                    f"Failed to get Copilot token: HTTP {response.status_code}.{detail}"
                )

            data = response.json()
            state.copilot_token = data["token"]
            state.token_expires_at = time.time() + data.get("refresh_in", 1800)
            state.token_refresh_last_succeeded = True
            state.token_refresh_last_success_at = time.time()
            state.token_refresh_last_error = None
            print("Copilot token refreshed successfully")
        except Exception as exc:
            state.token_refresh_last_succeeded = False
            state.token_refresh_last_error = str(exc)
            error_logged = log_upstream_error(
                operation="copilot_token_refresh",
                endpoint=token_endpoint,
                status_code=response.status_code if response is not None else None,
                response_body=response.text if response is not None else "",
                error=str(exc),
            )
            print("\nCopilot token refresh failed.")
            if error_logged:
                print("The upstream error response was written to error.log in the ghc-api config directory.")
            print("This may be caused by a temporary GitHub service issue; retrying later may resolve it.")
            print("If the problem persists, clear the locally saved GitHub token and sign in again:")
            print("  ghc-api --delete-github-token")
            print("  ghc-api --github-device-login")
            raise


def ensure_copilot_token() -> None:
    """Ensure we have a valid Copilot token"""
    if not state.copilot_token or time.time() >= state.token_expires_at - 60:
        refresh_copilot_token()


def resolve_ghe_endpoints(endpoint: str) -> Dict[str, str]:
    """Normalize a GHE tenant/web/API endpoint into all required origins.

    Accepts ``octocorp.ghe.com``, ``https://octocorp.ghe.com``,
    ``https://api.octocorp.ghe.com``, or
    ``https://copilot-api.octocorp.ghe.com``.
    """
    raw = (endpoint or "").strip()
    if not raw:
        raise ValueError("GHE endpoint is required")
    if "://" not in raw:
        raw = f"https://{raw}"

    parsed = urlsplit(raw)
    hostname = parsed.hostname or ""
    if parsed.scheme != "https":
        raise ValueError("GHE endpoint must use HTTPS")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("GHE endpoint contains unsupported URL components")
    if parsed.path not in ("", "/"):
        raise ValueError("GHE endpoint must not contain a path")
    if parsed.port not in (None, 443):
        raise ValueError("GHE endpoint only supports the default HTTPS port")

    if hostname.startswith("copilot-api."):
        tenant_hostname = hostname[len("copilot-api."):]
    elif hostname.startswith("api."):
        tenant_hostname = hostname[len("api."):]
    else:
        tenant_hostname = hostname

    if tenant_hostname == "ghe.com" or not tenant_hostname.endswith(".ghe.com"):
        raise ValueError("GHE endpoint must identify a tenant under *.ghe.com")

    return {
        "github_web_base_url": f"https://{tenant_hostname}",
        "github_api_base_url": f"https://api.{tenant_hostname}",
        "copilot_api_base_url": f"https://copilot-api.{tenant_hostname}",
    }


def get_github_web_base_url() -> str:
    """Derive the GitHub web/OAuth origin from the configured API base URL.

    GitHub.com uses ``api.github.com`` -> ``github.com``. GitHub Enterprise
    Cloud with data residency uses ``api.<tenant>.ghe.com`` ->
    ``<tenant>.ghe.com``. Arbitrary benchmark/private-gateway overrides remain
    valid for API traffic, but Device Flow is disabled when their OAuth origin
    cannot be derived safely.
    """
    api_base_url = get_github_api_base_url()
    parsed = urlsplit(api_base_url)
    hostname = parsed.hostname or ""

    if parsed.scheme != "https":
        raise ValueError(
            "GitHub Device Flow requires an HTTPS github_api_base_url "
            "for github.com or api.<tenant>.ghe.com"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("github_api_base_url contains unsupported URL components")
    if parsed.path not in ("", "/"):
        raise ValueError("github_api_base_url must not contain a path for GitHub Device Flow")

    if hostname == "api.github.com":
        web_hostname = "github.com"
    elif hostname.startswith("api.") and hostname.endswith(".ghe.com"):
        web_hostname = hostname[4:]
        if web_hostname == "ghe.com":
            raise ValueError("github_api_base_url must include a GHE tenant subdomain")
    else:
        raise ValueError(
            "Cannot derive the GitHub Device Flow host from github_api_base_url; "
            "expected https://api.github.com or https://api.<tenant>.ghe.com"
        )

    if parsed.port not in (None, 443):
        raise ValueError("GitHub Device Flow only supports the default HTTPS port")
    return urlunsplit(("https", web_hostname, "", "", ""))
