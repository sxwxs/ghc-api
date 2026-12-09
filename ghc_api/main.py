#!/usr/bin/env python3
"""
GitHub Copilot API Proxy Server

A Flask application that replicates the functionality of the Node.js copilot-api project,
serving as a proxy server for GitHub Copilot API with caching and monitoring capabilities.
"""

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import threading
import traceback

import yaml

from . import __version__, settings
from .agent.config_sync import print_sync_diff_status
from .app import create_app, initialize_app
from .copilot.models import (
    chat_completions_model_support,
    model_mappings,
    print_available_models,
    print_model_mappings,
)
from .copilot.token_manager import (
    authenticate_github_device_flow,
    delete_github_token_file,
    save_github_token_to_file,
)
from .copilot.upstream import resolve_ghe_endpoints
from .search.anysearch import client as anysearch
from .search.webiq import client as webiq
from .settings import generate_config_file, get_config_dir, open_config_in_editor
from .state import state
from .storage.request_log import request_log


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def apply_anthropic_responses_config(config: dict) -> None:
    """Validate and apply the Responses-backed Messages settings."""
    for warning in settings.apply_anthropic_responses_settings(config, state):
        print(f"WARNING: {warning}")


def apply_upstream_config(config: dict) -> None:
    """Apply account and upstream endpoint settings to global state."""
    settings.apply_upstream_settings(config, state)


def update_top_level_config_values(config_path: str, updates: dict[str, str]) -> None:
    """Update selected top-level YAML scalar values while preserving comments."""
    lines = []
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

    found = set()
    patterns = {
        key: re.compile(rf"^{re.escape(key)}\s*:")
        for key in updates
    }
    for index, line in enumerate(lines):
        if line[:1].isspace():
            continue
        for key, pattern in patterns.items():
            if pattern.match(line):
                newline = "\n" if line.endswith("\n") else ""
                lines[index] = f"{key}: {json.dumps(updates[key])}{newline}"
                found.add(key)
                break

    remaining = {
        key: value for key, value in updates.items()
        if key not in found
    }
    if remaining:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        if lines and lines[-1].strip():
            lines.append("\n")
        for key, value in remaining.items():
            lines.append(f"{key}: {json.dumps(value)}\n")

    config_dir = os.path.dirname(config_path) or "."
    os.makedirs(config_dir, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(
        prefix=".config.", suffix=".yaml.tmp", dir=config_dir
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, config_path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def configure_ghe_endpoint(config_path: str, endpoint: str) -> dict[str, str]:
    """Resolve a GHE tenant and persist both upstream endpoint overrides."""
    resolved = resolve_ghe_endpoints(endpoint)
    updates = {
        "github_api_base_url": resolved["github_api_base_url"],
        "copilot_api_base_url": resolved["copilot_api_base_url"],
    }
    update_top_level_config_values(config_path, updates)
    return resolved


def main():
    """Main entry point for the application"""
    parser = argparse.ArgumentParser(description='GitHub Copilot API Proxy')
    parser.add_argument('-p', '--port', type=int, help='Port to listen on')
    parser.add_argument('-a', '--address', type=str, help='Address to listen on')
    parser.add_argument('-c', '--config', action='store_true', help='Generate a YAML config file')
    parser.add_argument(
        '--ghe-endpoint', metavar='HOST',
        help='Configure GitHub Enterprise Cloud data-residency endpoints and exit',
    )
    token_actions = parser.add_mutually_exclusive_group()
    token_actions.add_argument(
        '--delete-github-token', action='store_true',
        help='Delete the locally saved GitHub token file and exit',
    )
    token_actions.add_argument(
        '--github-device-login', action='store_true',
        help='Run GitHub Device Flow, replace the locally saved token, and exit',
    )
    parser.add_argument('--enable-auth', dest='enable_auth', action='store_true', default=None,
                        help='Require an approved user token on LLM API endpoints (overrides config)')
    parser.add_argument('--no-enable-auth', dest='enable_auth', action='store_false',
                        help='Disable user-token auth even if enabled in config')
    parser.add_argument('-v', '--version', action='version', version=f'ghc-api {__version__}')

    args = parser.parse_args()

    if args.config:
        open_config_in_editor(generate_config_file())
        return
    if args.delete_github_token:
        delete_github_token_file()
        return

    config_dir = get_config_dir()
    config_path = os.path.join(config_dir, "config.yaml")

    if args.ghe_endpoint:
        try:
            resolved = configure_ghe_endpoint(config_path, args.ghe_endpoint)
        except Exception as exc:
            print(f"Failed to configure GHE endpoint: {exc}")
            return
        print(f"Configured GHE endpoints in {config_path}:")
        print(f"  GitHub OAuth: {resolved['github_web_base_url']}")
        print(f"  GitHub API:   {resolved['github_api_base_url']}")
        print(f"  Copilot API:  {resolved['copilot_api_base_url']}")
        print("Restart ghc-api to use the new endpoints.")
        print("Run 'ghc-api --github-device-login' if this tenant requires a new token.")
        return

    if args.github_device_login:
        if os.path.exists(config_path):
            try:
                apply_upstream_config(load_config(config_path))
            except Exception as exc:
                print(f"Failed to load upstream settings from {config_path}: {exc}")
                return
        token = authenticate_github_device_flow()
        if token:
            save_github_token_to_file(token)
        else:
            print("GitHub Device Flow login failed; the existing token file was not changed.")
        return

    # Load config from file if it exists
    if not os.path.exists(config_path):
        print(f"No config file found at {config_path}, will generate one.")
        open_config_in_editor(generate_config_file())

    try:
        config = load_config(config_path)
        loaded = settings.load_into_state(
            config,
            state,
            apply_upstream=apply_upstream_config,
            mappings_target=model_mappings,
            endpoint_support_target=chat_completions_model_support,
        )
        host = loaded.host
        port = loaded.port
        debug = loaded.debug

        for warning in loaded.warnings:
            if warning.startswith("DEPRECATED:"):
                _print_banner(warning)
            else:
                print(f"WARNING: {warning}")

        from .storage.cache import cache as _request_cache
        _request_cache.max_entries = state.cache_max_entries

        from .analytics.live_stats import perf_stats as _perf_stats
        _perf_stats.set_capacity(state.perf_sample_capacity)

        print(f"Loaded configuration from: {config_path}")

    except Exception as e:
        # Do not start with a half-applied config: some settings (enable_auth,
        # model_mappings, port) would silently differ from what the file asks for,
        # which is worse than not starting at all. Also ensure a caller that catches
        # SystemExit cannot use a partially applied Anthropic compatibility policy.
        state.anthropic_responses_compat_enabled = False
        print(f"Error loading config file ({config_path}): {e!r}", file=sys.stderr)
        traceback.print_exc()
        print(
            "Configuration was not applied; refusing to start with a partially "
            "loaded configuration.\n"
            f"Fix {config_path}, or move it aside and run 'ghc-api --config' to "
            "regenerate a default one.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    # Command line args override config file
    if args.address is not None:
        print(f"Overriding host to: {args.address} (was {host})")
        host = args.address
    if args.port is not None:
        print(f"Overriding port to: {args.port} (was {port})")
        port = args.port
    if args.enable_auth is not None:
        print(f"Overriding enable_auth to: {args.enable_auth} (was {state.enable_auth})")
        state.enable_auth = args.enable_auth

    if state.enable_auth:
        print("\n" + "=" * 60)
        print("[Auth] enable_auth=True — LLM API endpoints require an approved")
        print("       user token from the registry (users.json).")
        print("")
        print("       WARNING: dashboard pages (/, /requests, /code-agent-manager)")
        print("       and admin APIs (/api/users/*, /api/runtime-config, /api/config-manager/*)")
        print("       are NOT auth-protected by ghc-api itself. In production, put")
        print("       a reverse proxy (e.g. nginx basic-auth) in front to gate them.")
        print("       See docs/deployment.md for a sample nginx config.")
        print("")
        print("       For local-only use, bind to 127.0.0.1: ghc-api --enable-auth -a 127.0.0.1")
        print("=" * 60 + "\n")

    # Create the Flask app
    app = create_app()

    # Check config sync diff status on startup.
    print_sync_diff_status()

    # Initialize the app context
    with app.app_context():
        initialize_app()

    # Retention now comes from config.yaml, so this process may expire request
    # logs (moved to requests/.trash/ first). Then refill the request list from
    # disk in the background so a large log never delays startup.
    request_log.cleanup_enabled = True
    request_log.cleanup_if_new_day()
    threading.Thread(target=_restore_recent_requests, name="restore-requests", daemon=True).start()

    # Print available models after initialization
    print_available_models()

    # Print model mappings at startup
    print_model_mappings()

    print(f"Starting GitHub Copilot API Proxy on {host}:{port}")
    print(f"Dashboard: http://{host}:{port}/")
    print(f"Live throughput: http://{host}:{port}/live")
    print(f"OpenAI API: http://{host}:{port}/v1/chat/completions")
    print(f"Responses API: http://{host}:{port}/v1/responses")
    print(f"Embeddings API: http://{host}:{port}/v1/embeddings")
    print(f"System One decision API: http://{host}:{port}/v1/systemone")
    print(f"OpenAI Decisions API: http://{host}:{port}/v1/decisions")
    print(f"Images API: http://{host}:{port}/v1/images/generations, /v1/images/edits")
    print(f"Anthropic API: http://{host}:{port}/v1/messages")
    print(f"Copilot web search MCP: http://{host}:{port}/v1/copilot/mcp")
    if webiq.is_configured(state):
        print(f"Web IQ v3 REST APIs: http://{host}:{port}/v3/")
        print(f"Web IQ MCP server: http://{host}:{port}/v3/mcp")
    if anysearch.is_configured(state):
        for path in anysearch.API_PATHS:
            print(f"AnySearch API: http://{host}:{port}{path}")

    serve_app(app, host=host, port=port, debug=debug)


def _print_banner(message: str) -> None:
    print("\n" + "=" * 60)
    print(f"WARNING: {message}")
    print("=" * 60 + "\n")


def _restore_recent_requests() -> None:
    from .storage.cache import cache as request_cache
    try:
        restored = request_cache.restore(request_log.recent_entries(request_cache.max_entries))
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Request Log] Could not restore recent requests: {exc}")
        return
    if restored:
        print(f"[Request Log] Restored {restored} recent request(s) from disk")


def serve_app(app, host: str, port: int, debug: bool = False) -> None:
    """Serve the app with a WSGI server that supports HTTP/1.1 keep-alive.

    The Werkzeug development server is deliberately not used for normal runs.
    It speaks HTTP/1.0, so every response carries ``Connection: close`` and the
    connection is torn down after each request. A request that a client writes
    onto a connection the server is concurrently closing is silently dropped:
    no response, no reset, the client just waits. Browsers hit that race
    constantly on the chat page, where an SSE round ends and the next request
    (for example a webiq_search tool call) goes out immediately, and the
    request then hangs for minutes.

    waitress speaks HTTP/1.1 with real keep-alive and chunked transfer
    encoding, which removes the race and still streams SSE incrementally.

    Note that SSE responses must not set hop-by-hop headers such as
    ``Connection``; PEP 3333 forbids them and waitress rejects them with a 500.
    """
    if debug:
        print("Debug mode: using the Werkzeug development server (auto-reload).")
        app.run(host=host, port=port, debug=True, threaded=True)
        return

    try:
        from waitress import create_server
    except ImportError:
        print(
            "WARNING: waitress is not installed; falling back to the Werkzeug\n"
            "         development server. It has no HTTP keep-alive, so browser\n"
            "         requests can hang. Install it with: pip install waitress",
            file=sys.stderr,
        )
        app.run(host=host, port=port, threaded=True)
        return

    # A streaming request occupies a thread for its whole lifetime, so the pool
    # must be comfortably larger than the number of concurrent chat streams.
    threads = max(4, int(state.server_threads))
    # Do not let waitress time out a long, quiet SSE stream. Keepalive pings
    # normally keep it busy, but they can be disabled (sse_keepalive_interval=0).
    channel_timeout = max(300, int(state.upstream_read_timeout))
    print(f"Serving with waitress ({threads} threads, channel_timeout={channel_timeout}s)")
    # create_server().run() rather than waitress.serve(): it is the public API
    # without serve()'s startup banner, which would print its own host/port
    # line right after the one above.
    logging.basicConfig()
    create_server(
        app,
        host=host,
        port=port,
        threads=threads,
        channel_timeout=channel_timeout,
    ).run()


if __name__ == "__main__":
    main()
