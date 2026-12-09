"""
Flask application factory and initialization
"""

from flask import Flask, Request, g, jsonify, request

from .agent.routes import agent_bp
from .auth.registry import ANONYMOUS_USER_ID, require_auth
from .auth.routes import auth_bp
from .json_guard import MAX_JSON_NESTING_DEPTH, exceeds_max_nesting
from .llm.routes.chat import chat_bp
from .llm.routes.decisions import decisions_bp
from .llm.routes.embeddings import embeddings_bp
from .llm.routes.images import MAX_IMAGE_REQUEST_BYTES, check_image_upload_limit, images_bp
from .llm.routes.messages import messages_bp
from .llm.routes.models import models_bp
from .llm.routes.responses import responses_bp
from .proxy.routes import proxy_bp
from .search.anysearch.routes import anysearch_bp
from .search.copilot_mcp import (
    MAX_BODY_BYTES as COPILOT_MCP_MAX_BODY_BYTES,
    MCP_PATH as COPILOT_MCP_PATH,
    check_copilot_mcp_upload_limit,
    copilot_search_bp,
)
from .search.webiq.routes import webiq_bp
from .state import state
from .web.routes import dashboard_bp


# Paths that require an approved user token when state.enable_auth is True.
# Dynamic model detail routes and raw catalog slash variants are also protected
# by endpoint in _auth_gate. Other paths bypass auth at the Flask layer
# (dashboard, /signup, /api/users/*, /agent, static files). Production deployments
# are expected to put nginx (or equivalent) in front to gate admin paths.
PROTECTED_PATHS = frozenset({
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/responses",
    "/responses",
    "/v1/embeddings",
    "/embeddings",
    "/v1/systemone",
    "/systemone",
    "/v1/decisions",
    "/decisions",
    "/v1/images/generations",
    "/images/generations",
    "/v1/images/edits",
    "/images/edits",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/models",
    "/models",
    "/v1/models/full/",
    "/models/full/",
    "/v1/models/full/refresh",
    "/models/full/refresh",
    # Spend the server-held Web IQ quota, so they are gated like LLM paths.
    "/v3/search/web",
    "/v3/search/videos",
    "/v3/browse",
    "/v3/search/news",
    "/v3/search/images",
    "/v3/search/classic",
    "/v3/mcp",
    # AnySearch services share server-held credentials. Gate even the
    # quota-free capability catalog when ghc-api user auth is enabled.
    "/v1/search",
    "/v1/extract",
    "/v1/sub-domains",
    # Uses the gateway's GitHub login and may consume Copilot search usage.
    COPILOT_MCP_PATH,
})


class _APIRequest(Request):
    @property
    def max_content_length(self):
        # Per-request setters require Flask 3.1; this also works on Flask 2.x.
        limit = super().max_content_length
        if self.blueprint == "images":
            return min(limit, MAX_IMAGE_REQUEST_BYTES) if limit is not None else MAX_IMAGE_REQUEST_BYTES
        if self.blueprint == "copilot_search":
            return min(limit, COPILOT_MCP_MAX_BODY_BYTES) if limit is not None else COPILOT_MCP_MAX_BODY_BYTES
        return limit


def create_app() -> Flask:
    """Create and configure the Flask application"""
    app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
    app.request_class = _APIRequest

    @app.before_request
    def _auth_gate():
        """Set g.user_id for every request. When auth is enabled, validate the
        token on protected LLM-API paths and reject (401/403) if invalid."""
        if not state.enable_auth:
            g.user_id = ANONYMOUS_USER_ID
            return None

        if request.path not in PROTECTED_PATHS and request.endpoint not in {
            "models.retrieve_model", "models.list_models_full",
        }:
            g.user_id = ANONYMOUS_USER_ID
            return None

        result = require_auth(request)
        if result.user_id is None:
            return jsonify({
                "error": result.error_code,
                "message": result.error_message,
            }), result.http_status

        g.user_id = result.user_id
        return None

    @app.before_request
    def _reject_deeply_nested_json():
        """Reject a JSON body that nests deeper than the shared guard allows.

        Runs for every endpoint because the danger is not endpoint-specific:
        ``request.get_json()`` raises ``RecursionError`` on a deep enough body
        (``silent=True`` does not catch it, it is not a parse error), and the
        routes that do parse it hand the value to ``copy.deepcopy`` and
        ``json.dumps``, which give out even earlier. Either way a few KB of
        ``[[[[...`` became a 500. Checking once here, before routing work
        begins, keeps every endpoint's answer a deterministic 400.

        It runs after the auth gate so an unauthenticated client cannot spend
        the scan on a protected path.
        """
        if request.blueprint == "images" and request.content_length and request.content_length > MAX_IMAGE_REQUEST_BYTES:
            return jsonify({"error": {
                "message": "Image request exceeds the 50 MiB upload limit.",
                "type": "invalid_request_error", "code": "request_too_large",
            }}), 413
        if not request.is_json:
            return None
        raw_json = request.get_data(cache=True)
        if request.blueprint == "images":
            check_image_upload_limit()
        elif request.blueprint == "copilot_search":
            check_copilot_mcp_upload_limit()
        if not exceeds_max_nesting(raw_json):
            return None

        message = (
            "JSON nesting is too deep: exceeds the maximum of "
            f"{MAX_JSON_NESTING_DEPTH} levels"
        )
        if request.blueprint == "messages" or (
            request.blueprint == "configured_proxy" and request.path.endswith("/v1/messages")
        ):
            return jsonify({
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
            }), 400
        return jsonify({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "invalid_json",
            }
        }), 400

    # Register blueprints
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(messages_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(responses_bp)
    app.register_blueprint(models_bp)
    app.register_blueprint(embeddings_bp)
    app.register_blueprint(decisions_bp)
    app.register_blueprint(images_bp)
    app.register_blueprint(proxy_bp)
    app.register_blueprint(agent_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(webiq_bp)
    app.register_blueprint(anysearch_bp)
    app.register_blueprint(copilot_search_bp)

    # Error handlers
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app


def initialize_app() -> None:
    """Initialize the application (token, models, etc.)"""
    from .copilot.models import fetch_models
    from .copilot.upstream import refresh_copilot_token
    from .state import state
    from .analytics.token_usage import start_token_usage_reporter
    from .copilot.token_manager import get_github_token
    from .proxy.quota import quota_manager

    # Synchronous first fetch, then the background refresh loop. create_app()
    # deliberately does not start it, so tests never spawn the thread.
    quota_manager.start()

    # Get GitHub token using the token management system
    token = get_github_token()
    if not token:
        print("\n" + "=" * 60)
        print("ERROR: No GitHub token available!")
        print("=" * 60)
        print("Options to provide a GitHub token:")
        print("  1. Set GITHUB_TOKEN environment variable")
        print("  2. Create a github_token.txt file in the config directory")
        print("  3. Run the app again to use interactive Device Flow authentication")
        print("=" * 60)
        return

    # Update the state with the token and expose its origin in the manager UI.
    state.github_token = token
    if state.github_token_source == "unconfigured":
        state.github_token_source = "file"

    token_initialized = False
    try:
        refresh_copilot_token()
        fetch_models()
        token_initialized = True
    except Exception as exc:
        # Keep the dashboard available so an operator can inspect refresh state
        # or replace the GitHub token through Device Flow.
        print(f"Application token initialization failed: {exc}")

    if not state.token_usage_reporter_started:
        start_token_usage_reporter()
        state.token_usage_reporter_started = True

    if token_initialized:
        print("Application initialized successfully")
    else:
        print("Application started, but token initialization is incomplete. Use the manager UI or the commands above to recover.")
