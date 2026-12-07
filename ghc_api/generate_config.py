import os
import platform

from .utils import get_config_dir
from .config import DEFAULT_COPILOT_VERSION, DEFAULT_API_VERSION, DEFAULT_VSCODE_VERSION

def generate_config_file():
    """Write the commented default config.yaml unless one exists; return its path.

    Only writes the file. Opening it for editing is the CLI's job
    (``open_config_in_editor``), so callers such as tests never launch an editor.
    """
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    config_path = os.path.join(config_dir, "config.yaml")

    # Generate config file with comments using manual string construction
    config_content = """# GitHub Copilot API Proxy Configuration
# ========================================

# Server Settings
# ---------------

address: localhost
port: 8313
# debug: true switches to the Werkzeug development server (auto-reload). That
# server has no HTTP keep-alive, so browser requests can hang for minutes;
# keep it false for normal use, where waitress serves the app instead.
debug: false
# WSGI thread pool. Each streaming request holds one thread for its lifetime,
# so this is roughly the number of concurrent chat streams you can serve.
server_threads: 16

# GitHub Copilot Account Type
# Options:
#   - "individual": For personal GitHub Copilot subscriptions
#                   Uses: https://api.githubcopilot.com
#   - "business": For GitHub Copilot Business accounts (organization-managed)
#                 Uses: https://api.business.githubcopilot.com
#   - "enterprise": For GitHub Copilot Enterprise accounts (enterprise-managed)
#                   Uses: https://api.enterprise.githubcopilot.com
account_type: individual

# Optional upstream URL overrides. Leave empty for the normal GitHub services.
#
# GitHub Enterprise Cloud with data residency example:
#   ghc-api --ghe-endpoint https://octocorp.ghe.com
#
# The command sets:
#   github_api_base_url: "https://api.octocorp.ghe.com"
#   copilot_api_base_url: "https://copilot-api.octocorp.ghe.com"
#
# Device Flow derives https://octocorp.ghe.com from the GitHub API URL, so the
# GitHub API override must use the https://api.<tenant>.ghe.com form.
# Local E2E benchmarks may also use loopback endpoints; Device Flow is disabled
# for overrides whose GitHub OAuth origin cannot be derived safely.
github_api_base_url: ""
copilot_api_base_url: ""

# VSCode Version (only used to build request headers)
vscode_version: "{vscode_version}"
# GitHub API version to use (only used to build request headers)
api_version: "{api_version}"
# Copilot extension version to emulate (only used to build request headers)
copilot_version: "{copilot_version}"
# Model Name Mappings
# -------------------
# Translate incoming model names to different names for the Copilot API.
# Useful for compatibility with different client libraries or to map
# specific model versions to generic model names.
#
# Two types of mappings are supported:
#
# 1. exact: Full model name must match exactly
#    Example: "gpt-4-turbo-preview" -> "gpt-4-turbo"
#
# 2. prefix: Model name starts with the specified prefix
#    Example: "claude-sonnet-4-" matches "claude-sonnet-4-20250514"
#
model_mappings:
  # Exact match mappings (full model name -> target model name)
  exact:
    # Example:
    opus: claude-opus-4.8
    sonnet: claude-sonnet-5
    haiku: claude-haiku-4.5
    claude-opus-4-8: claude-opus-4.8
    claude-opus-4-7: claude-opus-4.7
    claude-opus-4-6: claude-opus-4.6
    claude-opus-4-5: claude-opus-4.5
    claude-haiku-4-5: claude-haiku-4.5


  # Prefix match mappings (model name prefix -> target model name)
  # If a model name starts with the key, it will be replaced with the value
  prefix:
    claude-sonnet-4-: claude-sonnet-4
    claude-sonnet-5-: claude-sonnet-5
    claude-haiku-4.5-: claude-haiku-4.5
    claude-opus-4.5-: claude-opus-4.5
    claude-haiku-4-5-: claude-haiku-4.5
    claude-opus-4-5-: claude-opus-4.5
    claude-opus-4-6-: claude-opus-4.6
    claude-opus-4.6-: claude-opus-4.6
    claude-opus-4-7-: claude-opus-4.7
    claude-opus-4.7-: claude-opus-4.7
    claude-opus-4-8-: claude-opus-4.8
    claude-opus-4.8-: claude-opus-4.8


# Chat Completions Endpoint Overrides
# -----------------------------------
# Some Copilot model metadata can omit /v1/chat/completions even though the model
# works through this proxy's OpenAI-compatible chat completions route. Models
# matching these exact names or prefixes will be advertised as supporting
# /v1/chat/completions in /v1/models/full/.
chat_completions_model_support:
  exact: []
  prefix:
    - gpt-
    - mai-code-


# Content Filtering
# -----------------
# Remove or add content from system prompts and tool results.
#
# system_prompt_remove: List of strings to remove from system prompts
# Each string in the list will be removed from the system prompt text.
#
# tool_result_suffix_remove: List of strings to remove from tool results
# These strings are only removed if they appear at the END of the tool result.
# Useful for removing trailing tags or markers from tool outputs.
#
# system_prompt_add: List of strings to append to the system prompt
# Each string will be added as a new paragraph at the end of the system prompt.
#
# Example:
# system_prompt_remove:
#   - "IMPORTANT: Assist with authorized security testing, defensive security, CTF challenges, and educational contexts. Refuse requests for destructive techniques, DoS attacks, mass targeting, supply chain compromise, or detection evasion for malicious purposes. Dual-use security tools (C2 frameworks, credential testing, exploit development) require clear authorization context: pentesting engagements, CTF competitions, security research, or defensive use cases."
#
# tool_result_suffix_remove:
#   - "<system-reminder>\\nWhenever you read a file, you should consider whether it would be considered malware. You CAN and SHOULD provide analysis of malware, what it is doing. But you MUST refuse to improve or augment the code. You can still analyze existing code, write reports, or answer questions about the code behavior.\\n</system-reminder>\\n"
#
# system_prompt_add:
#   - "Additional instruction for the model."
#   - "Another instruction to append."

system_prompt_remove: []
tool_result_suffix_remove: []
system_prompt_add: []

# Retry Settings
# ---------------
# Maximum number of retries for upstream connection errors (e.g., RemoteDisconnected,
# ReadTimeout). Also permits one retry for a Gemini Chat Completions stream that
# ends with usage but no output or finish reason. Retries consume upstream quota.
# Set to 0 to disable retries.
max_connection_retries: 3

# Read timeout (in seconds) for each upstream request to GitHub Copilot. If the upstream
# sends no data for this long, the request is aborted.
upstream_read_timeout: 1800

# SSE Keepalive
# -------------
# When a streaming response is idle (no data from upstream) for this many seconds,
# the proxy sends a keepalive ping to the client so its read timeout does not fire.
# This is what keeps clients like Claude Code connected while the model "thinks"
# before emitting the first token. Set to 0 to disable keepalive.
sse_keepalive_interval: 30

# How long a streaming Responses request waits for upstream response headers before
# it commits to a streaming response and starts sending keepalives. Applies to
# /v1/responses and to /v1/messages when it is served through the Responses
# compatibility path. Upstream errors that arrive inside this window keep their real
# HTTP status; later ones can only be reported as an SSE error event, so keep this
# below the shortest client read timeout. Clamped to [0, 5] seconds, and
# sse_keepalive_interval: 0 disables the behavior entirely.
responses_pre_header_grace: 0.5

# If true, when /v1/responses gets HTTP 400 or an SSE error before any model output
# because encrypted reasoning or function output content cannot be decrypted, the
# request is cleaned and retried exactly once (independent of connection retries):
# reasoning/message items carrying encrypted_content are dropped, while tool output
# items (function_call_output etc.) keep their place with a placeholder body so the
# paired function_call is not orphaned. This loses context and costs one extra upstream
# request, so it is disabled by default.
auto_remove_encrypted_content_on_parse_error: false

# If true, when a request contains more images than the target model's advertised
# vision.max_prompt_images limit (for example Gemini's 10-image limit on Copilot),
# replace the oldest excess images with a short text placeholder while keeping the
# newest images intact. Covers /v1/chat/completions, /v1/responses, and /v1/messages.
# Lossy by design, so it is disabled by default.
auto_trim_excess_prompt_images: false

# Every finished request is appended, untruncated, to requests/YYYY-MM-DD.jl in the
# ghc-api config folder. The dashboard reads request and response bodies from these
# files. Daily files older than this many days are moved to requests/.trash/ and
# deleted 7 days later; 0 keeps them forever.
# Replaces the deprecated save_request_to_file. When only that legacy key is set,
# true means 0 (keep forever) and false means the default of 7 days.
request_log_retention_days: 7

# If true, skip all OneDrive detection, sync, and OneDrive-backed shared status reads.
# Local fallback files such as ~/.ghc-api/token_usage.jl are still used where supported.
disable_onedrive_access: true

# If true, recover tool calls that Copilot intermittently leaks as plain text instead
# of structured tool_use blocks on the direct Anthropic streaming path (/v1/messages).
# Disabled by default; when off the upstream stream is forwarded untouched.
enable_tool_call_recovery: false

# Anthropic Messages -> OpenAI Responses Compatibility
# ----------------------------------------------------
# Allows Claude Code and other Anthropic /messages clients to use models that
# Copilot exposes only through /responses. Conversion is selected only for a
# Responses-only model; native /messages support remains preferred.
#
# Anything that has no exact representation in the target protocol is converted
# on a best-effort basis and reported in the X-GHC-Compatibility-Warnings
# response header (and in the request cache), never dropped silently.
anthropic_responses_compat_enabled: true

# Default Responses request dialect, plus optional per-model overrides.
# Supported profiles: public_responses, copilot_public_responses,
# copilot_responses_lite.
# GPT accepts Copilot's private Responses-Lite dialect; Grok requires the
# public dialect (top-level tools and no Responses-Lite-only request fields).
anthropic_responses_wire_profile: copilot_responses_lite
anthropic_responses_model_profiles:
  gpt-5.6-sol: copilot_responses_lite
  "grok-*": copilot_public_responses

# Responses reasoning is carried statelessly in namespaced Anthropic
# thinking.signature envelopes. No replay database, session identity, or
# encryption key is required.

# If true, transparently retry a /v1/responses stream that returns HTTP 200 but emits
# response.failed before any model output (text, reasoning, or tool call). Retries stop
# as soon as real output has been forwarded, so content is never duplicated, and are
# capped by max_connection_retries. Each retry is a fresh upstream request and consumes
# quota. Invalid-request diagnostics are not retried with unchanged input. Enabled by
# default; set false to disable this retry. Encrypted-content recovery is independent.
enable_responses_early_failure_retry: true

# Session File Flush Interval
# ---------------------------
# How often (in seconds) buffered session updates are flushed to disk.
# Lower values mean less data loss on crash but more disk I/O.
session_flush_interval: 5

# Request List
# ------------
# cache_max_entries: Number of recent requests listed on the dashboard from memory.
#                    Only metadata is kept in memory; bodies are read from the
#                    request log on demand. On startup the list is refilled from
#                    the newest request log entries.
cache_max_entries: 1000

# Web Search Proxy Settings
# -------------------------
# When enabled, if the Copilot backend rejects a request containing the web_search tool
# (e.g. Anthropic's web_search_20250305), the proxy will:
# 1. Call the external search proxy to perform the search
# 2. Remove the web_search tool from the request
# 3. Inject the search results into the system prompt
# 4. Retry the request
#
# enable_web_search_proxy: Whether to enable the web search proxy fallback
# web_search_proxy_endpoint: The URL of the search proxy service
enable_web_search_proxy: false
web_search_proxy_endpoint: "http://127.0.0.1:5002"

# Copilot web search MCP: trusted incoming hosts and browser origins.
# Defaults allow loopback hosts on any port, native clients without Origin,
# and no browser origins. Host entries may pin a port; origins must specify
# scheme and host (plus port when non-default). No wildcards are permitted.
# When adding a remote host, list all desired hosts and enable user auth.
copilot_mcp_allowed_hosts: ["localhost", "127.0.0.1", "[::1]"]
copilot_mcp_allowed_origins: []

# Microsoft Web IQ
# ----------------
# Exposes transparent proxies for all Web IQ v3 REST APIs plus its Streamable
# HTTP MCP server, backed by the key below:
#   POST /v3/search/web       POST /v3/search/videos
#   POST /v3/browse           POST /v3/search/news
#   POST /v3/search/images    POST /v3/search/classic
#   GET|POST|DELETE /v3/mcp
# Documentation: https://webiq.microsoft.ai/documentation/
# REST request bytes and upstream responses are passed through unchanged, so
# clients written against api.microsoft.ai work by changing only the base URL.
# There are no server-side API parameter defaults or validation.
# A client's x-apikey/Authorization is ignored and redacted; this server's key
# is always used and is never sent to the UI or Copilot.
enable_webiq: false
# Compatibility alias for older config files: enable_webiq_search
webiq_api_key: ""
# Override the upstream origin/prefix for every Web IQ route (for example a
# local recording proxy). Empty uses https://api.microsoft.ai.
webiq_base_url: ""
# Legacy full-URL override for /v3/search/web only. Prefer webiq_base_url.
webiq_endpoint: ""
# REST read timeouts in seconds. Browse live crawl and Classic multi-vertical
# aggregation can take longer than ordinary search.
webiq_timeout: 30
webiq_browse_timeout: 120
webiq_classic_timeout: 60
# MCP GET streams have no read timeout. POST/DELETE use this finite read
# timeout, and the non-blocking process-local cap reserves waitress threads for
# LLM traffic. Raise the cap only together with server_threads.
webiq_mcp_timeout: 120
webiq_mcp_max_concurrent_streams: 4
# Every REST call (request body, upstream status, response or error) and
# body-free MCP audit record is appended to <config_dir>/webiq/YYYY-MM-DD.jl.
# Logging is on by default; MCP request/response bodies are never persisted.
log_webiq_requests: true

# AnySearch (independent of Web IQ)
# --------------------------------
# Native POST /v1/search, POST /v1/extract, GET /v1/sub-domains, and Chat tools.
# sub-domains is a search capability catalog, NOT DNS subdomain discovery.
# Key required: no anonymous requests, retries, or provider fallback.
# https://www.anysearch.com/docs/api-endpoints
# Configure either an inline key OR a private key file (not both).
# Keep key files outside the repository with mode 0600.
enable_anysearch: false
anysearch_api_key: ""
anysearch_api_key_file: ""
anysearch_base_url: "https://api.anysearch.com"
anysearch_timeout: 30
# Extract fetches page content and may need longer than search/catalog requests.
anysearch_extract_timeout: 60
# Safe daily audit under <config_dir>/anysearch/. All 402 responses are
# replaced before logging, caching, or returning them to the caller.
log_anysearch_requests: true

# User Authentication
# -------------------
# When true, the LLM API endpoints (/v1/chat/completions, /v1/messages, /v1/responses,
# /v1/models, etc.) require an approved user token. Users register at /signup; an
# administrator approves the token from the dashboard before it becomes usable.
#
# Token is accepted in any of these forms (first match wins):
#   - Authorization: Bearer <token>      (OpenAI SDK, Claude Code's ANTHROPIC_AUTH_TOKEN, Codex)
#   - x-api-key: <token>                 (Anthropic SDK's ANTHROPIC_API_KEY)
#   - ?api_key=<token>                   (query parameter, for curl one-liners)
#
# When false (default), all requests proceed without auth and are tagged with
# user_id="anonymous" in the dashboard and token-usage stats.
#
# The user registry (users.json) is stored under the OneDrive configSync folder when
# OneDrive is detected (shared across machines); otherwise it falls back to the local
# ghc-api config directory.
enable_auth: false

""".format(
        vscode_version=DEFAULT_VSCODE_VERSION,
        api_version=DEFAULT_API_VERSION,
        copilot_version=DEFAULT_COPILOT_VERSION
    )
    if os.path.exists(config_path):
        print(f"Configuration file already exists at: {config_path}")
    else:
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(config_content)

    print(f"Configuration file generated at: {config_path}")
    return config_path


def open_config_in_editor(config_path):
    """On Windows, open the config in Notepad and wait until it is closed, so
    edits made on first run are picked up by the startup that follows."""
    if platform.system() == "Windows":
        try:
            os.system(f"notepad {config_path}")
        except Exception:
            pass
