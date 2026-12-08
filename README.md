# GitHub Copilot API Proxy (ghc-api)

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/sxwxs/ghc-api)

A Python Flask application that serves as a proxy server for GitHub Copilot API, providing OpenAI and Anthropic API compatibility with caching and monitoring capabilities.

## Features

- **OpenAI API Compatibility**: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, and `/v1/images/{generations,edits}` endpoints, plus the `/v1/systemone` and `/v1/decisions` decision APIs
- **Anthropic API Compatibility**: `/v1/messages` endpoint with automatic request/response translation
- **Model Listing**: `/v1/models` endpoint listing available models
- **Model Name Mapping**: Translate model names with exact and prefix-based matching
- **Token Management**: Automatic GitHub Copilot token refresh
- **Vision Support**: Handle image inputs and enable vision capabilities
- **Recent Request List**: Metadata of the most recent requests (default 1000) kept in memory and refilled from disk on restart
- **Web Dashboard**: Real-time statistics and request browser
- **Live Throughput**: Per-model tokens/second, time to first token, and currently running requests for the active process run
- **Request Details**: View full request/response bodies with JSON formatting
- **Request Log**: Every finished request is written untruncated to a daily JSON Lines file, with configurable retention
- **Request File Statistics**: Build reusable line-level indexes, inspect size/latency/token distributions, and drill into exact historical requests
- **Content Filtering**: Remove or add content from system prompts and tool results
- **Code Agent Manager UI**: Install Codex/Claude/Copilot CLI and manage config sync from dashboard
- **Code Agent Interaction**: Web UI to create and interact with Claude Code, Codex, and Copilot CLI agents via the Agent Client Protocol (ACP)
- **Config Sync**: Sync Claude Code, Codex, and ghc-api config files with OneDrive
- **Safe Backups**: Auto backup overwritten config files as `*.YYYYMMDD_HHMMSS.bak`
- **Machine Token Usage Logs**: Periodic token usage JSONL per machine with cross-machine overview in dashboard
- **Optional User-Token Auth**: Opt-in middleware gates LLM endpoints behind self-signup + admin-approved tokens; requests, stats, and token usage are then grouped per user
- **Configured Upstream Proxy**: Isolated `/proxy/<profile>/v1/...` routes for config-driven OpenAI Responses, Chat Completions, and native Anthropic Messages upstreams, with private auth commands, model/header mapping, and persisted affinity routing
- **Microsoft Web IQ**: transparent proxies for all six Web IQ v3 REST APIs and its Streamable HTTP MCP server, backed by a server-held API key
- **Copilot web search MCP**: expose GitHub Copilot's native `web_search` to MCP clients using the gateway's existing GitHub login

## Maintenance Guides

- [Anthropic Messages to Responses web search compatibility](docs/decisions/ANTHROPIC_RESPONSES_WEB_SEARCH_COMPATIBILITY_DECISION.md) - why a native `web_search_call` is reported as a compatibility warning instead of a synthesised Anthropic block
- [Async JSONL logging](ASYNC_JSONL_LOGGING.md) - agreed design for moving request/search file appends off the request thread (not yet implemented)
- [Responses pre-header keepalive](docs/decisions/RESPONSES_PRE_HEADER_KEEPALIVE.md) - review notes and decisions behind the `/v1/responses` pre-header keepalive (PR #42): why upstream errors keep their HTTP status, why the synthetic event is `error`, and what is still open

### OpenAI Chat clients

When ghc-api routes Chat Completions requests for `gpt-6.2-astra` through
Responses, it raises output limits of 1–15 tokens to Astra's minimum of 16.
For models that advertise `low` and omit `none`, the OpenAI routes translate
`none` to `low`. All other reasoning efforts pass through as requested.

### Gemini through the Responses API (experimental)

> **Experimental.** Implemented in `ghc_api/gemini_responses_bridge.py`.

Gemini models advertised by Copilot with Chat Completions support also accept
`POST /v1/responses` (and `/responses`). ghc-api translates requests through
Copilot's `/chat/completions` backend and returns Responses JSON or streaming
events. No configuration change is needed. Models with native Responses support
continue to use that endpoint.

The bridge supports text, image URLs, function tools and tool results, structured
JSON output, and token usage. Send the complete conversation in `input` for each
request. Server-side conversation state (`previous_response_id`, `conversation`),
background execution, file inputs, and tools other than functions are unsupported
and return HTTP 400.

Gemini's reasoning (its readable summary and the opaque thought signature) is
returned as a reasoning item: the summary as `summary_text`, the signature in
`encrypted_content`. When the client sends the item back, ghc-api restores it on
the assistant message as `reasoning_text`/`reasoning_opaque`. Reasoning items from
other backends or models are omitted.

### Copilot Chat Completions conventions for translated requests

When ghc-api builds the `/chat/completions` body itself (Anthropic Messages for
non-Claude models, and the Gemini Responses bridge), it follows the VS Code
Copilot client (`ghc_api/copilot_chat_compat.py`):

- **Reasoning round trip.** Gemini's `reasoning_text` and `reasoning_opaque` reach
  Anthropic clients as a `thinking` block whose signature is a ghc-api reasoning
  carrier bound to the model. Sent back in history, the block becomes
  `reasoning_text`/`reasoning_opaque` on its assistant message again; carriers are
  removed before requests to native Anthropic models or to other models.
- **Reasoning effort.** `output_config.effort` is sent as `reasoning_effort` when
  the model advertises that level; other levels are dropped.
- **Prompt cache breakpoints.** Up to four `copilot_cache_control` markers per
  request: the last tool result of each round, the current user message, final
  assistant answers above it, then the leading system and user messages.
- **Interaction headers.** `X-Interaction-Type`/`OpenAI-Intent`
  `conversation-agent`, `X-Agent-Task-Id`, and an `X-Interaction-Id` that stays
  the same for all tool rounds of one user request (derived from the client's
  session ID: `X-Claude-Code-Session-Id`, `metadata.user_id`, or `prompt_cache_key`).

### Responses streaming item IDs

Copilot can return different opaque IDs for the same output item in successive
`/v1/responses` streaming events. Clients that match messages by ID may then show
the streamed text and completed answer as separate replies. ghc-api keeps the
first upstream item ID for each `output_index` throughout that request, including
the terminal response's `output` array. Text deltas still stream immediately;
tool `call_id`, encrypted reasoning content, and response IDs are preserved.
Events whose IDs are already consistent pass through unchanged, and request
history retains the original upstream events for diagnosis.

### OpenAI service tiers

Copilot does not support the OpenAI `service_tier` request parameter. ghc-api
omits this field from requests forwarded through the Copilot Responses and Chat
Completions routes, including streaming requests, so clients such as Codex can
send it without triggering an upstream rejection. The original request remains
available in request history. Configured `/proxy/<profile>/v1/...` routes
continue forwarding `service_tier` unchanged.

## Installation

Install the package using pip:

```bash
pip install ghc-api
```

Or install from source:

```bash
pip install .
```

## Usage

Start the server with the `ghc-api` command:

```bash
ghc-api
```

By default, the server will start on `http://localhost:8313`.

### Command Line Options

- `-p PORT` or `--port PORT`: Specify the port to listen on (default: 8313)
- `-a ADDRESS` or `--address ADDRESS`: Specify the address to listen on (default: localhost)
- `-c` or `--config`: Generate a YAML config file in `~/.ghc-api/config.yaml`
- `--ghe-endpoint HOST`: Configure both GHE data-residency endpoints and exit
- `--delete-github-token`: Delete the locally saved `github_token.txt` and exit
- `--github-device-login`: Run GitHub Device Flow, replace the locally saved token, and exit
- `-v` or `--version`: Show version (for example `ghc-api 1.0.42`)
- `--help`: Show help message

### Configuration

The application looks for a configuration file at `~/.ghc-api/config.yaml`. You can generate this file using:

```bash
ghc-api --config
```

The config file contains:
```yaml
# Server Settings
address: localhost
port: 8313
debug: false

# GitHub Copilot Account Type
# Options: "individual", "business", "enterprise"
account_type: individual

# Optional upstream endpoint overrides. Leave empty for github.com.
github_api_base_url: ""
copilot_api_base_url: ""

# GitHub Enterprise Cloud with data residency example:
# github_api_base_url: "https://api.octocorp.ghe.com"
# copilot_api_base_url: "https://copilot-api.octocorp.ghe.com"

# Version settings (used to build request headers)
vscode_version: "1.93.0"
api_version: "2025-04-01"
copilot_version: "0.26.7"

# Model Name Mappings
model_mappings:
  # Exact match mappings
  exact:
    opus: claude-opus-4.5
    sonnet: claude-sonnet-4.5
    haiku: claude-haiku-4.5
  # Prefix match mappings
  prefix:
    claude-sonnet-4-: claude-sonnet-4
    claude-opus-4.5-: claude-opus-4.5

# Chat completions endpoint overrides
chat_completions_model_support:
  exact: []
  prefix:
    - gpt-
    - mai-code-

# Content Filtering
system_prompt_remove: []    # Strings to remove from system prompts
system_prompt_add: []       # Strings to append to system prompts
tool_result_suffix_remove: [] # Strings to remove from end of tool results

# Request log (always on): days to keep requests/YYYY-MM-DD.jl, 0 = forever
request_log_retention_days: 7

# Optional OneDrive access gate
disable_onedrive_access: true # If true, skip all OneDrive detection/sync/shared reads

# Optional leaked tool-call recovery (direct Anthropic /v1/messages streaming)
enable_tool_call_recovery: false # If true, recover tool calls Copilot leaks as plain text

# Anthropic Messages -> Responses compatibility (enabled by default)
anthropic_responses_compat_enabled: true # Serve /v1/messages for models Copilot exposes
                              # only through /responses, by translating the request and
                              # the response. Engages only for a model that advertises
                              # /responses and not /messages; models with native
                              # /messages support are never routed through it. Set false
                              # to send those models through the legacy Chat Completions
                              # translation path instead (the pre-1.0.25 behaviour).
                              # Anything without an exact representation in the target
                              # protocol is converted best-effort and reported in the
                              # X-GHC-Compatibility-Warnings response header, never
                              # dropped silently.
anthropic_responses_wire_profile: copilot_responses_lite # Default request dialect:
                              # copilot_responses_lite or public_responses.
anthropic_responses_model_profiles: # Per-model overrides of the profile above. A key
  gpt-5.6-sol: copilot_responses_lite # ending in '*' is a prefix rule, so 'gpt-5.*'
                              # covers a whole family; the longest matching prefix wins.

# Retry /v1/responses streams that fail before any output (enabled by default)
enable_responses_early_failure_retry: true # Transparently retry a stream that returns
                              # HTTP 200 then response.failed before any text, reasoning,
                              # or tool call. Retries stop once real output has been sent
                              # (never duplicates content) and are capped by
                              # max_connection_retries. Each retry costs upstream quota.
                              # Set false to disable.

# Gemini Chat Completions: an upstream stream that ends with usage but no output
# or finish reason is retried once with the same request, provided
# max_connection_retries > 0. A retry consumes additional upstream quota.

# Streaming reliability
upstream_read_timeout: 1800   # Read timeout (seconds) for each upstream Copilot request
sse_keepalive_interval: 30    # Send a keepalive ping to the client when a stream is idle
                              # this many seconds (keeps clients like Claude Code from
                              # timing out while the model "thinks"). Set 0 to disable.
responses_pre_header_grace: 0.5 # How long a Responses request waits for upstream
                              # response headers before committing to a streaming
                              # response and sending keepalives. Applies to /v1/responses
                              # and to /v1/messages when it is served through the
                              # Responses compatibility path. Errors that arrive within
                              # this window keep their real HTTP status; later ones can
                              # only be reported as an SSE error event, so keep this below
                              # the shortest client read timeout. Clamped to [0, 5]
                              # seconds; sse_keepalive_interval: 0 disables it entirely.

# Live throughput dashboard (/live)
perf_sample_capacity: 2000    # Finished requests kept in memory for tokens-per-second
                              # aggregation. One small tuple per request (well under
                              # 1 MB at the default); windows wider than the retained
                              # samples are reported as truncated rather than wrong.

# Recover from undecryptable encrypted content (disabled by default)
auto_remove_encrypted_content_on_parse_error: false # If /v1/responses returns HTTP 400
                              # or an SSE error before any model output
                              # because encrypted reasoning or tool output content cannot
                              # be decrypted, clean request.input and retry once.
                              # Lossy; see "Encrypted Content Recovery" below.

# Trim oldest images above a model's max_prompt_images limit (disabled by default)
auto_trim_excess_prompt_images: false # If a request carries more images than the target
                              # model's advertised vision.max_prompt_images (e.g. 10 for
                              # Gemini on Copilot), replace the oldest excess images with
                              # a text placeholder so long multimodal sessions do not fail
                              # with HTTP 400 "too many images". Lossy; opt-in.
```

### Anthropic Messages → Responses wire profiles

Responses backends do not all accept the same request dialect. Copilot's GPT
backend uses the private `copilot_responses_lite` profile (including an
`additional_tools` input item), while xAI Grok models require standard request
fields with top-level `tools`. Because Copilot rotates Grok's opaque IDs between
SSE frames, Grok uses the `copilot_public_responses` profile rather than the
stable-ID `public_responses` profile. The generated config exposes
`anthropic_responses_model_profiles` for explicit exact-name or trailing-`*`
prefix overrides.

### Anthropic Messages → Responses Reasoning Continuity

When `/v1/messages` is routed to a Responses-only model, ghc-api carries each
Responses reasoning item in a namespaced Anthropic `thinking` block. The
visible reasoning summary is stored in `thinking`, while the opaque
`encrypted_content` is encoded in `thinking.signature`. Clients such as Claude
Code echo that assistant block on the next turn, allowing ghc-api to reconstruct
the original Responses `reasoning` input item without a replay database,
session identifier, or encryption key.

The carrier includes its source model and wire profile. If either changes, or
if the carrier is malformed or oversized, ghc-api keeps the visible summary but
drops the opaque state and reports a compatibility warning. Synthetic carrier
blocks are removed before forwarding history to a native Anthropic model so a
forged signature never reaches `/v1/messages` upstream.

### Encrypted Content Recovery

Copilot's `/v1/responses` sometimes rejects a conversation with HTTP 400 or an SSE error
inside an HTTP 200 stream because encrypted
reasoning blobs (`encrypted_content` on a `reasoning` item) or encrypted tool output can no
longer be decrypted — typically after a token rotation or a server-side key change. The
conversation is then permanently stuck: every follow-up turn replays the same history and
fails again.

Set `auto_remove_encrypted_content_on_parse_error: true` to let ghc-api recover from either
form exactly once per request, before any model output has been forwarded:

- Items whose encrypted payload *is* the content (reasoning items, messages) are dropped.
- Tool output items (`function_call_output`, `custom_tool_call_output`, ...) are **kept** with
  their encrypted blocks stripped and a placeholder body, so the paired `function_call` is not
  orphaned (removing them would make the retry fail with "No tool output found for function call").
- If a tool *call* itself must be dropped, its paired output is dropped with it.
- The cleaned request is retried once; the retry does not consume the connection-retry budget,
  and a second identical failure is returned to the client as-is.
- Streaming recovery reads the diagnostic that can follow `response.failed` with `error: null`.
  It also handles a standalone `error` — in both the documented flat shape and the nested
  `error` object the live service sends — or an error inside `response.failed`. It works even
  when `enable_responses_early_failure_retry` is false or `max_connection_retries` is zero.
- The two forms can interleave: when a diagnostic-free early failure is replayed and that
  replay returns the HTTP-form rejection, recovery still runs on it.
- Explicit invalid-request errors are not retried with the same input. Once text, reasoning,
  or tool-call output has been forwarded, the stream is never replayed.

The option is **off by default** because it is lossy — the model loses that reasoning/tool
context — and costs one extra upstream request. Every recovery is counted
(`mod.encrypted_content_removal`) and logged.

This recovery covers the OpenAI-format endpoints, where ghc-api holds the reasoning state.
It does **not** cover the Anthropic Messages compatibility path, where the state is carried
by the client: that path only retries a request byte-identically, so a rejected carrier is
returned to the client with the upstream message and the conversation has to be restarted
(or the offending `thinking` blocks dropped by the client).

### Anthropic Messages Compatibility Reporting

A construct with no exact representation in the target protocol is converted best-effort and
reported in the `X-GHC-Compatibility-Warnings` response header, with the full conversion
record kept in the request cache. Nothing is dropped silently. A request is only rejected
locally when the translator cannot proceed at all — an unrepresentable core field, a
`tool_choice` naming a tool that was not converted, or upstream output whose shape this
build does not know.

That last case is the operational risk to watch: an **unknown Responses output item or
content part fails closed with 502**, because it reaches the client as content or not at
all and no later event restates it in a known shape. An unknown *stream event* is only
skipped with a warning, since the terminal response replays the full output array. If
Copilot ships an additive item type before ghc-api knows about it, set
`anthropic_responses_compat_enabled: false` (config file or `POST /api/runtime-config`) to
fall back to the legacy Chat Completions translation path until an update lands.

### Token Management

For GitHub Enterprise Cloud with data residency, switch both upstream endpoints with one command:

```bash
ghc-api --ghe-endpoint https://octocorp.ghe.com
```

The command accepts the tenant web host, GitHub API host, or Copilot API host, and normalizes all of these forms to the same configuration:

```text
octocorp.ghe.com
https://octocorp.ghe.com
https://api.octocorp.ghe.com
https://copilot-api.octocorp.ghe.com
```

It updates `config.yaml` while preserving its other settings and comments:

```yaml
github_api_base_url: "https://api.octocorp.ghe.com"
copilot_api_base_url: "https://copilot-api.octocorp.ghe.com"
```

GitHub API and Copilot requests use these values directly. Device Flow derives the OAuth origin by removing the `api.` prefix, so the example above signs in through `https://octocorp.ghe.com`. Restart a running server after switching; run `ghc-api --github-device-login` if the new tenant requires a different token. Invalid or non-HTTPS GHE URLs fail explicitly rather than falling back to github.com.

The application follows this priority for getting the GitHub token:

1. `GITHUB_TOKEN` environment variable
2. Token file at `~/.ghc-api/github_token.txt`
3. Interactive GitHub Device Flow authentication

To discard only the local token file, or explicitly sign in again without starting the server:

```bash
ghc-api --delete-github-token
ghc-api --github-device-login
```

The Code Agent Manager shows the latest Copilot token refresh attempt/result and can start a new Device Flow. The UI displays GitHub's short user code and verification URL; the secret device code and resulting access token remain server-side. If `GITHUB_TOKEN` is set, deleting the local file does not remove that environment variable, and it will take priority again after restart.

Copilot token refresh failures are appended as structured JSON lines to `error.log` in the ghc-api config directory. The upstream response body is retained for debugging up to 64 KiB; authentication headers and tokens are not logged.

### Config Sync and OneDrive

`ghc-api` can manage and sync these files:

- Claude Code: `~/.claude/settings.json`
- Codex: `~/.codex/config.toml`
- ghc-api: `~/.ghc-api/config.yaml` (or `%APPDATA%/ghc-api/config.yaml` on Windows)

OneDrive detection priority:

1. `~/OneDrive - *`
2. `~/OneDrive`
3. In WSL: `/mnt/c/Users/<username>/OneDrive - *` then `/mnt/c/Users/<username>/OneDrive`

To disable all OneDrive-dependent operations, set `disable_onedrive_access: true` in `config.yaml`.
When enabled, ghc-api skips OneDrive detection, config sync actions, and shared OneDrive hash reads.

Sync target folder:

- `.ghc-api/configSync` under detected OneDrive root

Machine folder:

- `.ghc-api/agents/{hostname}_{os}` where `os` is `Win`, `Linux`, or `WSL`

Hash files:

- `.ghc-api/configSync/config.sha1`
- `.ghc-api/agents/{hostname}_{os}/ghc-api/config.sha1`

Hashes are recalculated when local config file timestamp is newer than the hash file.
On startup, ghc-api checks synced files and prints config differences to stdout (and UI indicator if different).

### Token Usage Logging

Every 5 minutes, ghc-api writes token usage delta (if non-zero) to:

- OneDrive mode: `.ghc-api/agents/{hostname}_{os}/token_usage.jl`
- Fallback when OneDrive is unavailable: `~/.ghc-api/token_usage.jl`

Also flushes pending usage on shutdown (`Ctrl+C`/termination/normal exit).

Each JSONL line includes:

- `timestamp` (unix seconds)
- `models` list with:
  - `model`
  - `request_count`
  - `input_tokens`
  - `output_tokens`
  - `total_tokens`

### Live Throughput

`/live` answers one question: *why does it feel slow right now, and which model is to blame?*

Every finished request records one small sample (model, endpoint, status, duration, time to first token, tokens) into a bounded in-memory ring sized by `perf_sample_capacity`. Nothing is aggregated on the request path — the page computes everything on read — so the feature costs one tuple append per request and nothing at all when the page is closed.

The page shows, for a selectable window (5m / 15m / 1h / 6h / 24h / since start):

- **Running now** — in-flight streaming requests with model, endpoint, state, elapsed time, and TTFT once the first token arrived. Derived from the existing request-cache states, so there is no second registry to leak. Non-streaming requests are only tracked once they finish.
- **Speed by model** — `tok/s` (token-weighted decode speed), its p10/median/p90 across individual requests, TTFT median/p90, duration median/p90, request and error counts, and token volume.
- **Endpoints** — request, error, and output-token counts per proxy endpoint.

Definitions that matter when reading the numbers:

- **TTFT** runs from the moment the proxy received the request to the first upstream event that carries model output (a text, thinking, or tool-call block; envelope events such as `message_start` or `response.created` do not count).
- `tokens_per_second` is **output tokens / generation seconds**, where generation seconds is the total duration minus the time to first token. Upstream queueing therefore shows up as a large **TTFT** instead of silently depressing the measured speed.
- Non-streaming responses have no measurable TTFT; their full duration counts as generation time and they are excluded from the TTFT columns.
- Requests with no output tokens, or under 0.05 s of generation, are excluded from speed metrics (they are rounding noise) but still counted as requests and errors.

The same two fields, `ttft` and `tokens_per_second`, are attached to every cached request, so they also appear in the request browser, in `/api/requests`, and in persisted `.jl` request files.

Scope is deliberate: these metrics cover the **current process run only** and reset on restart. A window wider than the retained samples is reported as truncated instead of under-reporting silently; raise `perf_sample_capacity` for a longer history, or use [Request File Logging](#request-file-logging) and `/request-stats` for cross-day analysis. Requests restored from the request log after a restart never feed the live metrics — replaying history must not invent throughput this process never produced.

### Request File Logging

Every finished request is appended, as one JSON line, to:

- `<ghc-api config dir>/requests/YYYY-MM-DD.jl`

The record is complete: request headers (credentials redacted), the original
client body, the body sent upstream, and the full response or every raw SSE
`data:` payload. Nothing is truncated, stripped, or summarized — generated
images stay in the response as base64, and image-edit uploads are recorded as
base64 too. This file is the only copy of the bodies once a request finishes:
the in-memory request list keeps metadata plus the record's byte offset, and
the request browser reads details back from disk.

Retention is controlled by `request_log_retention_days` (default `7`; `0`
keeps files forever). At startup and on the first request of each new day,
expired daily files are moved to `requests/.trash/<date moved>/` and deleted
7 days later; to restore one, move it back into `requests/`. Their statistics
indexes are rebuilt on demand, so they are deleted right away. Only files named
`YYYY-MM-DD.jl` are ever expired, and only by the ghc-api server after it has
loaded `config.yaml`: scripts, REPLs and tests that import `ghc_api` never
expire anything.

`save_request_to_file` is deprecated. When `request_log_retention_days` is not
set, `save_request_to_file: true` means `0` (keep forever) and `false` means the
default 7 days. Note that `false` no longer turns request logging off; startup
prints a warning saying where requests are written. `cache_max_request_size` is
ignored: finished requests no longer hold bodies in memory, so there is nothing
to cap.

On startup, the request list is refilled from the newest records on disk (up to
`cache_max_entries`), in the background. Restored requests are listed only;
they do not count toward `/api/stats` or the live throughput metrics, which
describe the current process run.

Full-text search (`/api/requests/search`, the **Full-text** toggle in the
request browser) scans these files. It defaults to the last 24 hours; pass
`hours=N`, or `hours=0` for every retained day.

There is no import/export: the daily files are the export. Copy them into
another instance's `requests/` folder to browse them in `/request-stats`.

Web IQ searches are recorded as requests too (model name `webiq_search`, zero tokens), so they appear in these files, in `/api/stats` and in the request statistics alongside LLM traffic. The search-specific log in `<ghc-api config dir>/webiq/YYYY-MM-DD.jl` is kept as well.

Open `/request-stats` to select one or more daily files and generate request-size, request-duration, and billing-token distributions overall, by model, or by exact HTTP response code. Scans run asynchronously and write one lightweight JSONL sidecar plus metadata per request file under `requests/.request-stats-index/`. Each sidecar row stores scalar metrics and the source byte offset/length/hash, never request/response bodies or headers. If a source file is unchanged its sidecar is reused without reopening the source; append-only growth is indexed incrementally, while truncated, replaced, corrupt, or incompatible files are rebuilt safely.

Histogram bars are interactive: selecting a bucket shows the exact indexed requests that contributed to it. Each result opens a stable `/request-file-detail` link which seeks directly to the original `.jl` line and verifies its SHA-256 before returning the complete persisted record. These links remain valid while the source file is unchanged; a changed source reports that the index must be rebuilt. Detail rendering is capped at 256 MiB per JSONL line.

The token views follow the fields persisted by ghc-api: input not cached (`input_tokens`), cache write (`cache_creation_input_tokens`), cache read (`cache_read_input_tokens`), output (`output_tokens`), and their total. Provider compatibility paths use the same existing field mappings as the request log itself. Distributions include every persisted request attempt, including failed attempts; failures commonly record zero usage tokens.

### Historical Performance

Open **Other → Historical Performance** (`/request-perf`) to compare persisted requests across days. Select daily logs (up to 366 files), then click **Analyze performance**. Nothing is scanned automatically when the page opens. The page shares file indexes, job progress, cancellation, and the single-job concurrency limit with `/request-stats`.

The report includes effective TPS, measured/estimated TTFT and decode speed, approximate latency/TPS percentiles, daily trends and stacked usage, an hourly heatmap, context-size buckets, sampled duration/output scatter plots, model/upstream/endpoint comparisons, and slowdown indicators. Date and model filters apply to all charts and tables. Recent-period comparisons use calendar days; slowdown indicators describe correlations, not proven causes.

- **Effective TPS:** total output / total duration on successful completed requests with positive output and duration. Failed, cancelled, unknown-status and zero-output calls remain in counts and duration totals, but not speed metrics.
- **Measured timing:** valid persisted `ttft` values supply mean TTFT; decode TPS is total output / total (duration − TTFT), on generating requests with a positive measured interval. Coverage counts are displayed.
- **Historical estimates:** when measured timing is unavailable, summary tables use a clearly labelled Theil–Sen fit. Trend selectors keep measured and estimated series separate. Fits use bounded reservoirs of up to 90 requests per day/model and at most 220 points per fit; small samples and changing request mix can make them noisy or unavailable.
- **Percentiles:** approximate interpolation in 48 log-spaced bins. Out-of-range values are clipped to end bins and counted in quality notices. Missing metrics are not silently converted to measured zeroes.
- **Context:** a validated sum of input, cache-read and cache-write tokens. Omitted optional cache fields can be zero, but an explicitly invalid component excludes that request from context comparisons, context totals and cache-share calculations. Its other valid metrics remain available.
- **Data quality:** normal JSON parsing, no regex recovery. Invalid/non-object/oversized lines and partial tails are reported. Failures and cancellations are disjoint; their combined rate counts each request once. Time is server-local; missing timestamps fall back to the file date but are omitted from the hourly heatmap.

Index schema v5 includes timing, completion state, upstream metadata and a validated context total. Earlier indexes, including v4, cannot distinguish invalid token components from missing fields. **The first analysis of a file with an older index rebuilds that index**; unchanged files then reuse it without reopening the original log. First-time indexing of a large archive can take minutes and runs in the background. Performance analysis streams the lightweight indexes into grouped totals, histograms and bounded samples, without retaining a per-request dataset; it is not subject to the 256 MiB drill-down dataset limit. Memory still depends on the number of date/model/hour/upstream groups. The first version does not provide per-request drill-down; use `/request-stats` for that.

The page is served by ghc-api and needs no external chart library or network service; it is not a standalone exported HTML file. The API entry point is `POST /api/request-stats/jobs` with an explicit kind:

```json
{"files": ["2026-07-14.jl"], "kind": "performance"}
```

Omitting `kind` preserves the existing `statistics` behavior. Completed performance jobs return `result.perf` and quality/file metadata, not a `dataset_id`.

### Code Agent Interaction

The Code Agent page (`/agent`) provides a web interface for interacting with AI coding agents via the [Agent Client Protocol (ACP)](https://agentclientprotocol.com/). Supported agents:

| Agent | Package | Install |
|-------|---------|---------|
| Claude Code | `@agentclientprotocol/claude-agent-acp` | `npm install -g @agentclientprotocol/claude-agent-acp` |
| Codex | `codex-acp` | Download from [GitHub releases](https://github.com/zed-industries/codex-acp/releases) |
| Copilot CLI | `@github/copilot` | `npm install -g @github/copilot` |

Agent binaries are resolved in order: environment variable override (`CLAUDE_ACP_BINARY`, `CODEX_ACP_BINARY`, `COPILOT_CLI_BINARY`), then PATH lookup, then npm global packages.

Session data is stored in:

- OneDrive mode: `.ghc-api/agents/{hostname}_{os}/sessions/`
- Fallback: `~/.ghc-api/sessions/` (or `%APPDATA%/ghc-api/sessions/` on Windows)

Recent working directories are persisted to `workdirs.json` in the same location. Sessions from other machines are browsable via the machine selector dropdown when OneDrive is enabled.

### User-Token Authentication (Optional)

When you want to share a single ghc-api instance among multiple people without giving everyone unrestricted access to the deployer's Copilot quota, enable token auth:

```bash
ghc-api --enable-auth
# or set in ~/.ghc-api/config.yaml:
#   enable_auth: true
```

Once enabled, LLM endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/embeddings`, `/v1/systemone`, `/v1/decisions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/models`, their non-`/v1` aliases, all documented `/v3/...` Web IQ routes, and configured `/proxy/<profile>/v1/...` routes) require an approved user token. Dashboard and admin endpoints stay open at the Flask layer — they're expected to be gated by a reverse proxy in production (see [Production Deployment](#production-deployment)).

**Self-signup flow**:

1. User opens `http://<host>:8313/signup`, fills `user_id` (letters/digits/`_-.`, max 64 chars) and an optional display name, submits.
2. Server generates a token of the form `gha_<43 url-safe chars>`, returns it once. Status is `pending`.
3. Admin opens the dashboard → **Code Agent Manager** → **Users** section → clicks **Approve** next to the new user. (Or `curl -X POST http://localhost:8313/api/users/<id>/approve`.)
4. The user can now use the token. Revocation and deletion are available from the same panel.

**Token presentation** (middleware accepts any of these, first match wins):

1. `Authorization: Bearer <token>` — OpenAI SDK, Claude Code (`ANTHROPIC_AUTH_TOKEN`), Codex, curl
2. `x-api-key: <token>` — Anthropic SDK (`ANTHROPIC_API_KEY`)
3. `?api_key=<token>` query parameter — curl one-liners

**Client configuration examples** (assuming server at `localhost:8313` and an approved token `gha_abc...xyz`):

*Claude Code* — `~/.claude/settings.json`:
```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8313",
    "ANTHROPIC_AUTH_TOKEN": "gha_abc...xyz"
  }
}
```
Note: `ANTHROPIC_BASE_URL` is **without** `/v1`. Prefer `ANTHROPIC_AUTH_TOKEN` over `ANTHROPIC_API_KEY` for proxies.

*Codex* — `~/.codex/config.toml`:
```toml
model_provider = "ghc-api"
model = "gpt-4o"

[model_providers.ghc-api]
name = "GHC API Proxy"
base_url = "http://localhost:8313/v1"
env_key = "GHC_API_TOKEN"
wire_api = "chat"   # or "responses"
```
Then `export GHC_API_TOKEN=gha_abc...xyz`. Note: Codex's `base_url` **includes** `/v1`.

*OpenAI Python SDK*:
```python
client = OpenAI(base_url="http://localhost:8313/v1", api_key="gha_abc...xyz")
```

*Anthropic Python SDK*:
```python
client = anthropic.Anthropic(base_url="http://localhost:8313", api_key="gha_abc...xyz")
```

*curl*:
```bash
curl http://localhost:8313/v1/chat/completions \
  -H "Authorization: Bearer gha_abc...xyz" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}'
```

**Per-user dashboard views**: with auth on, the request browser, statistics, and cross-machine token-usage overview all gain a "Filter by user" dropdown. Requests issued before auth was enabled (and any anonymous calls when auth is off) show up under a single `anonymous` bucket.

**Token registry storage**:
- If OneDrive is detected and `disable_onedrive_access: false`: `{OneDrive}/.ghc-api/configSync/users.json` (shared across machines — register once, use anywhere).
- Otherwise: `~/.ghc-api/users.json` (local-only).

The registry file is re-read whenever its mtime changes (checked every 5 seconds), so approval / revocation on one machine propagates to others as soon as OneDrive syncs the file.

## API Endpoints

### OpenAI Compatible

- `POST /v1/chat/completions` - Chat completions
- `POST /chat/completions` - Chat completions (without v1 prefix)
- `POST /v1/embeddings` - Create embeddings
- `POST /embeddings` - Create embeddings (without v1 prefix)
- `POST /v1/systemone` - System One decision API (e.g. Microsoft-Decision-1)
- `POST /systemone` - System One decision API (without v1 prefix)
- `POST /v1/decisions` - OpenAI Decisions API (e.g. GPT-6 Luna Decisions)
- `POST /decisions` - OpenAI Decisions API (without v1 prefix)
- `POST /v1/images/generations` / `POST /images/generations` - Generate images
- `POST /v1/images/edits` / `POST /images/edits` - Edit reference images
- `GET /v1/models` - List available models with token limits and capabilities
- `GET /models` - Same listing without the v1 prefix
- `GET /v1/models/<model_id>` / `GET /models/<model_id>` - Retrieve one model's metadata
- `GET /v1/models/full/` / `GET /models/full/` - Full upstream model catalog

Model entries include `context_window`, `max_input_tokens`, `max_output_tokens`,
input types, reasoning capabilities, and supported endpoints. Unknown metadata
is `null`. See [Model metadata](docs/MODEL_METADATA.md) for the schema, cache
behavior, and field mapping for pi integrations.

### Images (Copilot)

Image models such as `gpt-image-2.5-flare` use dedicated Images endpoints, not Chat
Completions or Responses. Only endpoints advertised in the model catalog are
accepted. The `gpt-*` / `mai-code-*` Chat Completions compatibility overrides apply
to text models, never known image, embedding, or decision models. Known non-chat
models are also rejected by the text-generation APIs rather than sent upstream.

```bash
# Generate one low-quality image (response contains data[].b64_json).
curl http://127.0.0.1:8313/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-image-2.5-flare","prompt":"A blue circle on white","size":"1024x1024","quality":"low","n":1}'

# Edit an image. Repeat image[] for multiple reference images; mask is optional.
curl http://127.0.0.1:8313/v1/images/edits \
  -F model=gpt-image-2.5-flare \
  -F 'prompt=Change the circle to red' \
  -F quality=low \
  -F 'image[]=@circle.png'
```

Add `Authorization: Bearer <user-token>` when user authentication is enabled.
Model mappings, request statistics, per-user usage, and upstream errors work as
on the other APIs. JSON generation and multipart editing have been verified
against Copilot; JSON edit bodies are also forwarded for upstream validation.
Additional parameters are passed through, so unsupported options are reported
by Copilot rather than silently removed. Responses (including image bytes,
usage breakdown, and content provenance metadata) are returned unchanged.
Image payloads are omitted from request logs; token counts and timing are kept.

- Non-streaming only for now; `stream: true` returns HTTP 400.
- Upload limit: 50 MiB per image request. Set your reverse proxy's
  `client_max_body_size` accordingly (nginx defaults to 1 MiB).
- Image requests are **never automatically retried**, even after a timeout.
  A timed-out request may have completed and been billed upstream; check usage
  before manually resubmitting.
- Images are billed separately by image/text tokens against Copilot AI credits,
  and organization model policies still apply. See [GitHub's image-generation documentation](https://docs.github.com/en/copilot/concepts/agent-capabilities/agent-powered-workflows-and-operations/image-generation).

The built-in `/chat` page has an **Image** mode. Image models have an `[image]`
label and selecting one enters Image mode. Choose Generate or Edit, size,
quality, output format, and count; upload reference images or click **Use as
reference** on a generated result. Results include previews and **Download
original** without re-encoding. Search tools and text-chat history are not sent
to image models. Raw mode offers the Images endpoints too.

Image results are stored in the browser's IndexedDB, not localStorage. Session
history keeps only references and small metadata. If browser storage is blocked
or full, the current result remains downloadable with a warning; clearing browser
data removes saved previews. Download originals for durable storage.

### Decision APIs (Copilot)

Copilot decision models score a closed set of options and return a calibrated probability per option instead of generating text. Every decision model has `capabilities.type: "decisions"`, but Copilot serves them through two APIs with different request schemas:

| API | ghc-api route | Copilot `supported_endpoints` | Example model | Request shape |
|---|---|---|---|---|
| System One | `POST /v1/systemone` | `/v1/systemone` | `microsoft-decision-1` | `state` + `questions` object keyed by name; `choice` / `noul` / `score` with `criteria` |
| [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions) | `POST /v1/decisions` | `/v1/decisions` | `gpt-6-luna-decisions` | `input` + `questions` array with `name`; `choice` / `predicate` / `score` with `choices` / `levels` |

Each route forwards to the endpoint the model advertises, so OpenAI SDK clients can call `client.decisions.create()` against ghc-api.

- The body is passed through unchanged except for model-name mapping; responses and upstream validation errors (for example HTTP 422) are returned as-is.
- Each route accepts only models advertising its own API. A model advertising the other decision API, or a non-decision model, gets HTTP 400 `unsupported_model`; the message names the right route. A decision model without a `supported_endpoints` list is treated as System One.
- Non-streaming only: `"stream": true` is rejected with HTTP 400 `unsupported_stream`.
- The response `model` field reports the underlying model rather than the requested id, as Copilot returns it (for example `gpt-6-luna`).
- System One reports flat `usage.input_tokens` / `usage.output_tokens`. The Decisions API reports Responses-style usage, and its `cached_tokens` / `cache_write_tokens` are recorded as cache reads and writes.
- The built-in `/chat` page has a **Decision** mode next to Chat and Raw. Decision models are listed with a `[decision]` tag; selecting one switches to Decision mode, which starts from a template matching the model's API, fills in the model, and shows each answer as probability bars (choice/score), a yes/no split (noul/predicate), or a refusal, with the raw JSON available. Raw mode can also target the model's decision route.

```bash
curl http://127.0.0.1:8313/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsoft-decision-1",
    "state": "The payment callback API returns 500 on every call.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing": "Charges and refunds", "engineering": "Bugs and outages"}
      }
    }
  }'

curl http://127.0.0.1:8313/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-6-luna-decisions",
    "input": "The payment callback API returns 500 on every call.",
    "questions": [
      {
        "type": "choice",
        "name": "team",
        "instructions": "Which team should handle this ticket?",
        "choices": [
          {"value": "billing", "description": "Charges and refunds"},
          {"value": "engineering", "description": "Bugs and outages"}
        ]
      },
      {"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"}
    ]
  }'
```

For System One decision models served by your own gateway or Microsoft Foundry, use the configured proxy's `systemone` API instead (see [UPSTREAM_PROXY.md](UPSTREAM_PROXY.md)).

### Anthropic Compatible

- `POST /v1/messages` - Messages API (Anthropic format)

All `/v1/messages` bodies are now parsed strictly: duplicate object keys, non-finite numbers
(`NaN`, `Infinity`), trailing data, invalid UTF-8, and structural nesting beyond the shared
depth limit are rejected with HTTP 400 instead of being silently normalised. This applies to
every `/v1/messages` backend (native Anthropic, Chat Completions translation, and the
Responses compatibility path), because an ambiguous body cannot be forwarded with a
predictable meaning.

### GitHub Copilot web search MCP

`GET|POST|DELETE /v1/copilot/mcp` exposes GitHub Copilot's own `web_search` tool over
Streamable HTTP MCP. It uses the GitHub OAuth login already held by ghc-api; no
separate search API key is needed. The gateway forwards the tool schema, query,
search results and MCP session headers without translating them. GitHub may
change the tool or its results, and access depends on the account and its policy.

For example, point an MCP client at `http://127.0.0.1:8313/v1/copilot/mcp`:

```json
{
  "mcpServers": {
    "copilot-web": {
      "type": "http",
      "url": "http://127.0.0.1:8313/v1/copilot/mcp"
    }
  }
}
```

Pi's native MCP client can be configured with
`pi mcp add copilot-web --url http://127.0.0.1:8313/v1/copilot/mcp --exposure direct`.
Codex and Claude can also use this endpoint through their MCP configuration.
If ghc-api's `enable_auth` is on, the MCP client must supply an approved
**ghc-api user token** in its `Authorization: Bearer ...` header, like the
other protected gateway endpoints. The GitHub credential stays in ghc-api and
must not be put in the client configuration.

The endpoint only exposes `web_search`, does not follow redirects, and forwards
only MCP transport headers to GitHub. It permits four concurrent requests,
with a 120-second upstream read timeout. Queries go to GitHub and may consume
Copilot usage. Search results can include external, untrusted content.

To guard against DNS rebinding, the endpoint accepts only `localhost`,
`127.0.0.1` and `[::1]` Host headers by default. Requests without an Origin
are allowed for native clients; browser Origins are rejected unless explicitly
listed. Cross-site browser requests without Origin are also rejected when
Fetch Metadata is present. For a remote deployment, configure the exact hosts
and trusted browser origins in `config.yaml`, and enable user-token auth:

```yaml
copilot_mcp_allowed_hosts: ["localhost", "127.0.0.1", "[::1]", "gateway.example.com:443"]
copilot_mcp_allowed_origins: ["https://client.example.com"]
```

A host entry without a port permits any port; origins match scheme, host and
port. Wildcards are not supported. These settings apply only to this MCP route
and do not add CORS response headers.

### Microsoft Web IQ

All production Web IQ v3 services are exposed using the server-held API key:

- `POST /v3/search/web` - Web Search
- `POST /v3/search/videos` - Videos Search
- `POST /v3/browse` - direct URL content extraction
- `POST /v3/search/news` - News Search
- `POST /v3/search/images` - Images Search
- `POST /v3/search/classic` - multi-answer Classic Search
- `GET|POST|DELETE /v3/mcp` - Streamable HTTP MCP server (`web`, `videos`,
  `browse`, `news`, and `images` tools)

These are transparent proxies for the [official Microsoft Web IQ v3
APIs](https://webiq.microsoft.ai/documentation/). REST request bodies are
forwarded as the bytes the client sent, and upstream status, headers, and bodies
come back verbatim. MCP standard transport headers and the open-ended `Mcp-*`
namespace—including `Mcp-Method`, `Mcp-Name`, and `Mcp-Param-*`—are passed
through, while client authentication and hop-by-hop/framing headers are replaced
or dropped. A client written against `api.microsoft.ai` works by changing only
the base URL.

Enable them in `config.yaml`:

```yaml
enable_webiq: true
webiq_api_key: "YOUR_WEB_IQ_KEY"
webiq_base_url: "" # optional all-service upstream override
webiq_timeout: 30
webiq_browse_timeout: 120
webiq_classic_timeout: 60
webiq_mcp_timeout: 120
webiq_mcp_max_concurrent_streams: 4
log_webiq_requests: true
```

```bash
curl -X POST http://localhost:8313/v3/search/web \
  -H "content-type: application/json" \
  -d '{"query": "latest trends in LLM RAG", "maxResults": 10, "contentFormat": "passage"}'
```

An MCP client can use `http://localhost:8313/v3/mcp` without an `x-apikey`; the
proxy supplies its configured key. Configure `webiq_base_url` to override the
upstream origin for every service. The old `enable_webiq_search` name remains a
compatibility alias for `enable_webiq`. The legacy `webiq_endpoint` option still
overrides only Web Search; if it is not a standard `.../v3/search/web` URL, all
other services fail closed instead of silently falling through to production.
`webiq_timeout` covers ordinary REST searches and MCP connection setup; Browse
and Classic use their longer service-specific timeouts shown above. MCP GET is
an intentionally long-lived stream with no read timeout, while POST/DELETE use
`webiq_mcp_timeout`. At most `webiq_mcp_max_concurrent_streams` MCP responses
may occupy waitress threads at once; excess requests fail quickly with HTTP 503
and `Retry-After` instead of queueing behind streams. Keep this cap comfortably
below `server_threads`, or use an asynchronous server for high MCP concurrency.

What the proxy adds is key custody (`webiq_api_key` never leaves the server), the
optional user-token auth gate, and logging. It adds nothing to the search itself:

- **There are no server-side search settings.** Every parameter and every default
  is Microsoft's, including the defaults for what a request omits (`maxResults`
  10, `contentFormat` html, `maxLength` 10000). A server-side default would
  silently make this endpoint disagree with the API it claims to be. If you want
  passage format, ask for it in the request — that is what `/chat` and
  `scripts/webiq_search_demo.py` do.
- **There is no parameter whitelist and no local validation.** A parameter
  Microsoft adds tomorrow works here today, and an invalid request gets the
  authoritative upstream error instead of an imitation of it.
- **Errors and error headers are passed through too**, so `Retry-After` on a 429
  reaches the client that has to back off. Upstream credential failures surface
  as 503 because they concern this server's key, not the caller's token. A
  Browse 403 is preserved because Web IQ also uses it for blocked URLs and
  filtered content.
- **A client's own `x-apikey` is ignored**, never forwarded, and redacted before
  the request is logged. Searches always spend this server's key and quota.

The proxy never searches on a model's behalf. Clients declare the `webiq_search`
function tool, the model decides whether and what to search, and the client
executes the tool call against this endpoint; `/chat` does that automatically
when Web IQ is selected in the Search menu. That tool schema stays narrow (`query`,
`max_results`) on purpose — it is a prompt surface, not the API — so the client
is what turns those arguments into a full official request. See
`scripts/webiq_search_demo.py`.

Every REST call is written to `<ghc-api config dir>/webiq/YYYY-MM-DD.jl`
(`log_webiq_requests`, on by default) and
added to the shared request cache with a service-specific model name such as
`webiq_search`, `webiq_videos`, or `webiq_browse`. MCP calls are audited in both
places with HTTP/MCP method, name, status, duration, session IDs and user ID;
streaming MCP request and response bodies are never persisted.

### AnySearch

AnySearch is an independent second search provider alongside Web IQ:

All three documented REST endpoints are proxied:

| Endpoint | Purpose | Chat function tool |
| --- | --- | --- |
| [`POST /v1/search`](https://www.anysearch.com/docs/api-endpoints/v1-search) | Ranked search results | `anysearch_search` |
| [`POST /v1/extract`](https://www.anysearch.com/docs/api-endpoints/v1-extract) | Clean content from a public HTTP(S) URL | `anysearch_extract` |
| [`GET /v1/sub-domains`](https://www.anysearch.com/docs/api-endpoints/v1-sub-domains) | Search capability tags and parameter definitions | `anysearch_sub_domains` |

**`sub-domains` is a capability catalog, not DNS subdomain discovery.** Its
`domain` values are search categories such as `code` and `finance`, not website
hostnames. It consumes no search quota and does not count as search usage.

`/chat` offers **Off / Native / Web IQ / AnySearch** in its Search selector.
Existing Native/Web IQ preferences are migrated automatically. There is no
automatic provider fallback or simultaneous use of different providers.

Configure it in `config.yaml`, then restart ghc-api:

```yaml
enable_anysearch: true
# Choose one: inline anysearch_api_key, OR a private key file.
anysearch_api_key: ""
anysearch_api_key_file: "~/.config/ghc-api/secrets/anysearch_api_key"
anysearch_base_url: "https://api.anysearch.com"
anysearch_timeout: 30
anysearch_extract_timeout: 60
log_anysearch_requests: true
```

The key file contains only the key (a trailing newline is accepted); keep it
outside the repository with mode `0600`. It is read at startup, not automatically
created or discovered. A nonempty inline `anysearch_api_key` and a key file cannot
be configured together. Keys never appear in Chat template data or the runtime
config API. **A server-held key is required**: missing configuration returns 503,
never anonymous traffic. No automatic retries, redirects, or key registration.

```bash
curl -X POST http://localhost:8313/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Python asyncio TaskGroup documentation","max_results":5}'

curl -X POST http://localhost:8313/v1/extract \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/article"}'

curl 'http://localhost:8313/v1/sub-domains?domain=code&domain=finance'
```

With `enable_auth: true`, provide your **ghc-api user token**, not the provider
key, using `Authorization: Bearer <GHC_API_USER_TOKEN>`. Client credentials are
not forwarded to AnySearch. When auth is disabled, protect the server with an
appropriate network/reverse-proxy access boundary: callers spend its quota.

Native request bytes and normal responses are preserved, including `tag`,
`zone`, `language`, `params`, `format`, and future fields. The proxy inserts no
search defaults. `format: markdown` still returns a JSON envelope; result
`content` is Markdown. Retry-After and X-Request-ID survive ordinary responses.

Extract accepts exactly one JSON object with a nonempty `url` string: no unknown
or duplicate fields, valid UTF-8, at most 16 KiB, `application/json` with no
charset or UTF-8, and no Content-Encoding or `identity`. The proxy passes the
bytes and content headers unchanged; **upstream validates this strict contract**
and the public-URL policy. ghc-api never fetches the submitted URL locally.
Ordinary extraction failures, including 422 and `error_code`, are preserved.

For the capability catalog, repeat `domain` (`?domain=code&domain=finance`), not
`domains` or a comma-separated list. Upstream deduplicates repeated values and
returns an empty `data.domains` array for unknown domains. Query arguments are
preserved, except ghc-api's client `api_key` parameter is stripped before
forwarding or recording. All three endpoints require the server key and share
ghc-api's optional user-token gate, even though catalog lookup is quota-free.

Documented security exceptions:

- Upstream 401/403 become safe 503 errors about the **server's** credentials/access.
- **Every 402 body is replaced** with a fixed quota error, retaining only safe
  request-ID metadata. AnySearch may include generated credentials in 402s;
  originals never reach logs, request caches, or clients.
- Upstream redirects become safe 502 errors instead of being followed.
- Timeout is 504; other network failure is 502. No exception details are exposed.

Selecting AnySearch in Chat declares all three tools. The model can discover
capabilities, search with a returned tag and its required params, then extract a
source before answering. `anysearch_search` accepts `query`, `max_results` and
optional `tag`, `params`, `zone`, `language`, `format`; `anysearch_extract` takes
`url`; `anysearch_sub_domains` takes a `domain` array. Tools execute client-side
through Chat Completions, Responses, or Messages tool results, not by injecting
hidden server-side searches into LLM requests. Native upstream `web_search`
tools are unchanged.

The shared limit is three tool rounds per user turn, then a forced-answer round.
The UI defaults to five search results and Markdown, clips search content to
3000 characters, snippets to 1000, and extracted content to 12000, marking
truncation. These are client context policies, not native API defaults. Web
content is labeled untrusted and citation URLs survive. Catalog metadata does
not create fake webpage citations. Failures become safe tool outputs;
cancellation propagates, and unknown or unselected tools cannot execute.

Requests appear in the shared request browser/statistics as `anysearch_search`,
`anysearch_extract`, or `anysearch_sub_domains`, with zero LLM tokens. Capability
lookups have separate counters and `uses_search_quota: false`; they do not
increment search counters. Safe daily audit records go to
`<ghc-api config dir>/anysearch/YYYY-MM-DD.jl`; `log_anysearch_requests` controls
this dedicated file, not the shared cache. It can be toggled through
`/api/runtime-config`. Business failures and malformed successes are marked as
errors even if upstream used HTTP 200; the original HTTP contract is preserved.

`scripts/anysearch_search_demo.py` supports the original positional search query,
`--extract URL`, or repeated `--domain code --domain finance`. Use `--params` with
a JSON object for tagged searches, and `GHC_API_TOKEN` for optional ghc-api user
authentication. These are the three REST APIs; an AnySearch MCP proxy is not
provided. See the
[design and security decision](docs/decisions/ANYSEARCH_SEARCH_API.md) for details.

### Configured Upstream Proxy

Optional private upstream profiles expose isolated routes without changing the existing Copilot endpoints:

- `POST /proxy/<profile>/v1/responses`
- `POST /proxy/<profile>/v1/chat/completions`
- `POST /proxy/<profile>/v1/messages`
- `GET /proxy/<profile>/v1/models`
- `GET /proxy/<profile>/v1/models/<model_id>` - Model metadata using the same schema as `/v1/models`
- `GET /proxy/models` - First-party model catalog used by the built-in Chat page

Configured models are selectable from `/chat` and participate in the same request cache, request browser, token statistics, per-user usage reporting, and persisted request-file statistics as existing endpoints. Configuration lives in a separate private `upstream-proxies.yaml` file and supports independent upstream authentication, profile/API/model headers, public-to-upstream model mapping, and response-header affinity persistence. See [Configured Upstream Proxy](UPSTREAM_PROXY.md).

### Dashboard & Monitoring

- `GET /` - Web dashboard with statistics
- `GET /live` - Live throughput page: tokens/second and TTFT per model for the current run
- `GET /api/live-stats?window=5m|15m|1h|6h|24h|all&user=<id>` - Live throughput JSON, including in-flight requests
- `GET /requests` - Request browser page
- `GET /request-stats` - Multi-file persisted request statistics page
- `GET /request-perf` - Historical performance dashboard over the same file indexes
- `GET /api/request-stats/files` - List daily request files and index state without scanning contents
- `POST /api/request-stats/jobs` - Start an asynchronous job for selected files (`kind`: `statistics` by default, or `performance`)
- `GET /api/request-stats/jobs/<id>` - Read job progress and completed statistics
- `POST /api/request-stats/jobs/<id>/cancel` - Cancel an active statistics job
- `GET /api/request-stats/datasets/<id>/requests` - Paginate requests contributing to a selected histogram bucket
- `GET /request-file-detail` - Stable historical request detail page
- `GET /api/request-stats/request-detail` - Read and hash-verify one indexed JSONL request by file offset
- `GET /api/runtime-config` - Read in-memory runtime config
- `POST /api/runtime-config` - Update in-memory runtime config (no file write)
- `GET /api/stats` - JSON statistics endpoint
- `GET /api/requests` - Paginated list of recent requests (`search=` filters by model/endpoint)
- `GET /api/requests/search` - Full-text search in persisted request/response bodies (`q=`, `hours=` default 24, 0 = all retained days)
- `GET /api/request/<id>` - Full request record, read from the request log (`file`/`offset`/`length` from a search hit locate requests no longer in the list)
- `GET /api/request/<id>/request-body` - Request body only
- `GET /api/request/<id>/response-body` - Response body only
- `GET /api/config-manager/status` - Config manager status and diff info
- `POST /api/config-manager/install-tools` - Install Codex/Claude/Copilot CLI
- `POST /api/config-manager/sync-to-onedrive` - Sync local config to OneDrive
- `POST /api/config-manager/sync-from-onedrive` - Copy OneDrive config to local machine with backups
- `GET /api/config-manager/token-usage?range=all|day|week|month` - Cross-machine token usage overview
- `GET /api/config-manager/config-hashes` - Config hash overview for shared OneDrive and each machine (with create time)

### User Authentication

Active only when `enable_auth: true`. See [User-Token Authentication](#user-token-authentication-optional) above.

- `GET /signup` - Self-signup form (public)
- `POST /signup` - Create a pending user, return token (public)
- `GET /api/users-list` - User list without tokens, for filter dropdowns (public)
- `GET /api/users` - Full user list including tokens (admin: gate behind reverse proxy)
- `POST /api/users/<user_id>/approve` - Mark a pending user as approved (admin)
- `POST /api/users/<user_id>/revoke` - Revoke an approved user (admin)
- `DELETE /api/users/<user_id>` - Remove a user from the registry (admin)

Per-user filtering is also available on existing endpoints via the `?user=<user_id>` query parameter: `/api/stats`, `/api/requests`, `/api/requests/search`, `/api/config-manager/token-usage`.

### Code Agent (ACP)

- `GET /agent` - Code agent interaction page
- `POST /api/agent/sessions` - Create a new agent session
- `GET /api/agent/sessions` - List sessions (paginated, filterable by machine)
- `GET /api/agent/sessions/<id>` - Get session detail with message history
- `POST /api/agent/sessions/<id>/prompt` - Send a prompt (returns SSE stream)
- `POST /api/agent/sessions/<id>/cancel` - Cancel the current prompt
- `DELETE /api/agent/sessions/<id>` - Terminate a session
- `GET /api/agent/machines` - List available machine names
- `GET /api/agent/workdirs` - List recent working directories

## Example Usage

### With OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8313/v1",
    api_key="not-needed"  # Token is managed by the proxy
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

### With Anthropic Python SDK

```python
import anthropic

client = anthropic.Anthropic(
    base_url="http://localhost:8313",
    api_key="not-needed"  # Token is managed by the proxy
)

message = client.messages.create(
    model="claude-sonnet-4",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}]
)
print(message.content[0].text)
```

### With cURL

```bash
# Chat completions
curl http://localhost:8313/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# List models
curl http://localhost:8313/v1/models
```

## Dashboard

Access the web dashboard at `http://localhost:8313/` to:

- View overall statistics (total requests, data transfer)
- See per-model usage statistics
- See per-endpoint analytics
- Browse recent requests
- View detailed request/response bodies
- Use Live Throughput (`/live`) to see what is running right now and why it feels slow (see [Live Throughput](#live-throughput))
- Use Request Stats (`/request-stats`) to multi-select persisted daily files, compare overall/model/response-code distributions, click histogram buckets for matching requests, and open hash-verified historical details
- Use Historical Performance (`/request-perf`) for cross-day speed, timing, context, upstream and slowdown comparisons without loading per-request datasets
- Use Code Agent Manager to:
  - Install code-agent CLIs
  - Sync config files to/from OneDrive
  - See config mismatch alerts
  - View token usage overview by machine/model with time-range and machine filters
  - View config hash overview by machine and shared OneDrive hash with create times
- Use Code Agent page (`/agent`) to:
  - Create interactive sessions with Claude Code, Codex, or Copilot CLI
  - Send prompts and receive real-time streaming responses (text, tool calls, thinking)
  - Toggle verbose mode for detailed tool inputs/outputs, stdout/stderr, and token usage
  - Browse sessions across machines via OneDrive
  - Resume viewing past session history

### Shared navigation

Every page renders the same top bar from `ghc_api/static/nav.js` and `nav.css`, so a new page appears in the nav everywhere at once instead of only where someone remembered to add a link. Frequent destinations (Dashboard, Live Throughput, Request Browser, Chat, Code Agent Manager) sit inline; occasional ones (Runtime Config Override, Code Agent, Request Stats, Historical Performance, and the raw JSON stats endpoints) live behind the **Other** menu.

A template only declares its title and any page-specific buttons:

```html
<nav class="navbar" id="app-nav" data-title="Request Browser">
    <template id="nav-extras">
        <button onclick="refreshRequests()">Refresh</button>
    </template>
</nav>
<script src="{{ url_for('static', filename='nav.js') }}"></script>
```

The active entry is derived from the current path (`data-active="/request-stats"` overrides it for detail pages), and the measured bar height is published as the `--nav-height` CSS variable for the full-height pages. "Runtime Config Override" opens the modal in place on the dashboard and links to `/#runtime-config` from anywhere else.

## Production deployment

When you expose ghc-api beyond `localhost` (sharing a single instance with other people, putting it on a VPS, etc.), put a reverse proxy in front to authenticate admin paths. ghc-api intentionally does **not** authenticate dashboard pages or admin APIs at the Flask layer — that responsibility is delegated to your reverse proxy.

### Path classification

| Category | Paths | How to gate |
|---|---|---|
| **Public — LLM & Web IQ API** | `POST /v1/chat/completions`, `/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, `/responses`, `/v1/embeddings`, `/embeddings`, `/v1/systemone`, `/systemone`, `/v1/decisions`, `/decisions`, `/v1/images/generations`, `/images/generations`, `/v1/images/edits`, `/images/edits`; all Web IQ routes listed above under `/v3/`; configured `/proxy/<profile>/v1/responses`, `/proxy/<profile>/v1/chat/completions`, `/proxy/<profile>/v1/messages`; `GET /v1/models`, `/models`, `/v1/models/<model_id>`, `/models/<model_id>`, `/v1/models/full/`, `/models/full/`, `/proxy/<profile>/v1/models`, `/proxy/<profile>/v1/models/<model_id>` | No basic-auth (clients send `Authorization: Bearer <user-token>`); ghc-api's own middleware checks the user token when `enable_auth=true` |
| **Public — signup** | `GET /signup`, `POST /signup`, `GET /api/users-list` (token-redacted) | No basic-auth — anyone may request an account |
| **Admin — user mgmt** | `GET /api/users`, `POST /api/users/<id>/approve`, `POST /api/users/<id>/revoke`, `DELETE /api/users/<id>` | basic-auth — `GET /api/users` returns plaintext tokens |
| **Admin — config & data** | `POST /api/runtime-config`, `POST /api/config-manager/install-tools`, `POST /api/config-manager/sync-to-onedrive`, `POST /api/config-manager/sync-from-onedrive` | basic-auth — affect global state |
| **Admin — dashboard & inspection** | `GET /`, `/live`, `/requests`, `/request-stats`, `/request-perf`, `/request-file-detail`, `/code-agent-manager`, `/chat`, `/agent`, all `/api/request-stats/*`, `GET /api/stats`, `/api/live-stats`, `/api/requests*`, `/api/request/<id>*`, `/api/config-manager/*`, `/api/agent/*` | basic-auth — request data and usage aggregates may expose other users' activity |

### Sample nginx config

Default-deny strategy: protect everything with basic-auth, then explicitly allow the public paths.

```nginx
server {
    listen 443 ssl http2;
    server_name ghc.example.com;

    # ssl_certificate / ssl_certificate_key go here
    client_max_body_size 50m;         # Image-edit uploads

    # Default for the whole server: admin basic-auth required.
    auth_basic "ghc-api admin";
    auth_basic_user_file /etc/nginx/ghc-api.htpasswd;

    # ---- Public: LLM API (auth is enforced by ghc-api itself via user tokens) ----
    location /v1/ {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
        proxy_buffering off;          # SSE / streaming responses
        proxy_read_timeout 1200s;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
    # Aliases without the /v1 prefix
    location ~ ^/(chat/completions|responses|embeddings|systemone|decisions|images|models)(/|$) {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
        proxy_buffering off;
        proxy_read_timeout 1200s;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }

    # Web IQ REST and MCP routes use the same client bearer-token model.
    # Buffering must be off because /v3/mcp may return an SSE stream.
    location ^~ /v3/ {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
        proxy_buffering off;
        proxy_read_timeout 1200s;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }

    # Configured upstream proxy routes use the same client bearer-token model.
    location ^~ /proxy/ {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
        proxy_buffering off;
        proxy_read_timeout 1200s;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }

    # ---- Public: signup page and token-redacted user list ----
    location = /signup {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
    }
    location = /api/users-list {
        auth_basic off;
        proxy_pass http://127.0.0.1:8313;
    }

    # ---- Everything else: admin basic-auth applies ----
    location / {
        proxy_pass http://127.0.0.1:8313;
        proxy_buffering off;
        proxy_read_timeout 1200s;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

Create the password file (use bcrypt via `-B`):

```bash
sudo htpasswd -cB /etc/nginx/ghc-api.htpasswd admin
# add more admins later without -c:
sudo htpasswd -B /etc/nginx/ghc-api.htpasswd alice
```

### Critical caveats

- **Never apply `auth_basic` to LLM API paths.** Clients like Codex, Claude Code, and the OpenAI SDK send `Authorization: Bearer <token>`, not HTTP basic. nginx would 401 the request before ghc-api ever sees it.
- **Always set `proxy_buffering off;` and a long `proxy_read_timeout`** for any location that forwards LLM or MCP traffic — otherwise streamed responses stall or get truncated. MCP SSE responses also set `X-Accel-Buffering: no` and `Cache-Control: no-cache` defensively.
- **The two `Authorization` schemes don't conflict**: basic-auth lives in admin `location` blocks (`Authorization: Basic ...`), user tokens live in LLM `location` blocks (`Authorization: Bearer ...`). They never coexist on the same request.
- **For local-only single-user use without nginx**, bind ghc-api to localhost so the admin endpoints aren't reachable from the network: `ghc-api --enable-auth -a 127.0.0.1`.

## Large conversations and upstream errors

If a model returns an invalid request error after a long session, check its input
token limit and the latest request's token usage in the request dashboard. Compact
the conversation in the client or start a new session if it exceeds the model's
context window. Request body size and input tokens are different limits.

A configured upstream may return HTTP 413 for its own limits, including prompt
data protection scans. Some clients display a generic request size limit for
every 413; inspect the request's response body in `/requests` for the upstream's
actual reason. Reducing the conversation may help; changing that scan limit
requires configuration of the upstream service.

## Architecture

- **Modular Design**: Organized into separate modules for maintainability
  - `main.py` - Entry point and configuration loading
  - `app.py` - Flask application factory
  - `config.py` - Configuration constants and model mappings
  - `cache.py` - Request caching and statistics
  - `translator.py` - OpenAI/Anthropic format translation
  - `streaming.py` - Streaming response handling
  - `token_manager.py` - GitHub token management
  - `routes/` - API endpoint handlers (openai, anthropic, dashboard, agent)
  - `acp/` - Agent Client Protocol implementation (JSON-RPC 2.0 over subprocess stdio)
- **Thread-Safe Caching**: Uses threading locks for concurrent access
- **Memory-Based Storage**: No external database dependencies
- **RESTful API Design**: Follows REST conventions

## License

MIT License
