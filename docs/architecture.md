# Architecture

ghc-api runs as a single Flask process (served by waitress in normal mode).
Every LLM request flows through three layers:

```text
routes/   parse request, apply protocol-wide rewrites, select_path()
   |
   v
paths/    one handler per (client protocol x upstream protocol) path
   |      inherits non-streaming orchestration & retries from lib/handler.py
   |      and delegates format conversion to bridges/
   v
lib/      upstream.py (HTTP + retries + token refresh), handler.py,
          request_record.py, models.py, http.py, audit_log.py
```

## Where to make changes

To change one LLM path, touch at most its bridge file and its path file.
Bridges are pure translators and streaming state machines with no dependency on
Flask, `requests`, or the request cache.

| Client endpoint | Upstream endpoint | Path handler | Pure bridge | SSE handler |
|---|---|---|---|---|
| `POST /v1/messages` | Copilot `/v1/messages` | `ghc_api/paths/messages_direct.py` | — | `ghc_api/sse/anthropic_direct.py` (+ `tool_call_recovery.py`) |
| `POST /v1/messages` | Copilot `/chat/completions` | `ghc_api/paths/messages_via_chat.py` | `ghc_api/bridges/messages_via_chat.py` (+ `copilot_chat_compat.py`) | inline in path |
| `POST /v1/messages` | Copilot `/v1/responses` | `ghc_api/paths/messages_via_responses.py` | `ghc_api/bridges/messages_via_responses.py` (`anthropic_responses.py`, `compat_profiles.py`, `reasoning_carrier.py`) | `ghc_api/sse/anthropic_responses.py` |
| `POST /v1/chat/completions` | Copilot `/chat/completions` | `ghc_api/paths/chat_direct.py` | — | inline in path |
| `POST /v1/chat/completions` | Copilot `/v1/responses` | `ghc_api/paths/chat_via_responses.py` | `ghc_api/bridges/chat_via_responses.py` | inline in path |
| `POST /v1/responses` | Copilot `/v1/responses` | `ghc_api/paths/responses_direct.py` | — | `ghc_api/sse/openai_responses.py` |
| `POST /v1/responses` (Gemini) | Copilot `/chat/completions` | `ghc_api/paths/responses_via_chat.py` | `ghc_api/bridges/responses_via_chat.py` (+ `copilot_chat_compat.py`) | reuses `OpenAIResponsesStreamHandler` |

Path selection lives in two plain functions:

- `ghc_api/routes/anthropic.py`: `select_path(translated_model)` -> `"direct" | "responses" | "chat"`
- `ghc_api/routes/openai.py`: `select_chat_path(translated_model)` and `select_responses_path(translated_model)`

## Other top-level areas

| Directory / file | Responsibility |
|---|---|
| `ghc_api/settings.py` | Single source of truth for `config.yaml`: validation, default template rendering, `/api/runtime-config`, and `docs/configuration.md` generation. |
| `ghc_api/lib/` | Shared building blocks: `upstream.py` (Copilot HTTP, retries, token refresh, GHE endpoint resolution), `models.py` (catalog and capability queries), `handler.py` (`PathHandler` base class), `request_record.py`, `responses_tools.py`, `image_trim.py`, `encrypted_content.py`, `orphaned_tools.py`, `http.py`, `audit_log.py`. |
| `ghc_api/sse/` | `SSEStreamHandler` base class, `keepalive.py`, and protocol-specific SSE stream handlers. |
| `ghc_api/search/webiq/` | Self-contained Microsoft Web IQ proxy (`client.py`, `routes.py`, `log.py`). |
| `ghc_api/search/anysearch/` | Self-contained AnySearch proxy (`client.py`, `routes.py`, `log.py`). No dependency on Web IQ. |
| `ghc_api/proxy/` | Self-contained configured upstream proxies (`config.py`, `auth.py`, `affinity.py`, `quota.py`, `client.py`, `sse_*.py`). |
| `ghc_api/anthropic_web_search_fallback.py` | Opt-in external search fallback when Copilot rejects Anthropic's `web_search` tool (distinct from the search proxies). |
| `ghc_api/routes/` | Flask blueprints: `anthropic.py`, `openai.py`, `images.py`, `proxy.py`, `copilot_search.py`, `auth.py`, `dashboard.py`, `agent.py`. |
| `ghc_api/acp/` | Agent Client Protocol client for `/agent`. |
| `ghc_api/cache.py`, `request_log.py`, `request_file_stats.py`, `perf_stats.py`, `billing.py` | Request log, in-memory metadata index, statistics, live throughput, and billing. |

## Test seam and invariants

- Tests stub Copilot via `ghc_api.lib.upstream` (e.g. `upstream.post`). All LLM
  paths call `upstream` through the module (`from ..lib import upstream`) so
  patches reach every path.
- `tests/conftest.py` blocks non-loopback network connections automatically so
  stale patches cannot leak real requests.
- `tests/test_settings.py` verifies that `docs/configuration.md` matches
  `ghc_api/settings.py` and that the generated default `config.yaml` round-trips
  cleanly with zero warnings.
- `tests/test_architecture_boundaries.py` enforces module boundaries (bridges do
  not import Flask/`requests`/cache; `search/anysearch` does not import
  `search/webiq`; `routes/` do not call `requests` directly).
