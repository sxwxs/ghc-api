# API reference

Every route ghc-api exposes. The OpenAI routes also answer without the `/v1`
prefix (`/chat/completions`, `/responses`, `/embeddings`, `/systemone`,
`/decisions`, `/images/...`, `/models...`). When
[user tokens](deployment.md#user-tokens) are on, the API routes require one;
the dashboard and admin routes do not check tokens.

## LLM APIs

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI Chat Completions. See [compatibility](compatibility.md#v1chatcompletions). |
| POST | `/v1/responses` | OpenAI Responses. See [compatibility](compatibility.md#v1responses). |
| POST | `/v1/messages` | Anthropic Messages. See [compatibility](compatibility.md#v1messages). |
| POST | `/v1/messages/count_tokens` | Anthropic token counting. Forwarded to Copilot's `/v1/messages/count_tokens`; if Copilot fails, ghc-api returns a local tiktoken estimate instead. For non-Claude models Copilot's count is character-based (about 3.5 characters per token), not a real tokenizer count. |
| POST | `/v1/embeddings` | OpenAI Embeddings. |
| POST | `/v1/images/generations`, `/v1/images/edits` | See [Images](features/images.md). |
| POST | `/v1/systemone`, `/v1/decisions` | See [Decision models](features/decision-models.md). |

## Models

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/models` | Available models with token limits and capabilities. |
| GET | `/v1/models/<model_id>` | One model, the same object as its list entry. |
| GET | `/v1/models/full/` | The full upstream model catalog. |
| POST | `/v1/models/full/refresh` | Fetch the catalog from Copilot again and return it. |

Unknown metadata is `null`. See [Model metadata](features/model-metadata.md) for the
schema.

## Search

| Method | Path | Notes |
|---|---|---|
| GET, POST, DELETE | `/v1/copilot/mcp` | [Copilot web search MCP](features/copilot-web-search-mcp.md) |
| POST | `/v3/search/web`, `/v3/search/videos`, `/v3/search/news`, `/v3/search/images`, `/v3/search/classic`, `/v3/browse` | [Web IQ](features/webiq.md) |
| GET, POST, DELETE | `/v3/mcp` | Web IQ MCP server |
| POST | `/v1/search`, `/v1/extract` | [AnySearch](features/anysearch.md) |
| GET | `/v1/sub-domains` | AnySearch capability catalog |

## Configured upstream proxies

See [Upstream proxies](features/upstream-proxy.md).

| Method | Path |
|---|---|
| POST | `/proxy/<profile>/v1/responses`, `/proxy/<profile>/v1/chat/completions`, `/proxy/<profile>/v1/messages`, `/proxy/<profile>/v1/systemone` |
| GET | `/proxy/<profile>/v1/models`, `/proxy/<profile>/v1/models/<model_id>` |
| GET | `/proxy/models`: the catalog of all profiles, used by `/chat` |

## Web UI

| Path | Page |
|---|---|
| `/` | Dashboard: totals, per-model and per-endpoint statistics |
| `/chat` | Built-in chat, image, and decision client |
| `/requests` | Request browser |
| `/live` | Live throughput for the current run |
| `/request-stats` | Statistics over the daily request log files |
| `/request-perf` | Historical performance |
| `/request-file-detail` | One request from a log file |
| `/code-agent-manager` | Code agent install, config sync, users, token usage |
| `/agent` | Code agent sessions |
| `/signup` | User token signup |

See [Dashboard and request log](features/dashboard.md) and
[Code agents](features/code-agents.md).

## Dashboard APIs

Requests and statistics:

| Method | Path | Notes |
|---|---|---|
| GET | `/api/stats` | Request statistics. `?user=` filters by user. |
| GET | `/api/live-stats` | Live throughput, including running requests. `?window=5m\|15m\|1h\|6h\|24h\|all`, `?user=`. |
| GET | `/api/requests` | Recent requests, paginated. `?search=` filters by model or endpoint. |
| GET | `/api/requests/search` | Full-text search in the request log. `?q=`, `?hours=` (default 24, `0` for all retained days). |
| GET | `/api/request/<id>` | One full request record, read from the request log. |
| GET | `/api/request/<id>/request-body`, `/api/request/<id>/response-body` | Request or response body only. |

Request log statistics (see [dashboard](features/dashboard.md#request-statistics)):

| Method | Path | Notes |
|---|---|---|
| GET | `/api/request-stats/files` | Daily log files and their index state. |
| POST | `/api/request-stats/jobs` | Start a job: `{"files": [...], "kind": "statistics" \| "performance"}`. |
| GET | `/api/request-stats/jobs/<id>` | Job progress and result. |
| POST | `/api/request-stats/jobs/<id>/cancel` | Cancel a job. |
| GET | `/api/request-stats/datasets/<id>/requests` | Requests in a selected histogram bucket. |
| GET | `/api/request-stats/request-detail` | One request by file offset, hash-verified. |

Configuration and accounts:

| Method | Path | Notes |
|---|---|---|
| GET, POST | `/api/runtime-config` | Read or change settings in memory. Not written to `config.yaml`. |
| GET | `/api/quota` | Upstream proxy quota ledgers and alerts. |
| GET | `/api/config-manager/status` | Config sync status and differences. |
| GET | `/api/config-manager/config-hashes` | Config hashes for OneDrive and each machine. |
| POST | `/api/config-manager/sync-to-onedrive`, `/api/config-manager/sync-from-onedrive` | Copy config files; overwritten files are backed up. |
| GET | `/api/config-manager/software-versions` | Installed code agent tools and versions. |
| POST | `/api/config-manager/install-tools` | Install Codex, Claude Code, or Copilot CLI. |
| GET | `/api/config-manager/token-status` | Copilot token refresh state and any active Device Flow. |
| POST | `/api/config-manager/github-device-login` | Start a GitHub Device Flow. |
| GET | `/api/config-manager/token-usage` | Token usage across machines. `?range=all\|day\|week\|month`, `?user=`. |
| GET | `/api/config-manager/billing` | Copilot billing overview. |
| GET, POST | `/api/config-manager/billing/prices` | Price catalog status and manual overrides. |
| DELETE | `/api/config-manager/billing/prices/<model>` | Remove a manual price override. |
| POST | `/api/config-manager/billing/prices/refresh` | Refresh the price catalog. |

## Users

Used only when user tokens are on. See [Deployment](deployment.md#user-tokens).

| Method | Path | Notes |
|---|---|---|
| GET, POST | `/signup` | Signup form; `POST` creates a pending user and returns the token once. |
| GET | `/api/users-list` | Known user ids, without tokens. |
| GET | `/api/users` | All users **with tokens**. Admin. |
| POST | `/api/users/<user_id>/approve`, `/api/users/<user_id>/revoke` | Admin. |
| DELETE | `/api/users/<user_id>` | Admin. |

## Code agents

| Method | Path | Notes |
|---|---|---|
| GET, POST | `/api/agent/sessions` | List sessions (paginated, `?machine=`) or create one. |
| GET, DELETE | `/api/agent/sessions/<id>` | Session with message history, or terminate it. |
| POST | `/api/agent/sessions/<id>/prompt` | Send a prompt; returns an SSE stream. |
| POST | `/api/agent/sessions/<id>/cancel` | Cancel the running prompt. |
| GET | `/api/agent/sessions/<id>/storage-path` | Where the session is stored. |
| GET | `/api/agent/machines` | Machines with sessions. |
| GET | `/api/agent/workdirs` | Recent working directories. |
