# Configuration

## Config directory

ghc-api keeps its configuration and data in one directory:

| Platform | Directory |
|---|---|
| Windows | `%APPDATA%\ghc-api` |
| Other | `~/.ghc-api` |

Set `GHC_API_CONFIG_DIR` to use another directory.

| File | Contents |
|---|---|
| `config.yaml` | Server settings, described below |
| `github_token.txt` | The saved GitHub token |
| `upstream-proxies.yaml` | Optional [upstream proxy profiles](features/upstream-proxy.md) |
| `requests/YYYY-MM-DD.jl` | The [request log](features/dashboard.md#request-log). This is the only copy of request and response bodies. |
| `webiq/`, `anysearch/` | Search audit logs |
| `error.log` | Copilot token refresh failures |
| `users.json` | The user-token registry, when OneDrive is not used |
| `sessions/`, `workdirs.json` | Code agent sessions, when OneDrive is not used |

## Command line

```text
ghc-api [-p PORT] [-a ADDRESS] [--enable-auth | --no-enable-auth]
ghc-api --config | --ghe-endpoint HOST | --github-device-login | --delete-github-token
```

| Option | Effect |
|---|---|
| `-p`, `--port` | Port to listen on. Overrides `port`. |
| `-a`, `--address` | Address to listen on. Overrides `address`. |
| `--enable-auth`, `--no-enable-auth` | Override `enable_auth`. |
| `-c`, `--config` | Write a commented default `config.yaml` if none exists, then exit. |
| `--ghe-endpoint HOST` | Configure GitHub Enterprise Cloud endpoints, then exit. |
| `--github-device-login` | Sign in with Device Flow, replace the saved token, then exit. |
| `--delete-github-token` | Delete `github_token.txt`, then exit. |
| `-v`, `--version` | Print the version. |

## GitHub sign-in

ghc-api takes the GitHub token from the first of:

1. The `GITHUB_TOKEN` environment variable.
2. `github_token.txt` in the config directory.
3. Interactive GitHub Device Flow. The resulting token is saved to
   `github_token.txt`.

`GITHUB_TOKEN` keeps taking priority after `--delete-github-token`, because
that command only deletes the file. The Code Agent Manager page shows the
latest Copilot token refresh and can start a new Device Flow; the device code
and the token stay on the server.

### GitHub Enterprise Cloud

For GitHub Enterprise Cloud with data residency, configure both upstream
endpoints with one command:

```bash
ghc-api --ghe-endpoint https://octocorp.ghe.com
```

`HOST` may be the tenant host, the API host, or the Copilot API host, with or
without `https://`. The command writes these two settings into `config.yaml`
and keeps the rest of the file, including comments:

```yaml
github_api_base_url: "https://api.octocorp.ghe.com"
copilot_api_base_url: "https://copilot-api.octocorp.ghe.com"
```

Device Flow signs in through the tenant host, derived by removing `api.` from
`github_api_base_url`. Restart the server after switching, and run
`ghc-api --github-device-login` if the tenant needs a different token. Invalid
or non-HTTPS GHE URLs are rejected rather than falling back to github.com.

## config.yaml

`ghc-api --config` writes a commented default file. ghc-api reads it at
startup; restart the server after editing it. If the file cannot be applied,
the server refuses to start rather than run with part of it.

The dashboard's **Runtime Config Override** (`/api/runtime-config`) changes a
subset of settings in memory only. The changes are lost on restart.

<!-- BEGIN GENERATED SETTINGS -->

### Server

| Key | Default | Meaning |
|---|---|---|
| `address` | `localhost` | Listen address. |
| `port` | `8313` | Listen port. |
| `debug` | `false` | `true` uses the Werkzeug development server with auto-reload. It has no HTTP keep-alive, so browser requests can hang; keep `false` for normal use. |
| `server_threads` | `16` | Worker threads (minimum 4). Each streaming request holds one thread for its lifetime, so this bounds concurrent streams. |

### Copilot account

| Key | Default | Meaning |
|---|---|---|
| `account_type` | `individual` | `individual`, `business`, or `enterprise`. Selects the Copilot API host. |
| `github_api_base_url` | `""` | GitHub API override (for GitHub Enterprise Cloud, use `ghc-api --ghe-endpoint`). |
| `copilot_api_base_url` | `""` | Copilot API override. |
| `vscode_version` | `1.93.0` | Used only in request headers. |
| `api_version` | `2025-04-01` | Used only in request headers. |
| `copilot_version` | `0.26.7` | Used only in request headers. |

### Models

| Key | Default | Meaning |
|---|---|---|
| `model_mappings` | Claude aliases such as `opus` and `claude-opus-4-8` | Rename incoming model ids. `exact` entries match the whole id; `prefix` entries match the start of it. If set, replaces the built-in mappings. |
| `chat_completions_model_support` | prefixes `gpt-`, `mai-code-` | Models to advertise as supporting `/v1/chat/completions` even when Copilot's metadata omits it. Such a model without a native Chat endpoint is served through Responses. |

### Request rewriting

| Key | Default | Meaning |
|---|---|---|
| `system_prompt_remove` | `[]` | Strings removed from system prompts on `/v1/messages`. |
| `tool_result_suffix_remove` | `[]` | Strings removed from the end of tool results on `/v1/messages`. |
| `system_prompt_add` | `[]` | Strings appended to system prompts on `/v1/messages`, one paragraph each. |
| `auto_trim_excess_prompt_images` | `false` | Replace the oldest images above a model's `max_prompt_images` with a text placeholder. Lossy. |
| `enable_tool_call_recovery` | `false` | On native `/v1/messages` streams, recover tool calls that Copilot leaks as plain text. |

### Anthropic Messages through Responses

| Key | Default | Meaning |
|---|---|---|
| `anthropic_responses_compat_enabled` | `true` | Serve `/v1/messages` for Responses-only models through Responses. `false` uses the Chat Completions translation instead. |
| `anthropic_responses_wire_profile` | `copilot_responses_lite` | Default Responses request dialect (`public_responses`, `copilot_public_responses`, or `copilot_responses_lite`). |
| `anthropic_responses_model_profiles` | `gpt-5.6-sol`, `grok-*` | Per-model dialect overrides. A key ending in `*` is a prefix; the longest match wins. |

### Upstream reliability

| Key | Default | Meaning |
|---|---|---|
| `max_connection_retries` | `3` | Retries after an upstream connection error or timeout. `0` disables them. |
| `upstream_read_timeout` | `1800` | Seconds before an upstream request times out. |
| `sse_keepalive_interval` | `30` | Send a keepalive to a streaming client after this many idle seconds. `0` disables keepalives. |
| `responses_pre_header_grace` | `0.5` | Seconds a streaming Responses request waits for upstream headers before it commits to streaming. Clamped to 0-5. |
| `enable_responses_early_failure_retry` | `true` | Retry a Responses stream that fails before any output. |
| `auto_remove_encrypted_content_on_parse_error` | `false` | When Responses cannot decrypt encrypted content in the input, remove it and retry once. Lossy. |

### Request log and dashboard

| Key | Default | Meaning |
|---|---|---|
| `request_log_retention_days` | `7` | Days to keep `requests/YYYY-MM-DD.jl`. `0` keeps them forever. |
| `cache_max_entries` | `1000` | Recent requests listed by the dashboard from memory. |
| `perf_sample_capacity` | `2000` | Finished requests kept for the `/live` throughput page. |
| `session_flush_interval` | `5` | Seconds between writes of buffered code agent session updates. |

### Users and OneDrive

| Key | Default | Meaning |
|---|---|---|
| `enable_auth` | `false` | Require an approved user token on the API routes. |
| `disable_onedrive_access` | `true` | Skip all OneDrive detection, config sync, and shared reads. |

### Search

| Key | Default | Meaning |
|---|---|---|
| `enable_web_search_proxy` | `false` | On `/v1/messages`, fall back to `web_search_proxy_endpoint` when Copilot rejects Anthropic's `web_search` tool. |
| `web_search_proxy_endpoint` | `""` | URL of the fallback search service (for example `http://127.0.0.1:5002`). |
| `copilot_mcp_allowed_hosts` | `localhost`, `127.0.0.1`, `[::1]` | Host headers accepted by `/v1/copilot/mcp`. |
| `copilot_mcp_allowed_origins` | `[]` | Browser origins accepted by `/v1/copilot/mcp`. |
| `enable_webiq` | `false` | Enable the Microsoft Web IQ v3 REST and MCP proxy. |
| `webiq_api_key` | `""` | Server-held Microsoft Web IQ API key. |
| `webiq_base_url` | `""` | Upstream origin override for all Web IQ routes. Empty uses `https://api.microsoft.ai`. |
| `webiq_timeout` | `30` | Read timeout (seconds) for Web IQ REST searches. |
| `webiq_browse_timeout` | `120` | Read timeout (seconds) for Web IQ Browse. |
| `webiq_classic_timeout` | `60` | Read timeout (seconds) for Web IQ Classic Search. |
| `webiq_mcp_timeout` | `120` | Read timeout (seconds) for Web IQ MCP POST/DELETE. |
| `webiq_mcp_max_concurrent_streams` | `4` | Maximum concurrent Web IQ MCP responses. |
| `log_webiq_requests` | `true` | Append Web IQ audit records to `webiq/YYYY-MM-DD.jl`. |
| `enable_anysearch` | `false` | Enable the AnySearch REST proxy. |
| `anysearch_api_key` | `""` | Inline AnySearch API key (set this or `anysearch_api_key_file`, not both). |
| `anysearch_api_key_file` | `""` | Path to a file containing the AnySearch API key. |
| `anysearch_base_url` | `https://api.anysearch.com` | Upstream AnySearch API origin. |
| `anysearch_timeout` | `30` | Read timeout (seconds) for AnySearch search and sub-domains. |
| `anysearch_extract_timeout` | `60` | Read timeout (seconds) for AnySearch extract. |
| `log_anysearch_requests` | `true` | Append AnySearch audit records to `anysearch/YYYY-MM-DD.jl`. |

### Deprecated settings

| Key | Replacement |
|---|---|
| `save_request_to_file` | `request_log_retention_days`. Without it, `true` means `0` (keep forever) and `false` means 7 days. It no longer turns logging off. |
| `cache_max_request_size` | None. Ignored; finished requests no longer hold bodies in memory. |
| `enable_webiq_search` | `enable_webiq`. |
| `webiq_endpoint` | `webiq_base_url`. |
| `anthropic_responses_replay_*` | None. Ignored; reasoning is carried in `thinking.signature`. |
| `anthropic_responses_compat_mode` | None. Ignored; inexact conversions are always reported as warnings. |

<!-- END GENERATED SETTINGS -->

## Environment variables

| Variable | Effect |
|---|---|
| `GITHUB_TOKEN` | GitHub token. Takes priority over `github_token.txt`. |
| `GHC_API_CONFIG_DIR` | Config directory. |
| `GHC_API_PROXY_CONFIG` | Path of `upstream-proxies.yaml`. |
| `GHC_API_PROXY_AFFINITY_FILE` | Path of the upstream proxy affinity store. |
| `CLAUDE_ACP_BINARY`, `CODEX_ACP_BINARY`, `COPILOT_CLI_BINARY` | Code agent executables. |
