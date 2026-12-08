# Microsoft Web IQ

ghc-api proxies all [Microsoft Web IQ v3 APIs](https://webiq.microsoft.ai/documentation/)
with an API key held by the server:

| Route | Service |
|---|---|
| `POST /v3/search/web` | Web Search |
| `POST /v3/search/videos` | Videos Search |
| `POST /v3/search/news` | News Search |
| `POST /v3/search/images` | Images Search |
| `POST /v3/search/classic` | Classic Search (several answer types) |
| `POST /v3/browse` | Content of a given URL |
| `GET\|POST\|DELETE /v3/mcp` | Streamable HTTP MCP server with `web`, `videos`, `browse`, `news`, and `images` tools |

A client written for `api.microsoft.ai` works by changing only the base URL.
MCP clients connect to `http://localhost:8313/v3/mcp` without an `x-apikey`.

```bash
curl -X POST http://localhost:8313/v3/search/web \
  -H "content-type: application/json" \
  -d '{"query": "latest trends in LLM RAG", "maxResults": 10, "contentFormat": "passage"}'
```

## Configuration

```yaml
enable_webiq: true
webiq_api_key: "YOUR_WEB_IQ_KEY"
webiq_base_url: ""                    # Upstream override for every service; empty uses https://api.microsoft.ai
webiq_timeout: 30                     # REST searches and MCP connection setup
webiq_browse_timeout: 120
webiq_classic_timeout: 60
webiq_mcp_timeout: 120                # MCP POST and DELETE
webiq_mcp_max_concurrent_streams: 4
log_webiq_requests: true
```

- MCP `GET` is a long-lived stream with no read timeout.
- At most `webiq_mcp_max_concurrent_streams` MCP responses hold server threads
  at once; more fail immediately with HTTP 503 and `Retry-After`. Keep the cap
  well below `server_threads`.
- `enable_webiq_search` is an old alias of `enable_webiq`. The legacy
  `webiq_endpoint` overrides only Web Search; if it is not a standard
  `.../v3/search/web` URL, the other services fail rather than fall through to
  production.

## What the proxy does

It holds the key, applies the optional user-token check, and logs. It does not
change the search:

- **No server-side search settings.** Every parameter and default is
  Microsoft's, including defaults for omitted fields (`maxResults` 10,
  `contentFormat` html, `maxLength` 10000). Ask for what you want in the
  request.
- **No parameter list or local validation.** New Microsoft parameters work
  immediately, and invalid requests get Microsoft's own error.
- **Bodies and headers pass through**, including errors, so `Retry-After` on a
  429 reaches the client. MCP transport headers and all `Mcp-*` headers are
  forwarded; client authentication and hop-by-hop headers are replaced or
  dropped.
- **Upstream credential failures become HTTP 503**, because they concern the
  server's key, not the caller. A Browse 403 is kept, because Web IQ also uses
  it for blocked URLs and filtered content.
- **A client's `x-apikey` is ignored**, never forwarded, and redacted from
  logs. Searches always use the server's key and quota.

## Search as a model tool

The proxy never searches on a model's behalf. A client declares the
`webiq_search` function tool, the model decides what to search, and the client
runs the tool call against this endpoint. `/chat` does this when Web IQ is
selected in its Search menu. The tool schema is deliberately small (`query`,
`max_results`); the client turns it into a full request. See
`scripts/webiq_search_demo.py`.

## Logging

With `log_webiq_requests` on (the default), every REST call is written to
`<config dir>/webiq/YYYY-MM-DD.jl`. REST calls also appear in the shared
request log and statistics under names such as `webiq_search`,
`webiq_videos`, and `webiq_browse`. MCP calls are recorded in both places with
method, tool name, status, duration, session ids, and user id; MCP bodies are
never stored.
