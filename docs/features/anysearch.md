# AnySearch

AnySearch is a second search provider, independent of Web IQ. ghc-api proxies
its three REST APIs with a key held by the server:

| Route | Purpose | `/chat` tool |
|---|---|---|
| [`POST /v1/search`](https://www.anysearch.com/docs/api-endpoints/v1-search) | Ranked search results | `anysearch_search` |
| [`POST /v1/extract`](https://www.anysearch.com/docs/api-endpoints/v1-extract) | Clean content of a public HTTP(S) URL | `anysearch_extract` |
| [`GET /v1/sub-domains`](https://www.anysearch.com/docs/api-endpoints/v1-sub-domains) | Search capability tags and their parameters | `anysearch_sub_domains` |

**`sub-domains` is a capability catalog, not DNS subdomain discovery.** Its
`domain` values are search categories such as `code` and `finance`. It uses no
search quota.

No MCP server is provided for AnySearch. Design and security background:
[ANYSEARCH_SEARCH_API](../decisions/ANYSEARCH_SEARCH_API.md).

```bash
curl -X POST http://localhost:8313/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Python asyncio TaskGroup documentation","max_results":5}'

curl -X POST http://localhost:8313/v1/extract \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/article"}'

curl 'http://localhost:8313/v1/sub-domains?domain=code&domain=finance'
```

`scripts/anysearch_search_demo.py` takes a search query, `--extract URL`, or
repeated `--domain`; `--params` takes a JSON object for tagged searches.

## Configuration

Set either an inline key or a key file, not both, then restart ghc-api:

```yaml
enable_anysearch: true
anysearch_api_key: ""
anysearch_api_key_file: "~/.config/ghc-api/secrets/anysearch_api_key"
anysearch_base_url: "https://api.anysearch.com"
anysearch_timeout: 30
anysearch_extract_timeout: 60
log_anysearch_requests: true
```

The key file contains only the key (a trailing newline is fine). Keep it
outside the repository with mode `0600`. It is read at startup. Keys never
reach `/chat` or the runtime config API.

A server key is required: without one the routes return HTTP 503, never
anonymous upstream traffic. There are no automatic retries, redirects, or key
registration. With user tokens on, clients send their **ghc-api user token**,
never the AnySearch key. With them off, protect the server at the network
level, because every caller spends its quota.

## Behavior

- Request bytes and normal responses are preserved, including `tag`, `zone`,
  `language`, `params`, `format`, and future fields. No search defaults are
  added. `format: markdown` still returns a JSON envelope with Markdown
  `content`. `Retry-After` and `X-Request-ID` are kept.
- Extract: AnySearch requires a JSON object whose only field is a nonempty
  `url` string, at most 16 KiB, sent as UTF-8 `application/json` without
  content encoding. ghc-api forwards
  the bytes and lets AnySearch validate them; it never fetches the URL itself.
  Extraction failures such as 422 and `error_code` are preserved.
- Sub-domains: repeat `domain` (`?domain=code&domain=finance`), not `domains`
  or a comma-separated list. Unknown domains return an empty `data.domains`.
  The client's `api_key` query parameter is removed before forwarding.

Deliberate exceptions to passthrough:

- Upstream 401 and 403 become HTTP 503 about the **server's** credentials.
- **Every 402 body is replaced** with a fixed quota error that keeps only the
  request id. AnySearch may put generated credentials in 402 bodies; the
  original never reaches logs, the request cache, or clients.
- Upstream redirects become HTTP 502 instead of being followed.
- A timeout is HTTP 504; other network failures are HTTP 502. No exception
  details are exposed.

## In `/chat`

The Search selector offers **Off / Native / Web IQ / AnySearch**; providers
are never combined or used as fallbacks. AnySearch declares all three tools,
so the model can look up capabilities, search with a tag and its parameters,
and extract a source before answering. Tools run in the browser through normal
tool calls; nothing is searched server-side inside LLM requests.

`/chat` allows three tool rounds per user turn, then forces an answer. It asks
for five Markdown results and clips search content to 3000 characters,
snippets to 1000, and extracted pages to 12000, marking what it cut. These are
`/chat` settings, not API defaults.

## Logging

Requests appear in the request browser and statistics as `anysearch_search`,
`anysearch_extract`, or `anysearch_sub_domains`, with zero LLM tokens.
Capability lookups have their own counters and do not count as searches.
`log_anysearch_requests` controls the audit file
`<config dir>/anysearch/YYYY-MM-DD.jl`; it can be changed through
`/api/runtime-config`. Business failures and malformed successes are marked as
errors even when AnySearch answered with HTTP 200.
