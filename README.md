# ghc-api

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/sxwxs/ghc-api)

ghc-api is a local gateway that serves GitHub Copilot models through the OpenAI
and Anthropic APIs. Point Claude Code, Codex, the OpenAI or Anthropic SDKs, or
any compatible client at it. ghc-api signs in to Copilot with your GitHub
account, translates between API formats when a model needs it, and records
every request so you can inspect it later.

## Features

- **OpenAI APIs**: Chat Completions, Responses, Embeddings, Images, and the
  System One and Decisions APIs.
- **Anthropic Messages API**: native for Claude models, translated for models
  that Copilot serves only through Chat Completions or Responses.
- **Model mapping**: rename client model ids, for example `opus` to
  `claude-opus-4.8`.
- **Request log and dashboard**: every request is written untruncated to a
  daily file. Browse, search, and chart requests in the web UI.
- **Search**: GitHub Copilot web search as an MCP server, plus Microsoft Web IQ
  and AnySearch proxies that use a key held by the server.
- **Configured upstream proxies**: expose other OpenAI- or Anthropic-compatible
  providers under `/proxy/<profile>/`.
- **Multi-user mode**: optional user tokens with self-signup and admin approval.
- **Code agents**: install, configure, and run Claude Code, Codex, and Copilot
  CLI from the browser.

## Quick start

```bash
pip install ghc-api
ghc-api
```

On the first run ghc-api writes a commented `config.yaml` to its config
directory (`%APPDATA%\ghc-api` on Windows, `~/.ghc-api` elsewhere) and signs
you in to GitHub with Device Flow. On Windows the new config file opens in
Notepad; the server starts after you close it.

The server listens on `http://localhost:8313`. Open that URL in a browser for
the dashboard, or list the available models:

```bash
curl http://localhost:8313/v1/models
```

See [Configuration](docs/configuration.md) for command line options, all
`config.yaml` settings, and GitHub Enterprise setup.

## Connect a client

Clients need no Copilot credentials. Any API key works unless
[user tokens](docs/deployment.md#user-tokens) are enabled; then use your
approved ghc-api user token.

**Claude Code**: `~/.claude/settings.json`. The base URL has no `/v1`.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8313",
    "ANTHROPIC_AUTH_TOKEN": "<user token>"
  }
}
```

**Codex**: `~/.codex/config.toml`, then set `GHC_API_TOKEN`. The base URL
includes `/v1`.

```toml
model_provider = "ghc-api"
model = "gpt-4o"

[model_providers.ghc-api]
name = "GHC API Proxy"
base_url = "http://localhost:8313/v1"
env_key = "GHC_API_TOKEN"
wire_api = "chat"   # or "responses"
```

**OpenAI SDK**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8313/v1", api_key="<user token>")
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

**Anthropic SDK**

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:8313", api_key="<user token>")
message = client.messages.create(
    model="claude-sonnet-4",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)
print(message.content[0].text)
```

**curl**

```bash
curl http://localhost:8313/v1/chat/completions \
  -H "Authorization: Bearer <user token>" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Hello!"}]}'
```

## Endpoints

| Area | Endpoints |
|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits`, `/v1/systemone`, `/v1/decisions`, `/v1/models` |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` |
| Search | `/v1/copilot/mcp` (Copilot web search MCP), `/v3/...` (Web IQ), `/v1/search`, `/v1/extract`, `/v1/sub-domains` (AnySearch) |
| Upstream proxies | `/proxy/<profile>/v1/...` |
| Web UI | `/` dashboard, `/chat`, `/requests`, `/live`, `/request-stats`, `/request-perf`, `/code-agent-manager`, `/agent` |

The OpenAI routes also answer without the `/v1` prefix. See the
[API reference](docs/api.md) for every route.

## Documentation

- [Configuration](docs/configuration.md): command line, `config.yaml`, GitHub sign-in
- [API reference](docs/api.md): every route the server exposes
- [Protocol compatibility](docs/compatibility.md): how each endpoint reaches
  Copilot, what ghc-api changes on the way, retries and error recovery
- [Deployment](docs/deployment.md): user tokens and running behind a reverse proxy
- [Model metadata](docs/model-metadata.md): the `/v1/models` schema
- Features:
  [Images](docs/features/images.md) ·
  [Decision models](docs/features/decision-models.md) ·
  [Copilot web search MCP](docs/features/copilot-web-search-mcp.md) ·
  [Web IQ](docs/features/webiq.md) ·
  [AnySearch](docs/features/anysearch.md) ·
  [Upstream proxies](docs/features/upstream-proxy.md) ·
  [Dashboard and request log](docs/features/dashboard.md) ·
  [Code agents and config sync](docs/features/code-agents.md)
- [Development](docs/development.md): tests, conventions, design decisions
- [Architecture](docs/architecture.md): module boundaries and where to change each LLM path

## License

MIT License
