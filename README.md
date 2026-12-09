# ghc-api

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/sxwxs/ghc-api)

ghc-api is a local gateway that serves GitHub Copilot models through the
OpenAI and Anthropic APIs, so Claude Code, Codex, and any OpenAI- or
Anthropic-compatible client can use your Copilot subscription. It translates
between API formats when a model needs it and records every request so you
can inspect it later.

## Quick start

```bash
pip install ghc-api
ghc-api
```

The first run writes a commented `config.yaml` and signs you in to GitHub.
The server then listens on `http://localhost:8313`; open it in a browser for
the dashboard, and [connect a client](docs/clients.md).

## What it does

| Capability | Read more |
|---|---|
| OpenAI APIs: Chat Completions, Responses, Embeddings, Images, decision models | [API reference](docs/api.md) · [Images](docs/features/images.md) · [Decision models](docs/features/decision-models.md) |
| Anthropic Messages API, also for models Copilot serves only through OpenAI APIs | [Protocol compatibility](docs/compatibility.md) |
| Request log, dashboard, live throughput, request statistics | [Dashboard and request log](docs/features/dashboard.md) |
| Web search: Copilot web search MCP, Microsoft Web IQ, AnySearch | [Copilot MCP](docs/features/copilot-web-search-mcp.md) · [Web IQ](docs/features/webiq.md) · [AnySearch](docs/features/anysearch.md) |
| Other OpenAI- or Anthropic-compatible providers under `/proxy/<profile>/` | [Upstream proxies](docs/features/upstream-proxy.md) |
| A shared instance with user tokens behind a reverse proxy | [Deployment](docs/deployment.md) |
| Claude Code, Codex, and Copilot CLI in the browser; config sync | [Code agents](docs/features/code-agents.md) |

## Documentation

| Read | To |
|---|---|
| [Connect a client](docs/clients.md) | configure Claude Code, Codex, the SDKs, or curl |
| [Configuration](docs/configuration.md) | change settings, sign in, use GitHub Enterprise |
| [API reference](docs/api.md) | find an endpoint |
| [Protocol compatibility](docs/compatibility.md) | see how a request reaches Copilot and what changes on the way |
| [Deployment](docs/deployment.md) | share the server or run it behind nginx |
| [Architecture](docs/architecture.md) | find the code for a feature |
| [Development](docs/development.md) | run the tests and contribute |

## License

MIT License
