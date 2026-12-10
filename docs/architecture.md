# Architecture

ghc-api is one Flask process (served by waitress). The code under `ghc_api/`
is organized by domain; every package holds at most 8 modules, and file names
say what they contain.

## Package map

```text
ghc_api/
  main.py  cli.py      command line and server startup
  app.py               Flask app: blueprints, auth gate, JSON nesting guard
  settings.py          every config.yaml setting: defaults, validation, template
  state.py             process-wide runtime state
  json_guard.py        rejects deeply nested JSON bodies

  copilot/             talking to GitHub Copilot
    upstream.py          base URL, headers, token refresh, post() + retries
    token_manager.py     GitHub token: env, file, Device Flow
    models.py            model catalog, capabilities, model-name mapping
    chat_conventions.py  VS Code Copilot client conventions (cache breakpoints, headers)

  llm/                 the LLM gateway
    routes/              one module per endpoint: messages, chat, responses,
                         models, embeddings, decisions, images
    paths/               one package per client x upstream path (see below)
    common/              shared by several paths: base handler, SSE, keepalive,
                         image trimming, reasoning carrier, recovery helpers

  proxy/               configured upstream proxies (/proxy/<profile>/...)
  search/              Copilot web search MCP, Web IQ (webiq/), AnySearch (anysearch/)
  storage/             request records: in-memory index, daily request log, diagnostics
  analytics/           counters, live throughput, request statistics, token usage, billing
  auth/                user tokens: registry, request identity, signup routes
  agent/               Code Agent page (ACP) and config sync
  web/                 dashboard routes, templates/, static/
```

## How an LLM request flows

```text
llm/routes/<endpoint>.py    parse, map the model name, apply common rewrites, select_path()
        |
llm/paths/<path>/handler.py  build the upstream request, send, recover, stream or respond, record
        |        \
        |         bridge.py / stream.py   pure format translation (no Flask, requests, or cache)
        |
copilot/upstream.py          the only way LLM code reaches Copilot
```

| Client endpoint | Upstream | Path package (`ghc_api/llm/paths/`) |
|---|---|---|
| `/v1/messages` | Copilot `/v1/messages` | `messages_direct/` |
| `/v1/messages` | Copilot `/chat/completions` | `messages_via_chat/` |
| `/v1/messages` | Copilot `/v1/responses` | `messages_via_responses/` |
| `/v1/chat/completions` | Copilot `/chat/completions` | `chat_direct/` |
| `/v1/chat/completions` | Copilot `/v1/responses` | `chat_via_responses/` |
| `/v1/responses` | Copilot `/v1/responses` | `responses_direct/` |
| `/v1/responses` (Gemini) | Copilot `/chat/completions` | `responses_via_chat/` |

Inside a path package:

| File | Contents |
|---|---|
| `handler.py` | the `PathHandler` subclass and, where needed, the streaming loop |
| `bridge.py` | pure request/response translation for a translated path |
| `stream.py` | the `SSEStreamHandler` subclass for the path |
| others | path-specific pieces, e.g. `tool_call_recovery.py`, `compat_audit.py` |

Which path a request takes is decided by `select_path()` in the route module;
the rules are described in [Protocol compatibility](compatibility.md#routing).
The route then builds a `RequestContext` and calls `<path>.handler.handle(ctx)`;
that is the only way into a path package.

## Where to change things

| To change | Look in |
|---|---|
| How one LLM path translates or streams | `ghc_api/llm/paths/<path>/` |
| A rewrite applied to every request of one endpoint | `ghc_api/llm/routes/<endpoint>.py` |
| Retries, keepalive, request recording | `ghc_api/llm/common/` and `ghc_api/copilot/upstream.py` |
| Model capabilities or model-name mapping | `ghc_api/copilot/models.py` |
| A setting | `ghc_api/settings.py` (then regenerate `docs/configuration.md`) |
| Web IQ, AnySearch, Copilot MCP | `ghc_api/search/` |
| Configured upstream proxies | `ghc_api/proxy/` |
| Dashboard pages and their APIs | `ghc_api/web/` |

## Rules the tests enforce

`tests/test_architecture_boundaries.py` and `tests/test_settings.py` keep
these true:

- Every package has at most 8 modules.
- Bridges are pure: no Flask, `requests`, request cache, or SSE transport.
- LLM routes and paths reach Copilot only through `copilot.upstream`, called as
  `upstream.post(...)` so tests can stub it in one place.
- Every LLM path package exposes a `PathHandler` named `handler`.
- `search/anysearch` does not depend on `search/webiq`.
- `docs/configuration.md` matches `settings.py`.
