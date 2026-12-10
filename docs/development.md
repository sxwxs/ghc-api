# Development

## Tests

```bash
python -m pytest -q
```

Conventions:

- **No network.** `tests/conftest.py` fails any test that connects to a
  non-loopback address.
- **Stub Copilot in one place.** Patch `ghc_api.copilot.upstream`, for example
  `mock.patch("ghc_api.copilot.upstream.post")`. LLM code calls it through the
  module (`upstream.post(...)`), so the patch reaches every path.
- **Isolate the request cache** with `isolated_request_cache()` from
  `tests/support.py`. It swaps the cache in every module that uses it, so a
  test does not need to know where the code lives.
- **Layout rules** (package size, pure bridges, the upstream seam) are enforced
  by `tests/test_architecture_boundaries.py`; see [Architecture](architecture.md).
- **Settings docs.** After changing `ghc_api/settings.py`, regenerate the block
  in `docs/configuration.md` from `settings.render_docs_section()`;
  `tests/test_settings.py` fails until they match.

## Never touch real ghc-api data

The config directory holds the user's token and the request logs, which are
the only copy of request and response bodies. Any code that imports `ghc_api`
can write there. Run it only inside pytest (`tests/conftest.py` points
`GHC_API_CONFIG_DIR` at a temporary directory) or with `GHC_API_CONFIG_DIR`
set to a fresh temporary directory yourself. [AGENTS.md](../AGENTS.md) has the
full rules, including what to do if data is lost.

## Benchmarks

`benchmarks/e2e/` runs ghc-api against a fake backend to measure proxy
overhead; see its [README](../benchmarks/e2e/README.md).

## Web UI navigation

Every page renders the same top bar from `ghc_api/web/static/nav.js` and
`nav.css`, so a new page appears in the navigation everywhere at once. A
template only declares its title and any page-specific buttons:

```html
<nav class="navbar" id="app-nav" data-title="Request Browser">
    <template id="nav-extras">
        <button onclick="refreshRequests()">Refresh</button>
    </template>
</nav>
<script src="{{ url_for('static', filename='nav.js') }}"></script>
```

The active entry comes from the current path; `data-active="/request-stats"`
overrides it for detail pages. The bar's height is published as the
`--nav-height` CSS variable for full-height pages. "Runtime Config Override"
opens a dialog on the dashboard and links to `/#runtime-config` elsewhere.

## Design decisions

Records of why things are the way they are, in [decisions/](decisions/):

- [Module boundary refactor](decisions/MODULE_BOUNDARY_REFACTOR.md): why and
  how the code, configuration, and documentation were reorganized in two
  rounds (both done). The current layout is in [Architecture](architecture.md).
- [Responses pre-header keepalive](decisions/RESPONSES_PRE_HEADER_KEEPALIVE.md):
  why upstream errors keep their HTTP status and the synthetic event is `error`.
- [Anthropic Messages to Responses web search](decisions/ANTHROPIC_RESPONSES_WEB_SEARCH_COMPATIBILITY_DECISION.md):
  why a native `web_search_call` becomes a compatibility warning.
- [Copilot service tier compatibility](decisions/COPILOT_SERVICE_TIER_COMPATIBILITY.md)
- [AnySearch search API](decisions/ANYSEARCH_SEARCH_API.md)
- [Upstream quota](decisions/UPSTREAM_QUOTA.md)
- [Async JSONL logging](decisions/ASYNC_JSONL_LOGGING.md): agreed design for
  moving log file writes off the request thread; not implemented yet.
