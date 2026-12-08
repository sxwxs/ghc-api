# Deployment

By default ghc-api serves everyone who can reach it, using the deployer's
Copilot account. For single-user local use, keep the default `address:
localhost`. To share an instance, turn on user tokens and put a reverse proxy
in front of the admin pages.

## User tokens

```bash
ghc-api --enable-auth
```

or `enable_auth: true` in `config.yaml`. The API routes then require an
approved user token: the LLM endpoints and their aliases without `/v1`,
`/v1/models`, the search routes, and all `/proxy/<profile>/` routes. ghc-api
does **not** check tokens on the dashboard and admin pages; gate those with a
[reverse proxy](#reverse-proxy).

### Getting a token

1. The user opens `/signup` and enters a `user_id` (letters, digits, `_-.`, at
   most 64 characters) and an optional display name.
2. The server returns a token of the form `gha_<43 url-safe characters>` once.
   The user is `pending`.
3. An admin approves the user in **Code Agent Manager → Users**, or with
   `curl -X POST http://localhost:8313/api/users/<id>/approve`.
4. The token now works. Revoke or delete users from the same panel.

### Sending a token

ghc-api accepts the first of:

1. `Authorization: Bearer <token>`: OpenAI SDK, Claude Code
   (`ANTHROPIC_AUTH_TOKEN`), Codex, curl.
2. `x-api-key: <token>`: Anthropic SDK (`ANTHROPIC_API_KEY`).
3. `?api_key=<token>` in the query string.

See [Connect a client](../README.md#connect-a-client) for client settings.

### Per-user views

With user tokens on, the request browser, statistics, and token usage overview
can be filtered by user (`?user=<user_id>` on `/api/stats`, `/api/requests`,
`/api/requests/search`, and `/api/config-manager/token-usage`). Requests made
without a token are grouped as `anonymous`.

### Registry storage

- With OneDrive detected and `disable_onedrive_access: false`:
  `{OneDrive}/.ghc-api/configSync/users.json`, shared across machines.
- Otherwise: `users.json` in the config directory.

The registry is re-read when its modification time changes (checked every 5
seconds), so an approval on one machine reaches the others once OneDrive syncs
the file.

## Reverse proxy

ghc-api leaves authentication of dashboard pages and admin APIs to a reverse
proxy. The sample below protects everything with HTTP basic auth, then opens
the API routes, which carry user tokens instead.

### Path classification

| Category | Paths | Gate |
|---|---|---|
| API | Everything under `/v1/`, `/v3/`, and `/proxy/`; the aliases `/chat/completions`, `/responses`, `/embeddings`, `/systemone`, `/decisions`, `/images/...`, `/models...` | No basic auth. Clients send `Authorization: Bearer <user token>`, checked by ghc-api. |
| Signup | `GET`/`POST /signup`, `GET /api/users-list` (no tokens) | None. Anyone may request an account. |
| User admin | `/api/users`, `/api/users/<id>/...` | Basic auth. `GET /api/users` returns tokens in plain text. |
| Everything else | Dashboard pages, `/chat`, `/agent`, `/api/runtime-config`, `/api/config-manager/*`, `/api/request*`, `/api/stats`, `/api/live-stats`, `/api/quota`, `/api/agent/*` | Basic auth. These change global state or expose other users' requests. |

### Sample nginx config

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

Create the password file with bcrypt (`-B`):

```bash
sudo htpasswd -cB /etc/nginx/ghc-api.htpasswd admin
# add more admins later without -c:
sudo htpasswd -B /etc/nginx/ghc-api.htpasswd alice
```

### Pitfalls

- **Never put basic auth on API paths.** Clients send
  `Authorization: Bearer <token>`; nginx would reject them before ghc-api sees
  the request. The two schemes never meet: basic auth is on admin locations,
  bearer tokens on API locations.
- **Turn buffering off and use a long read timeout** wherever LLM or MCP
  traffic passes (`proxy_buffering off`, `proxy_read_timeout`). Otherwise
  streams stall or are cut off.
- **Allow 50 MiB bodies** (`client_max_body_size 50m`) for image edits; nginx
  defaults to 1 MiB.
- **Remote MCP clients** need their host listed in `copilot_mcp_allowed_hosts`;
  see [Copilot web search MCP](features/copilot-web-search-mcp.md).
