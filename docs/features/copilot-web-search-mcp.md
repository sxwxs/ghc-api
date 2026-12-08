# Copilot web search MCP

`GET|POST|DELETE /v1/copilot/mcp` exposes GitHub Copilot's own `web_search`
tool as a Streamable HTTP MCP server. It uses ghc-api's existing GitHub login;
no separate search key is needed. The tool schema, queries, results, and MCP
session headers are forwarded without translation. GitHub may change the tool
or its results, and access depends on the account and its policies.

## Client setup

```json
{
  "mcpServers": {
    "copilot-web": {
      "type": "http",
      "url": "http://127.0.0.1:8313/v1/copilot/mcp"
    }
  }
}
```

For pi:
`pi mcp add copilot-web --url http://127.0.0.1:8313/v1/copilot/mcp --exposure direct`.
Codex and Claude Code can use the endpoint through their MCP configuration.

With user tokens on, the client sends its **ghc-api user token** as
`Authorization: Bearer ...`. Never put the GitHub credential in client
configuration.

## Limits

- Only `web_search` is exposed. Redirects are not followed, and only MCP
  transport headers are forwarded to GitHub.
- At most four concurrent requests, with a 120-second upstream read timeout.
- Queries go to GitHub and may consume Copilot usage. Results can contain
  untrusted external content.

## Allowed hosts and origins

To prevent DNS rebinding, the endpoint accepts only the Host headers
`localhost`, `127.0.0.1`, and `[::1]` by default. Requests without an `Origin`
(native clients) are allowed; browser origins are rejected unless listed.
Cross-site browser requests without `Origin` are rejected when Fetch Metadata
is present. For a remote deployment, list the exact hosts and trusted browser
origins, and turn on user tokens:

```yaml
copilot_mcp_allowed_hosts: ["localhost", "127.0.0.1", "[::1]", "gateway.example.com:443"]
copilot_mcp_allowed_origins: ["https://client.example.com"]
```

A host without a port allows any port; origins must match scheme, host, and
port. Wildcards are not supported. These settings apply only to this route and
add no CORS headers.
