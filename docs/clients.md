# Connect a client

Clients need no Copilot credentials. Any API key works unless
[user tokens](deployment.md#user-tokens) are enabled; then use your approved
ghc-api user token. The examples assume the server runs at
`http://localhost:8313`; list the model ids you can use with
`curl http://localhost:8313/v1/models`.

## Claude Code

`~/.claude/settings.json`. The base URL has no `/v1`.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8313",
    "ANTHROPIC_AUTH_TOKEN": "<user token>"
  }
}
```

## Codex

`~/.codex/config.toml`, then set `GHC_API_TOKEN`. The base URL includes `/v1`.

```toml
model_provider = "ghc-api"
model = "gpt-4o"

[model_providers.ghc-api]
name = "GHC API Proxy"
base_url = "http://localhost:8313/v1"
env_key = "GHC_API_TOKEN"
wire_api = "chat"   # or "responses"
```

## OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8313/v1", api_key="<user token>")
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## Anthropic SDK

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

## curl

```bash
curl http://localhost:8313/v1/chat/completions \
  -H "Authorization: Bearer <user token>" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Hello!"}]}'
```

## pi

See [Model metadata](features/model-metadata.md#using-the-metadata-in-pi) and the
[configured proxy examples](features/upstream-proxy.md#client-configuration).
To let pi add or remove tools mid-conversation without losing the prompt cache,
set the compat flags in [Mid-conversation tool changes](features/mid-conversation-tool-changes.md).
