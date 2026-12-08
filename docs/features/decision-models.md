# Decision models

Copilot decision models score a fixed set of options and return a probability
per option instead of generating text. They all have
`capabilities.type: "decisions"`, but Copilot serves them through two APIs with
different request schemas:

| API | Route | Example model | Request shape |
|---|---|---|---|
| System One | `POST /v1/systemone` | `microsoft-decision-1` | `state`, plus a `questions` object keyed by name; question types `choice`, `noul`, `score` with `criteria` |
| [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions) | `POST /v1/decisions` | `gpt-6-luna-decisions` | `input`, plus a `questions` array with `name`; question types `choice`, `predicate`, `score` with `choices` or `levels` |

Each route forwards to the endpoint the model advertises, so OpenAI SDK clients
can call `client.decisions.create()` against ghc-api.

## Behavior

- The body is forwarded unchanged except for model mapping. Responses and
  upstream validation errors (for example HTTP 422) are returned as is.
- Each route accepts only models that advertise its API. Other models get HTTP
  400 `unsupported_model`, with a message naming the right route. A decision
  model without `supported_endpoints` is treated as System One.
- Non-streaming only: `"stream": true` returns HTTP 400 `unsupported_stream`.
- The response `model` field is the underlying model that Copilot reports (for
  example `gpt-6-luna`), not the requested id.
- System One reports `usage.input_tokens` and `usage.output_tokens`. The
  Decisions API reports Responses-style usage; its `cached_tokens` and
  `cache_write_tokens` are recorded as cache reads and writes.

For System One models on your own gateway or Microsoft Foundry, use an
[upstream proxy](upstream-proxy.md#native-system-one-decisions) instead.

## In `/chat`

Selecting a model labeled `[decision]` switches `/chat` to **Decision** mode.
It starts from a template for the model's API and shows each answer as
probability bars (choice, score), a yes/no split (noul, predicate), or a
refusal, with the raw JSON available.

## Examples

```bash
curl http://127.0.0.1:8313/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsoft-decision-1",
    "state": "The payment callback API returns 500 on every call.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing": "Charges and refunds", "engineering": "Bugs and outages"}
      }
    }
  }'

curl http://127.0.0.1:8313/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-6-luna-decisions",
    "input": "The payment callback API returns 500 on every call.",
    "questions": [
      {
        "type": "choice",
        "name": "team",
        "instructions": "Which team should handle this ticket?",
        "choices": [
          {"value": "billing", "description": "Charges and refunds"},
          {"value": "engineering", "description": "Bugs and outages"}
        ]
      },
      {"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"}
    ]
  }'
```
