# Protocol compatibility

Copilot serves each model through some of its own endpoints: Anthropic
Messages, Chat Completions, or Responses. ghc-api accepts all three APIs and
picks an upstream endpoint per request from the model's `supported_endpoints`
metadata. This page describes that choice and what ghc-api changes on the way.

## Routing

| Client endpoint | Condition | Upstream |
|---|---|---|
| `/v1/messages` | Model advertises `/v1/messages` | Messages, forwarded natively |
| | Model advertises Responses but not Messages, and `anthropic_responses_compat_enabled` is on | Responses, [translated](#through-responses) |
| | Otherwise | Chat Completions, [translated](#through-chat-completions) |
| `/v1/chat/completions` | Model matches `chat_completions_model_support`, advertises Responses, and has no native Chat endpoint | Responses, translated |
| | Otherwise | Chat Completions, forwarded |
| `/v1/responses` | Model advertises Responses | Responses, forwarded |
| | Gemini model with Chat Completions | Chat Completions, through the [Gemini bridge](#gemini-through-responses-experimental) |
| | Otherwise | HTTP 400 |

Known non-chat models (image, embedding, decision) are rejected by all three
text endpoints instead of being sent upstream.

## Changes on every request

- **Model mapping.** `model_mappings` rename the model first; every later
  decision uses the mapped name.
- **Service tier.** Copilot rejects the OpenAI `service_tier` parameter, so it
  is removed from Chat Completions and Responses requests, including streaming
  ones. Clients such as Codex can keep sending it. The request log keeps the
  original body. Configured `/proxy/<profile>/` routes forward it unchanged.
- **Reasoning effort.** For a model that advertises `low` but not `none`, the
  OpenAI endpoints send `none` as `low`. Other levels pass through.
- **Image trimming** (opt-in, `auto_trim_excess_prompt_images`). When a request
  carries more images than the model's `max_prompt_images` (for example 10 for
  Gemini), the oldest excess images are replaced with a text placeholder so
  long multimodal sessions do not fail with "too many images".

## `/v1/messages`

Request bodies are parsed strictly. Duplicate object keys, `NaN` or `Infinity`,
trailing data, invalid UTF-8, and nesting beyond the shared depth limit are
rejected with HTTP 400 rather than normalized, because an ambiguous body cannot
be forwarded with a predictable meaning.

The `system_prompt_remove`, `system_prompt_add`, and `tool_result_suffix_remove`
filters apply once, the same way, on every `/v1/messages` path. A suffix is
removed from a string `tool_result.content` and from each text block of a list
content. Empty strings in these lists are ignored.

**Web search fallback** (opt-in, `enable_web_search_proxy`). On the native and
Chat Completions paths, if Copilot rejects a request that contains Anthropic's
`web_search` tool, ghc-api runs the search through `web_search_proxy_endpoint`,
adds the results to the system prompt, removes the tool, and retries. The
Responses path handles web search differently; see
[this decision](decisions/ANTHROPIC_RESPONSES_WEB_SEARCH_COMPATIBILITY_DECISION.md).

### Through Chat Completions

When ghc-api builds a `/chat/completions` body itself (here, and in the Gemini
bridge), it follows the conventions of the VS Code Copilot client:

- **Reasoning round trip.** Gemini's `reasoning_text` and `reasoning_opaque`
  reach Anthropic clients as a `thinking` block whose signature is a ghc-api
  reasoning carrier bound to the model. Sent back in history, the block becomes
  `reasoning_text`/`reasoning_opaque` on its assistant message again. Carriers
  are removed before requests to native Anthropic models or to other models.
- **Reasoning effort.** `output_config.effort` is sent as `reasoning_effort`
  when the model advertises that level; other levels are dropped.
- **Prompt cache breakpoints.** Up to four `copilot_cache_control` markers per
  request: the last tool result of each round, the current user message, final
  assistant answers above it, then the leading system and user messages.
- **Interaction headers.** `X-Interaction-Type`/`OpenAI-Intent`
  `conversation-agent`, `X-Agent-Task-Id`, and an `X-Interaction-Id` that stays
  the same for all tool rounds of one user request. It is derived from the
  client's session id: `X-Claude-Code-Session-Id`, `metadata.user_id`, or
  `prompt_cache_key`.

### Through Responses

This path lets Claude Code and other Messages clients use models that Copilot
exposes only through Responses. Models with native Messages support never use
it.

**Wire profiles.** Responses backends do not all accept the same request
dialect. Copilot's GPT backend uses the private `copilot_responses_lite`
profile, which carries tools in an `additional_tools` input item. xAI Grok
needs standard request fields with top-level `tools`; because Copilot rotates
Grok's opaque ids between stream events, Grok uses `copilot_public_responses`
rather than the stable-id `public_responses`. Choose profiles with
`anthropic_responses_wire_profile` and `anthropic_responses_model_profiles`.

**Reasoning continuity.** Each Responses reasoning item is carried in an
Anthropic `thinking` block: the visible summary in `thinking`, the opaque
`encrypted_content` in `thinking.signature`. Clients echo that block on the
next turn, so ghc-api can rebuild the original reasoning input item without a
replay database, session id, or encryption key. The carrier records its source
model and wire profile. If either changes, or the carrier is malformed or too
large, ghc-api keeps the visible summary, drops the opaque state, and reports a
warning. Carriers are removed before history goes to a native Anthropic model,
so a forged signature never reaches Copilot's `/v1/messages`.

**Compatibility warnings.** A construct with no exact equivalent in Responses
is converted as closely as possible and reported in the
`X-GHC-Compatibility-Warnings` response header; the full conversion record is
kept in the request log. Nothing is dropped silently. A request fails locally
only when translation cannot proceed: a core field that cannot be represented,
a `tool_choice` naming a tool that was not converted, or upstream output of an
unknown shape.

Watch for that last case. An **unknown Responses output item or content part
fails the request with HTTP 502**, because it can only reach the client as
content, and no later event repeats it in a known shape. An unknown stream
*event* is skipped with a warning, since the final response repeats the whole
output. If Copilot ships a new item type before ghc-api supports it, set
`anthropic_responses_compat_enabled: false` (in `config.yaml` or through
`POST /api/runtime-config`) to use the Chat Completions translation until an
update lands.

Encrypted-content recovery does not apply here, because the client holds the
reasoning state. If Copilot rejects a carrier, the error is returned to the
client; restart the conversation, or have the client drop the offending
`thinking` blocks.

### Native Messages

**Leaked tool calls** (opt-in, `enable_tool_call_recovery`). Copilot sometimes
streams a tool call as plain text instead of a `tool_use` block. When enabled,
ghc-api turns it back into a tool call. When disabled, the stream is forwarded
untouched.

## `/v1/chat/completions`

Through Responses, output limits of 1 to 15 tokens for `gpt-6.2-astra` are
raised to Astra's minimum of 16.

A Gemini stream that ends with usage but no output and no finish reason is
retried once with the same request, if `max_connection_retries` is above 0.
The retry costs upstream quota.

## `/v1/responses`

### Stable item ids

Copilot can send different opaque ids for the same output item in successive
stream events. Clients that match messages by id may then show the streamed
text and the completed answer as two replies. ghc-api keeps the first upstream
id for each `output_index` for the whole request, including in the final
response's `output` array. Text deltas still stream immediately; tool
`call_id`, encrypted reasoning, and response ids are kept. Events whose ids are
already consistent pass through unchanged, and the request log keeps the
original upstream events.

### Gemini through Responses (experimental)

Gemini models that Copilot serves through Chat Completions also accept
`POST /v1/responses`. ghc-api translates the request to Copilot's
`/chat/completions` and returns Responses JSON or stream events. No
configuration is needed; models with native Responses support keep using it.

Supported: text, image URLs, function tools and tool results, structured JSON
output, and token usage. Send the whole conversation in `input` on every
request. Server-side conversation state (`previous_response_id`,
`conversation`), background execution, file inputs, and tools other than
functions return HTTP 400.

Gemini's reasoning is returned as a reasoning item: the readable summary as
`summary_text`, the opaque thought signature in `encrypted_content`. When the
client sends the item back, ghc-api restores it on the assistant message as
`reasoning_text`/`reasoning_opaque`. Reasoning items from other backends or
models are omitted.

## Retries and recovery

**Connection retries.** A connection error or timeout before the response
starts is retried up to `max_connection_retries` times with exponential
backoff of at most 8 seconds. Each retry costs upstream quota. Image requests
are never retried; see [Images](features/images.md).

**Keepalives.** When a stream is idle for `sse_keepalive_interval` seconds,
ghc-api sends the client a keepalive so its read timeout does not fire while
the model thinks before the first token.

**Waiting for Responses headers.** A streaming Responses request (on
`/v1/responses`, or `/v1/messages` through Responses) waits up to
`responses_pre_header_grace` seconds for upstream response headers. An error
that arrives within that time keeps its real HTTP status. After that, ghc-api
commits to a streaming response and starts keepalives, so a later error can
only be reported as an SSE `error` event. Keep the value below your clients'
shortest read timeout. `sse_keepalive_interval: 0` disables this behavior.
Background: [Responses pre-header keepalive](decisions/RESPONSES_PRE_HEADER_KEEPALIVE.md).

**Early stream failures** (`enable_responses_early_failure_retry`, on by
default). Copilot sometimes answers `/v1/responses` with HTTP 200 and a stream
that fails (`response.failed`) before any text, reasoning, or tool call. Such a
stream is retried, at most `max_connection_retries` times. Retries stop as soon
as output has been forwarded, so content is never duplicated. Explicit
invalid-request errors are not retried with unchanged input.

**Encrypted content** (opt-in, `auto_remove_encrypted_content_on_parse_error`).
Copilot sometimes rejects a conversation because encrypted reasoning or tool
output in it can no longer be decrypted, typically after a token rotation or a
server-side key change. Every later turn replays the same history and fails
again. When enabled, ghc-api cleans the request and retries once, before any
output has been forwarded:

- Items whose encrypted payload is the content (reasoning items, messages) are
  dropped.
- Tool output items (`function_call_output`, `custom_tool_call_output`, ...)
  are kept with a placeholder body, so their `function_call` is not orphaned.
  If a tool call itself must be dropped, its output is dropped with it.
- The retry does not count against `max_connection_retries`. A second identical
  failure is returned to the client.
- It handles the rejection as HTTP 400 and as an error event inside an HTTP 200
  stream, and works even when early-failure retries are off.

It is off by default because the model loses that context and the retry costs
one more upstream request. Each recovery is counted as
`mod.encrypted_content_removal` and logged. It covers the OpenAI endpoints
only; see [Through Responses](#through-responses) for `/v1/messages`.

## Large conversations

If a model returns an invalid-request error late in a long session, compare
its input token limit with the last request's usage in the request browser.
Compact the conversation in the client or start a new one. Request body size
and input tokens are separate limits.

A configured upstream may return HTTP 413 for its own limits, such as prompt
scanning. Some clients show a generic size error for every 413; the response
body in `/requests` has the upstream's actual reason.
