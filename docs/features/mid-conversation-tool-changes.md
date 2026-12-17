# Changing tools mid-conversation without losing the prompt cache

A client that gives the model a new tool partway through a conversation, or takes
one away, usually sends a different top-level `tools` list. Tool definitions are
the very first part of the cached prefix (Anthropic hashes `tools`, then `system`,
then `messages`; OpenAI matches the prefix from the start of the request), so the
next request misses the cache for the whole conversation and processes it again at
the uncached rate.

Both APIs now have a way to append a tool change to the conversation instead, and
it works through ghc-api for the models listed below. This page records what was
measured on 2026-12-17 and how to configure pi to use it.

## What the APIs offer

| API | Add a tool later | Remove a tool later | Sources |
| --- | --- | --- | --- |
| Anthropic Messages | `tool_addition` block (full definition) in a mid-conversation `role: "system"` message | `tool_removal` block (reference) | beta `inline-tools-2026-09-15`; [mid-conversation system messages and tool changes](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages), [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| OpenAI Responses | `additional_tools` input item (developer role) | `tool_choice: {type: "allowed_tools"}` restricts a turn without editing `tools` | [Keep the prefix unchanged](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged), [function calling](https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses) |

Either way the top-level `tools` and every earlier message stay byte-identical,
so only the appended part is new input. Anthropic documents mid-conversation tool
changes for Claude Fable 5.1, Mythos 5.1, Fable 5, Mythos 5, Opus 5.5, Opus 4.8,
Opus 5, Sonnet 5.5 and Haiku 5.5, not for Sonnet 5. A mid-conversation system
message must directly follow a user turn (including one that only carries tool
results) and must end `messages` or be followed by an assistant turn.

## pi

pi 1.x (`@earendil-works/pi-ai`) records each tool change in the transcript and
sends it according to two compat flags on the model:

| API | Compat flags | What pi sends |
| --- | --- | --- |
| `anthropic-messages` | `supportsMidConvoSystemMessages` + `supportsMidConvoToolChanges` | `tool_addition` / `tool_removal`, header `anthropic-beta: inline-tools-2026-09-15`; `tools` keeps the initial tools plus a fixed deferred placeholder |
| `openai-responses` | `supportsMidConvoSystemMessages` + `supportsAdditionalTools` | `additional_tools` for additions. A removal still sends the new `tools` list (pi 1.1.0 does not use `allowed_tools`) |
| anything else, or flags off | — | the current `tools` list at the top level: the whole cache is lost on every change |

pi's built-in catalog sets these flags for the models it has verified, but a
custom `~/.pi/agent/models.json` provider gets none unless it sets them:

```json
{
  "id": "claude-opus-5.5",
  "compat": {
    "supportsMidConvoSystemMessages": true,
    "supportsMidConvoToolChanges": true,
    "forceAdaptiveThinking": true
  }
}
```

```json
{
  "id": "gpt-6-sol",
  "api": "openai-responses",
  "compat": {"supportsMidConvoSystemMessages": true, "supportsAdditionalTools": true}
}
```

## Measurements through ghc-api

Method: pi-ai 1.1.0 called directly against ghc-api v1.0.45 on `localhost:8313`.
Each case sends two requests. The first has a fixed system prompt of roughly
10K–20K tokens and two tools (`read`, `bash`) and asks for "OK". The second replays
that conversation, adds one user turn, and then a tool change that adds
`pi2web_list_sessions` and asks the model to call it. A random marker at the start
of every system prompt keeps cases from sharing a cache entry. Numbers are the
`usage` pi reports (`cacheRead` / `cacheWrite`).

| Model | Flags | Request 1 cache write | Request 2 cache read / write | Calls the new tool |
| --- | --- | --- | --- | --- |
| `/proxy/private-messages` `claude-opus-5.5` | off | 19,333 | **0** / 19,428 | yes |
| `/proxy/private-messages` `claude-opus-5.5` | on | 19,424 | **19,424** / 139 | yes |
| `/proxy/private-messages` `claude-opus-5` | on | 14,511 | 14,511 / 139 | yes |
| `/proxy/private-messages` `claude-sonnet-5.5` | on | 14,511 | 14,511 / 140 | yes |
| `/v1/responses` `gpt-6-sol` | off | 13,374 | **0** / 13,418 | yes |
| `/v1/responses` `gpt-6-sol` | on | 13,372 | **13,372** / 26 | yes |
| `/v1/responses` `gpt-6-astra`, `gpt-6-luna`, `gpt-6.1-sol`, `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.3-astra`, `gpt-5.6-sol`, `gpt-5.6-luna` | on | 9,866–9,892 | all read / 26 | yes |

Two more cases on `/proxy/private-messages` `claude-opus-5.5` with the flags on:

- **Removal**: request 2 withdraws `bash` with `tool_removal`. It read the full
  19,424-token prefix from cache, and the model then named only `read` as callable.
- **Mid-run**: the model calls `bash`; the tool result follows, then the tool
  addition, then the next request. Read 14,528 / wrote 142, and the model called the
  new tool. The same sequence on `gpt-6-sol` read 9,878 / wrote 26. Thinking was
  requested (`medium`) but neither model returned a thinking block on this short
  task, so the interaction with replayed thinking blocks is not covered here.

### What did not work

| Model | Result | Cause |
| --- | --- | --- |
| `/proxy/private-messages-df` `claude-opus-5.5`, flags on | `400 invalid_body` ("Upstream rejected the request.") | The profile does not set `forward_anthropic_beta`, so the `inline-tools-2026-09-15` token pi sends never reaches the upstream, which then rejects the `tool_addition` block. The same model works with the flags off. Not retested with forwarding enabled. |
| `/v1/messages` `claude-opus-5.5` | `The requested model is not supported.` | Same with the flags off; unrelated to tool changes. |
| `/v1/responses` `gpt-5.5`, `gpt-5.6-terra` | `unsupported_model`: does not support `/v1/responses` | Same with the flags off; unrelated to tool changes. |

On a configured Messages proxy the beta must reach the upstream: set
`forward_anthropic_beta: true` on that API (see
[Client beta tokens](upstream-proxy.md#client-beta-tokens)). The Copilot
`/v1/responses` path needed no configuration for `additional_tools`.
