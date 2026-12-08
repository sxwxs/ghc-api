# Code agents and config sync

## Code Agent Manager

`/code-agent-manager` lets you:

- Install Codex, Claude Code, and Copilot CLI (through `npm`).
- Sync their config files and ghc-api's own through OneDrive, with alerts when
  machines differ.
- See token usage by machine and model.
- Check the Copilot token refresh state and start a new GitHub Device Flow.
- Approve and revoke [user tokens](../deployment.md#user-tokens).

### Config sync and OneDrive

Synced files:

- Claude Code: `~/.claude/settings.json`
- Codex: `~/.codex/config.toml`
- ghc-api: `config.yaml` in the config directory

OneDrive is found by checking, in order, `~/OneDrive - *`, `~/OneDrive`, and in
WSL `/mnt/c/Users/<username>/OneDrive - *` and
`/mnt/c/Users/<username>/OneDrive`. Everything OneDrive-related is off by
default (`disable_onedrive_access: true`).

Layout inside OneDrive:

| Path | Contents |
|---|---|
| `.ghc-api/configSync/` | Shared copies of the synced files, `config.sha1`, and `users.json` |
| `.ghc-api/agents/{hostname}_{os}/` | Per-machine data (`os` is `Win`, `Linux`, or `WSL`): `ghc-api/config.sha1`, `token_usage.jl`, `sessions/` |

Hashes are recalculated when a local config file is newer than its hash file.
At startup ghc-api prints any differences between local and synced files, and
the UI shows an indicator. Syncing from OneDrive backs up each overwritten file
as `*.YYYYMMDD_HHMMSS.bak`.

### Token usage log

Every 5 minutes, and on shutdown, ghc-api appends the token usage since the
last write (if any) to `token_usage.jl`: in the machine folder in OneDrive, or
`~/.ghc-api/token_usage.jl` without OneDrive. Each line has a `timestamp` and a
`models` list with `model`, `request_count`, `input_tokens`, `output_tokens`,
and `total_tokens`.

## Code Agent page

`/agent` runs coding agents in the browser through the
[Agent Client Protocol (ACP)](https://agentclientprotocol.com/): create
sessions, send prompts, and watch text, tool calls, and thinking stream in.
Verbose mode shows tool inputs and outputs, stdout/stderr, and token usage.

| Agent | Install |
|---|---|
| Claude Code | `npm install -g @agentclientprotocol/claude-agent-acp` |
| Codex | `codex-acp` from its [GitHub releases](https://github.com/zed-industries/codex-acp/releases) |
| Copilot CLI | `npm install -g @github/copilot` |

Executables are found through `CLAUDE_ACP_BINARY`, `CODEX_ACP_BINARY`, or
`COPILOT_CLI_BINARY`, then `PATH`, then global npm packages.

Sessions are stored in `sessions/` and recent working directories in
`workdirs.json`, in the machine folder in OneDrive, or in the config directory
without OneDrive. With OneDrive, sessions from other machines can be browsed with the
machine selector.
