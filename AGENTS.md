# Notes for AI coding agents

## Never touch the user's real ghc-api data

The config dir (`%APPDATA%\ghc-api` on Windows, `~/.ghc-api` elsewhere, or
`GHC_API_CONFIG_DIR` when set) holds the user's `config.yaml`, GitHub token and
request logs (`requests/YYYY-MM-DD.jl`). The request logs are often the only
copy of request and response bodies.

- Run code that imports `ghc_api` only inside pytest (`tests/conftest.py`
  points `GHC_API_CONFIG_DIR` at a temporary dir) or with `GHC_API_CONFIG_DIR`
  set to a fresh temporary dir yourself. This includes one-off scripts, REPL
  sessions and `python -c` reproductions: creating a `RequestCache` or
  finishing a request writes into the config dir.
  - PowerShell: `$env:GHC_API_CONFIG_DIR = (New-Item -ItemType Directory (Join-Path $env:TEMP "ghc-api-scratch-$(Get-Random)")).FullName`
  - bash: `export GHC_API_CONFIG_DIR="$(mktemp -d)"`
- Do not delete, move, rewrite or truncate anything in the real config dir, and
  do not start another ghc-api server against it, without the user's explicit OK.

## If user data was lost anyway

- Tell the user right away.
- Expired request logs are moved to `requests/.trash/<date moved>/` and kept
  for 7 days; look there first.
- Otherwise stop writing to that volume (no large temp files, builds or
  installs): freed clusters get reused.
- Verify read-only before declaring anything recoverable or unrecoverable.
- Keep recovery intermediates in memory or on another volume until no more raw
  reads are needed, and check any content filter against old and new data
  formats (older request logs use CRLF line endings, newer ones LF).

## Tests

`python -m pytest -q`
