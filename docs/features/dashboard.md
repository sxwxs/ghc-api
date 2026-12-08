# Dashboard and request log

| Page | Use it to |
|---|---|
| `/` | See totals and per-model and per-endpoint statistics |
| `/requests` | Browse and search recent requests and their full bodies |
| `/live` | See what is running now and which model is slow |
| `/request-stats` | Chart size, duration, and token distributions over daily log files |
| `/request-perf` | Compare speed and latency across days |

Every page shares the same navigation bar. Less frequent pages (Runtime Config
Override, Code Agent, Request Stats, Historical Performance, raw JSON
endpoints) are under **Other**.

## Request log

Every finished request is appended as one JSON line to
`<config dir>/requests/YYYY-MM-DD.jl`. The record is complete: request headers
(with credentials redacted), the client's original body, the body sent
upstream, and the full response or every raw SSE `data:` payload. Nothing is
truncated; images are kept as base64. **This file is the only copy of the
bodies**: the in-memory request list keeps metadata and the record's file
offset, and the request browser reads details from disk.

- **Retention.** `request_log_retention_days` (default 7; `0` keeps files
  forever). At startup and on the first request of each day, expired files are
  moved to `requests/.trash/<date moved>/` and deleted 7 days later. To
  restore one, move it back into `requests/`. Only the server expires files,
  and only files named `YYYY-MM-DD.jl`; scripts and tests that import
  `ghc_api` never do.
- **Restart.** The request list is refilled in the background from the newest
  records (up to `cache_max_entries`). Restored requests are listed but do not
  count in `/api/stats` or `/live`, which describe the current run.
- **Full-text search.** The **Full-text** toggle in `/requests`
  (`/api/requests/search`) scans the files. It covers the last 24 hours by
  default; `hours=0` searches every retained day.
- **Export.** The daily files are the export. Copy them into another
  instance's `requests/` folder to analyze them there.
- Web IQ and AnySearch calls are logged as requests too, with zero tokens.

## Live throughput

`/live` covers the **current run only** and resets on restart. For a chosen
window (5m to 24h, or since start) it shows:

- **Running now**: streaming requests in flight, with model, endpoint, state,
  elapsed time, and time to first token once known. Non-streaming requests
  appear only when they finish.
- **Speed by model**: tokens per second (median and p10/p90 across requests),
  time to first token, duration, request and error counts, and token volume.
- **Endpoints**: requests, errors, and output tokens per endpoint.

How to read the numbers:

- **Time to first token (TTFT)** runs from when ghc-api received the request
  to the first upstream event with model output (text, thinking, or a tool
  call; envelope events such as `message_start` do not count).
- **Tokens per second** is output tokens divided by generation time, which is
  the duration minus TTFT. Upstream queueing therefore shows up as a high
  TTFT, not as a low speed.
- Non-streaming requests have no TTFT; their whole duration counts as
  generation time.
- Requests with no output tokens or under 0.05 s of generation are left out of
  speed figures but still counted as requests and errors.

Samples are kept in memory, up to `perf_sample_capacity` requests. A window
longer than the kept samples is marked as truncated. Every request record also
carries `ttft` and `tokens_per_second`, so they appear in `/requests` and in
the log files.

## Request statistics

`/request-stats` charts request size, duration, and token distributions over
selected daily files, overall, by model, or by HTTP status. Click a histogram
bar to list the requests in it, then open one at `/request-file-detail`, which
reads the original log line and checks its SHA-256. Detail links stay valid
while the log file is unchanged. Details are limited to 256 MiB per line.

Scans run in the background and write a small index per log file under
`requests/.request-stats-index/`. Indexes hold numbers and file offsets, never
bodies or headers. Unchanged files reuse their index, appended files are
indexed incrementally, and replaced or corrupt files are rebuilt.

Token columns follow the logged fields: uncached input (`input_tokens`),
cache write (`cache_creation_input_tokens`), cache read
(`cache_read_input_tokens`), output (`output_tokens`), and their total. Failed
attempts are included and usually have zero tokens.

## Historical performance

`/request-perf` compares requests across days (up to 366 files). Select files
and click **Analyze performance**; nothing is scanned when the page opens. It
shares indexes, job progress, and cancellation with `/request-stats`, and only
one job runs at a time.

The report covers effective speed, TTFT and decode speed, latency
percentiles, daily trends and usage, an hourly heatmap, context-size buckets,
duration versus output, comparisons by model, upstream, and endpoint, and
slowdown indicators. Date and model filters apply to every chart. Slowdown
indicators show correlation, not cause.

- **Effective TPS** is total output divided by total duration, over
  successful requests with output. Failed, cancelled, and zero-output requests
  count toward request totals but not speed.
- **Measured timing** uses the logged `ttft`; decode speed is output divided
  by (duration minus TTFT). When older logs lack `ttft`, tables use a
  clearly labeled estimate fitted from duration and output, which can be noisy
  for small samples.
- **Percentiles** are approximate (48 logarithmic bins).
- **Context** is input plus cache read plus cache write tokens. A request with
  an invalid token field is left out of context figures only.
- Invalid or truncated log lines are reported, not guessed at. Times are
  server-local.

The first analysis of a file indexed by an older version rebuilds its index,
which can take minutes for a large archive. There is no per-request
drill-down; use `/request-stats` for that.

The API is `POST /api/request-stats/jobs` with
`{"files": ["2026-07-14.jl"], "kind": "performance"}`. Without `kind`, a
statistics job runs.
