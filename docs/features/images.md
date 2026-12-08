# Images

Image models such as `gpt-image-2.5-flare` use their own endpoints, not Chat
Completions or Responses:

- `POST /v1/images/generations`
- `POST /v1/images/edits`

ghc-api accepts only the endpoints a model advertises in the catalog. The
`chat_completions_model_support` overrides never apply to image models.

```bash
# Generate one low-quality image (the response contains data[].b64_json).
curl http://127.0.0.1:8313/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-image-2.5-flare","prompt":"A blue circle on white","size":"1024x1024","quality":"low","n":1}'

# Edit an image. Repeat image[] for several reference images; mask is optional.
curl http://127.0.0.1:8313/v1/images/edits \
  -F model=gpt-image-2.5-flare \
  -F 'prompt=Change the circle to red' \
  -F quality=low \
  -F 'image[]=@circle.png'
```

## Behavior

- Parameters are forwarded as sent, so Copilot reports unsupported options.
  Responses, including image bytes, usage, and provenance metadata, are
  returned unchanged.
- Generation (JSON) and editing (multipart) have been verified against
  Copilot. JSON edit bodies are forwarded for Copilot to validate.
- Non-streaming only: `stream: true` returns HTTP 400.
- Uploads are limited to 50 MiB per request. Raise your reverse proxy's limit
  to match (nginx defaults to 1 MiB).
- **Image requests are never retried automatically**, not even after a
  timeout. A timed-out request may have completed and been billed; check usage
  before resubmitting.
- Images are billed separately against Copilot AI credits, and organization
  model policies apply. See
  [GitHub's image generation documentation](https://docs.github.com/en/copilot/concepts/agent-capabilities/agent-powered-workflows-and-operations/image-generation).
- Model mappings, statistics, and per-user usage work as on the other APIs.
  The request log records uploads and generated images in full, as base64.

## In `/chat`

Selecting a model labeled `[image]` switches `/chat` to **Image** mode. Choose
Generate or Edit, size, quality, output format, and count. Upload reference
images, or click **Use as reference** on a result. **Download original** saves
the image without re-encoding. Search tools and chat history are not sent to
image models. Raw mode can call the Images endpoints too.

Results are stored in the browser's IndexedDB; session history keeps only
references. If browser storage is blocked or full, the current result can
still be downloaded. Clearing browser data removes saved previews, so download
originals you want to keep.
