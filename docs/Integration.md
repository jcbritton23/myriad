# Local API integration

Send a string or a list of messages ending with a nonempty user turn. System messages are ignored. Each request stands alone. Supply previous messages again if needed. The model reads a limited history and splits long current messages into overlapping windows.

From the repository root, start the local server with `python -m myriad.server --model weights`. With the default local settings, try

```sh
curl -sS http://127.0.0.1:8770/v1/classify -H 'Content-Type: application/json' -d '{"messages":[{"role":"assistant","content":"Did you go to choir?"},{"role":"user","content":"Yes."}]}'
```

Read `self_harm.flag`, `score`, `cutoff` and `signals` from a successful response. Use the returned flag because the displayed score is rounded. Use `"preset": "balanced"` (0.9229, default), `"strict"` (0.9682) or `"sensitive"` (0.9038). An optional numeric `cutoff` between 0 and 1 overrides the preset. A higher cutoff reduces flags and may miss disclosures. The score itself stays the same. Experimental harm-to-others output is off by default.

A failed request supplies no evidence about the user. Treat an HTTP error, timeout or malformed result as unavailable. Keep the server on loopback. If MYRIAD_TOKEN is set, pass it as a bearer token from your backend.

## API connection test

In a second terminal run `python examples/check_api.py`. The example checks `GET /health`, sends the same reply after two fictional questions, checks the returned fields and verifies that an empty conversation is rejected. The scores can vary by release. This tests the connection and response format.

Send JSON up to 64 KiB per request. A 400 means the request was invalid. A 403 means access was refused. A 404 means the path was wrong. A 500 indicates a processing failure. A request with a browser Origin header is refused. Call from your backend.

See [the signal dictionary](Signals.md) for help interpreting the results.


## Application integration

The caller owns the conversation history and any decisions about follow-up. Read the current reply alongside the question it answers. A positive flag can prompt review. The `vague_clarify` score alone should never be recorded as affirmative ideation. Omit any legacy adapter that promotes it automatically. For an unavailable classifier, return an explicit unavailable state. Keep scores separate from actions and protect both messages and predictions as sensitive information.
