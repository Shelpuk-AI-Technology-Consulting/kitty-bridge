---
id: messages_wire_usage_attribution
depends_on: []
---

# Count Messages-wire token usage in `models_served` (issue #316)

On the `/v1/messages` forwarding branch, which covers native passthrough
(`custom_anthropic` and the other `use_native_messages` adapters) and KBR-227's
Messages-routed translated adapters, each turn was recorded with
`_log_usage(None)`. The completion counted, but `input_tokens` and
`output_tokens` in `models_served` stayed `0`, so session summaries and
`GET /stats` could not attribute token cost to the model that ran. The native
non-streaming reply had the same gap: its `usage` block uses Anthropic's names,
and `_log_usage` reads only the Chat Completions names.

## Change

- `_AnthropicSseUsageReader` (`bridge/server.py`) buffers raw chunks into lines
  and passes each complete line to `_anthropic_sse_usage`, the parser the
  subscription relay already uses. A newline-less run past
  `_SSE_MAX_LINE_BYTES` is dropped, and reading resumes at the next line.
- The streaming branch feeds the reader only the bytes `PreambleHold`
  releases, after writing them, and records the turn with `_log_usage(reader.usage)`.
  A discarded empty attempt therefore bills nothing, and the forwarded bytes are
  unchanged.
- The non-streaming handler maps a native `type: "message"` reply through
  `_anthropic_usage_for_attribution`. A Chat Completions-shaped reply
  (translated, or KBR-237's fallback) is recorded as before.

## Tests (written first, seen failing)

`tests/bridge/test_messages_wire_usage_attribution.py`:

- **Streamed turns:** a streamed turn on `custom_anthropic`, `anthropic`,
  `minimax_token`, `zai_anthropic` and an `opencode_go` Messages-routed model
  records the upstream's input and output tokens.
- **Native passthrough:** the client still receives the upstream body byte for
  byte, and a stream with no usage blocks still counts one completion.
- **Non-streaming:** a native reply records its tokens.
- **The reader on its own:** it reads events split across 7-byte chunks, ignores
  a stream with no usage, and resumes after an over-cap line.

## Review follow-ups (shipped with 1.26.0)

Landed after the merge, from the review of #322:

- **Drain before capping.** Complete lines are read before the line cap is
  applied, so one over-cap block (a `PreambleHold` release at its 10 MiB cap)
  keeps the usage on its terminated lines. The subscription relay's similar
  block is left as it is: it reads `upstream.content` chunk by chunk, with no
  hold to hand it a 10 MiB block, and
  `TestSubscriptionStreamLineCap` pins its cap-first warning.
- **Deeply nested lines.** `_anthropic_sse_usage` also catches
  `RecursionError`, so a hostile or buggy `data:` line cannot end a healthy
  stream.
- **End-of-stream flush.** `_AnthropicSseUsageReader.flush()` reads a final
  line the body left unterminated; the forwarding branch calls it however
  its read loop is left. The subscription relay has no such flush yet.

## Out of scope

The issue's optional cache counters (`cache_read_input_tokens`,
`cache_creation_input_tokens`) would add fields to `models_served` and the
`/stats` contract, so they are left for a separate change. The README now
states that the input total excludes cached input on Anthropic Messages
backends.
