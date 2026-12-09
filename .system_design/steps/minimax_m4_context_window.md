---
id: minimax_m4_context_window
depends_on: []
---

# Pin MiniMax M4's 1M context window

Adds one row to the pin catalog
(`src/kitty/providers/model_context_overrides.json`): `MiniMax-M4: 1000000`,
plus the pinning-test coverage. Design of record: `SYSTEM_DESIGN.md` §17.

## Why

`MiniMax-M4` is absent from both catalogs, so every launch path resolved
`DEFAULT_CONTEXT_TOKENS` (200,000): Claude Code was told its window was 200k
(`CLAUDE_CODE_MAX_CONTEXT_TOKENS`) and the bridge compacted about five times
too early. The window is 1,000,000 tokens, at the project owner's direction
(2026-12-09).

The model is served through MiniMax's Anthropic-compatible endpoint
(`https://api.minimax.io/anthropic`), so profiles reach it as
`custom_anthropic`, `minimax`, `minimax_token`, or a plain `anthropic`
profile whose `provider_config["base_url"]` points at that endpoint. The
resolver is provider-agnostic (the provider argument is log-only), so one
cloud-native key covers all four.

## Implementation notes

TDD: the tests were written first and failed for the right reason (the
resolver fell through to the 200k default; the launcher handed Claude Code
`200000`), then the catalog row turned them green.

- `tests/test_model_context_packaged_catalog.py`: the row joins
  `EXPECTED_CATALOG` (all provider variants, file equality, precedence over
  `provider_config`), the `minimax/MiniMax-M4` suffix spelling, and
  `TestMiniMaxM4Profiles`, which resolves through validated `Profile`
  objects for each of the four profile shapes and for an all-M4 balancing
  pool.
- `tests/test_launch_orchestrator.py`: `TestMiniMaxM4WindowReachesClaudeCode`
  runs `launch_async` with the real `ClaudeAdapter` and the real packaged
  catalog, and asserts the spawned child sees
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000` for `anthropic`,
  `custom_anthropic` and `minimax_token` profiles.

Rollout: installed clients that hold a synced catalog cache pick the row up
from the repository's default branch within the 24 h sync window; others get
it with the next release.
