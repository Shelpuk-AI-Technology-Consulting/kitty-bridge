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
too early. The window is 1,000,000 tokens: the project owner's figure
(2026-12-09), matching the model table in MiniMax's API docs and OpenRouter's
`minimax/minimax-m4` listing (both verified 2026-12-09), so the OpenRouter
dialect that the suffix rule maps onto this key agrees. Alibaba Cloud Model
Studio lists 1,048,576; as with
`MiniMax-M3.1-Flash`, the pin follows MiniMax's own, lower number (§17.3 D2),
because an over-pin stops the bridge compacting and lets the upstream reject
oversized requests.

The model is served through MiniMax's Anthropic-compatible endpoint
(`https://api.minimax.io/anthropic`), so `custom_anthropic` and
`minimax_token` profiles reach it; the regular `minimax` provider talks to
`https://api.minimax.io/v1` (Chat Completions), which is not shown to serve
M4, so it is not among the tested shapes. A plain `anthropic` profile cannot reach it:
that adapter does not read `provider_config["base_url"]` (§10.1) and always
posts to api.anthropic.com, so an operator pointing Claude Code at MiniMax
through kitty uses `custom_anthropic`. The resolver is provider-agnostic (the
provider argument is log-only), so one cloud-native key covers every profile
that names the model.

## Implementation notes

TDD: the tests were written first and failed for the right reason (the
resolver fell through to the 200k default; the launcher handed Claude Code
`200000`), then the catalog row turned them green.

- `tests/test_model_context_packaged_catalog.py`: the row joins
  `EXPECTED_CATALOG` (all provider variants, file equality, precedence over
  `provider_config`), the `minimax/MiniMax-M4` suffix spelling, and
  `TestMiniMaxM4Profiles`, which resolves through validated `Profile`
  objects for each profile shape that can reach the model and for an
  all-M4 balancing pool.
- `tests/test_launch_orchestrator.py`: `TestOneMillionWindowReachesClaudeCode`
  runs `launch_async` with the real `ClaudeAdapter` and the real packaged
  catalog, and asserts the spawned child sees
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000` for `custom_anthropic` and
  `minimax_token` MiniMax-M4 profiles. The class also carries the
  DeepSeek-Flash rows recorded in `deepseek_flash_context_window.md`.

Rollout: installed clients that hold a synced catalog cache pick the row up
from the repository's default branch within the 24 h sync window; others get
it with the next release.
