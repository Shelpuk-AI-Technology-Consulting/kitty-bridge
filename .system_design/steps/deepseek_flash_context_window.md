---
id: deepseek_flash_context_window
depends_on: []
---

# Pin DeepSeek Flash's 1M context window

Adds one row to the pin catalog
(`src/kitty/providers/model_context_overrides.json`): `deepseek-flash: 1000000`,
plus the pinning-test coverage. Design of record: `SYSTEM_DESIGN.md` §17.

## Why

`deepseek-flash` (spelled `DeepSeek-Flash` in the project owner's profiles) is
absent from both catalogs under that name: OpenRouter only lists the alias
`~deepseek/deepseek-flash-latest`, which no matching rule maps onto it. So every
launch path resolved `DEFAULT_CONTEXT_TOKENS` (200,000), and Claude Code and the
bridge compacted about five times too early.

The window is 1,000,000 tokens, the project owner's figure (2026-12-14).
DeepSeek's Anthropic API guide names `deepseek-flash` as a model id on
`https://api.deepseek.com/anthropic`, and maps `claude-sonnet` and
`claude-haiku` names onto it. DeepSeek's docs do not state the number;
Tencent Cloud TokenHub lists the model with a 1M window, and a Fireworks
router listing gives 1,000,000. The packaged metadata snapshot carries a third
figure for the same model: OpenRouter's alias `~deepseek/deepseek-flash-latest`
is listed at 1,048,576, so that alias spelling keeps resolving the metadata
table's higher figure while this key resolves 1,000,000. As for `MiniMax-M4`,
the pin takes the lower figure (§17.3 D2): an over-pin stops the bridge
compacting and lets the upstream reject oversized requests.

The key is DeepSeek's own lowercase id. Lookups are case-insensitive, so the
owner's `DeepSeek-Flash` spelling exact-matches it, and `deepseek/DeepSeek-Flash`
reaches it through the key-as-suffix rule.

## Reachable shapes

- `custom_anthropic` with `provider_config.base_url` set to
  `https://api.deepseek.com/anthropic`, the shape the project owner runs.
- `custom_openai` with `provider_config.base_url` set to
  `https://api.deepseek.com/v1`, the DeepSeek setup the README documents.
  DeepSeek's Models & Pricing page names `deepseek-flash` as the model id on
  its OpenAI-format endpoint too.

A plain `anthropic` profile cannot reach DeepSeek, because that adapter ignores
`base_url` (§10.1).

DeepSeek's Anthropic endpoint also serves `claude-sonnet` and `claude-haiku`
names as aliases of `deepseek-flash`, but those spellings do not get this pin:
no catalog key matches them, so a profile that names the model `claude-sonnet`
still resolves the 200,000 default. Pinning them is not the fix, because the
catalog is provider-agnostic and the pin would hand every real Anthropic
`claude-sonnet` profile a wrong 1M window. Profiles should name the model
`deepseek-flash` (or `DeepSeek-Flash`) to get the 1M window.

`deepseek-pro` is not pinned either, because it is not a DeepSeek API id:
DeepSeek's Models & Pricing page lists `deepseek-flash` and `deepseek-v4-pro`.
`deepseek-v4-pro` already resolves 1,048,576 through the metadata table
(`deepseek/deepseek-v4-pro`, via the suffix rule); `deepseek-pro` exists only
as OpenRouter's `~deepseek/deepseek-pro-latest` alias and falls to 200,000.

## Tests (written first, seen failing)

- `tests/test_model_context_packaged_catalog.py`: the catalog row in
  `EXPECTED_CATALOG` (resolved under every cloud-native provider and above
  `provider_config["context_window"]`), the `deepseek/DeepSeek-Flash` suffix
  row, and `TestDeepSeekFlashProfiles`: both spellings through a validated
  `custom_anthropic` and `custom_openai` `Profile`, and a balancing pool of
  DeepSeek-Flash and MiniMax-M4 members.
- `tests/test_launch_orchestrator.py`: `TestOneMillionWindowReachesClaudeCode`
  gains DeepSeek-Flash rows for both shapes, so the spawned Claude Code child sees
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000`.

## Rollout

Installed clients that hold a synced catalog cache pick the row up from the
repository's default branch within the 24 h sync window; others get it with
the next release (1.25.0).
