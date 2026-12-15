---
id: codex_cli_gpt62_gate
depends_on: []
---

# Raise the impersonated Codex CLI version for GPT-6.2

Bumps `CODEX_CLI_VERSION` (`src/kitty/codex_identity.py`) from `0.154.0` to
`0.171.0`, raises the floor in `TestTheIdentityMeetsOpenAisClientGates` from
`(0, 153, 0)` to `(0, 166, 0)`, and pins the GPT-6.2 ids (`gpt-6.2-sol`,
`gpt-6.2-astra` and their `-pro` variants) at 1,050,000 tokens in the overrides
catalog. Design of record: `SYSTEM_DESIGN.md` §15 (identity) and
§17 (context windows).

## Why

A user's `openai_subscription` profile with model `gpt-6.2-sol` failed every
request with `OpenAI subscription error 400:`. The debug log showed the upstream
body `{"error": {"message": ""}}` on all ten attempts: the signature of a
model client gate (§15), the same failure GPT-6 Astra caused at `0.128.0`.

- GPT-6.2 Sol and Astra require Codex CLI ≥ 0.166.0 (OpenAI Help Center, as
  quoted by Enjoy Agentic Industries, "GPT-6.2 Astra and Sol are out in Codex",
  2026-11).
- Codex CLI 0.171.0 (2026-11-20, ChatGPT & Codex changelog) added both models to
  Codex's model catalog and made Sol the default, so it is the lowest real
  release known to request them.

The same log showed `No context window found for openai_subscription/gpt-6.2-sol;
assuming 200000 tokens`: the model is not yet in the OpenRouter metadata
snapshot. Third-party listings of `openai/gpt-6.2-sol` (pi.dev, Maxim's Bifrost
model library, TypingMind) give 1,050,000, the figure the snapshot already
holds for `openai/gpt-6-sol` and `openai/gpt-6.1-sol`. OpenAI's model page gives
the same window for GPT-6.2 Astra. The `-pro` variants follow the family
pattern: every GPT-6 `-pro` row in the snapshot matches its base id at
1,050,000. No per-id source confirms them yet, so they take the family's
figure, the lower one; §17.3 D5 records that exception to D2.

## Tests (written first, seen failing)

- `tests/test_upstream_identity_consistency.py`: the floor is now
  `_KNOWN_CLIENT_GATE = (0, 166, 0)`; red at `0.154.0`, green at `0.171.0`.
- `tests/test_model_context_packaged_catalog.py`: the four GPT-6.2 ids join
  `EXPECTED_CATALOG`, each with an `openai/`-prefixed suffix row, a priority
  row and a case in `TestGpt62SubscriptionProfile` (a validated
  `openai_subscription` profile).

## Validation and rollout

CI cannot reach the Codex backend (live probing is banned in `tests/`), so the
project owner runs the failing `gpt-6.2-sol` profile against the change before
merge, as §15.2 requires. Done 2026-12-15: the owner's `gpt-6.2-sol`
profile, which had failed with the empty-body 400, answered in Claude Code on
the PR branch. Ships in 1.25.1. The catalog pin also reaches clients
with a synced overrides cache within 24 h of the merge. The version bump needs
the release.
