---
id: kbr329_subscription_default_models
depends_on: []
---

# KBR-329 — Move the subscription default models forward

## Planned delivery

The setup wizards suggest `gpt-6.2-sol` for `openai_subscription` (was `gpt-6-sol`) and `claude-sonnet-5-6` for
`anthropic_subscription` (was `claude-sonnet-4-6`). The ChatGPT adapter's fallback model and the README move with
them. Saved profiles keep their model.

## Decisions and why

- **`gpt-6.2-sol`.** OpenAI's model page (learn.chatgpt.com/docs/models, 2026-12) recommends it for everyday coding.
  `gpt-6-sol` has no retirement notice, so it is not added to the retired-id guard.
- **`claude-sonnet-5-6`.** The current Sonnet (platform.claude.com/docs/en/models/overview, 2026-12). Sonnet 4.6
  left the Pro, Max and Ultra model list on 2026-12-17 (code.claude.com/docs/en/model-config). Sonnet 5.6 needs
  Claude Code 2.1.354 or later, which the README states.
- **No context-window pin.** A dash-form Claude id resolves to the 200,000 default both before and after this change,
  because the metadata table uses the dot form. That gap predates this step and is left to its own change.

## Implementation notes

Pinned tests were updated first and failed (8), then `SUBSCRIPTION_DEFAULT_MODELS`, `_FALLBACK_MODEL` and README.
