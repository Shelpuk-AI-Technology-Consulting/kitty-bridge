---
id: kbr330_context_window_sizes
depends_on: [kbr329_subscription_default_models]
---

# Context window sizes for subscriptions and current Claude models (KBR-330)

Design: SYSTEM_DESIGN §17.3 D6 and D7.

## Implementation notes

- `providers/model_context.py`: `_SUBSCRIPTION_WINDOWS` is a ceiling for `openai_subscription`;
  `_CLAUDE_1M_MODELS` is a fallback for Anthropic's dash-form ids. The synced pin catalog is unchanged.
- To refresh the subscription table, read `context_window` in openai/codex
  `codex-rs/models-manager/models.json`.
- Open: Codex offers `gpt-6.3-astra` only to client 0.177.0 or newer; Kitty reports 0.171.0.
- Not verified against the service: whether it rejects a subscription request above the Codex default.
