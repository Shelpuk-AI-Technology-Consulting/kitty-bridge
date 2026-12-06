---
id: subscription_mcp_replay_beta
depends_on: [subscription_relay_recovery]
---

# The subscription relay declares the MCP beta for replayed MCP blocks

## Planned delivery

When a relayed Messages body holds `mcp_tool_use` or `mcp_tool_result`, the relay adds
`mcp-client-2025-11-20` to `anthropic-beta`, unless the client already names an `mcp-client-*` value.
The body is unchanged. Register row M35.

## Decisions and why

SYSTEM_DESIGN §16.1 (*Replayed MCP blocks*) holds the rule and its limits; §16.2 holds why a header
was chosen over removing or rewriting the blocks.

## Implementation notes

- `_has_mcp_blocks` and `_declare_mcp_replay_beta` in `bridge/server.py`; one call in
  `_relay_subscription_messages`, which both relay entries use.
- aiohttp's client drops a header line when two names differ only in case, so that case is tested on
  the helper rather than through the bridge.
- Corpus trigger and complement cases for M35 are owed.
- `custom_anthropic` is not covered; its four tests in `test_glm_to_claude_history.py` fail.
- Live check, 2026-11-27: Claude Code's own request (13 tools, adaptive thinking, stream) plus a
  synthetic GLM turn, through a real `BridgeServer`, on `claude-haiku-5-5` and `claude-sonnet-5-5`:
  400 with the rule disabled, 200 with it, and both models read the tool result. Haiku also remarked
  that the tool in the history is not one it has.
