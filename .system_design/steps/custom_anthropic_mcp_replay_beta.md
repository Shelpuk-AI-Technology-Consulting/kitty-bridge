---
id: custom_anthropic_mcp_replay_beta
depends_on: [subscription_mcp_replay_beta]
---

# `custom_anthropic` declares the MCP beta for replayed MCP blocks

## Planned delivery

`ProviderAdapter.declares_mcp_replay_beta`, true for `custom_anthropic`;
`BridgeServer._build_upstream_headers` adds the beta for a body holding MCP blocks. Register row M35
now covers both providers.

## Decisions and why

SYSTEM_DESIGN §16.1 (*Replayed MCP blocks*). The header serves endpoints that run Claude. MiniMax
refuses the block types whatever the beta, so it is not served.

## Implementation notes

Success against a Claude endpoint through this adapter rests on Anthropic's documentation and the
fake upstream; it was not probed live, for want of an API key.
