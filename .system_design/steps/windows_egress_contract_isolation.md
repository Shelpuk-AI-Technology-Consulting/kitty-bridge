---
id: windows_egress_contract_isolation
depends_on: []
---

# The CLI contract tests never touch the real Windows config directory

## Planned delivery

`tests/test_review_workflow_cli_contract.py` redirects kitty with
`WIN_PD_OVERRIDE_LOCAL_APPDATA` and refuses to build a child environment whose config directory is
outside the temporary one.

## Decisions and why

`TEST_SUITE.md` section 8.2, the KBR-220 bullet. The refusal protects a developer whatever
platformdirs does with the redirect.

## Implementation notes

- `_kitty_env` calls `_resolved_config_dir(env, config_dir)`, so every kitty child is checked.
- The resolver child is decoded as UTF-8: the locale codepage garbled a non-ASCII temporary path.
- Red then green on Windows, 2026-11-29. The real config directory was byte-identical after a run
  with no outer override. The macOS and Linux legs have not been run.
