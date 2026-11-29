---
id: windows_closed_pipe_tls_warning
depends_on: [t_i4_background_bridge_ownership]
---

# The no-TLS warning survives a closed pipe on Windows

## Planned delivery

`BridgeServer.start_async` treats `OSError(EINVAL)` from the warning like `BrokenPipeError`.

## Decisions and why

`SYSTEM_DESIGN.md` section 1.4, D9.

## Implementation notes

- Unit cases are in `tests/bridge/test_tls_support.py`; they bind no socket.
- A sandboxed runner bound to `0.0.0.0` with its pipe closed reached ready on Windows (2026-11-29).
- `test_a_child_printing_after_its_parent_pipe_closed_still_comes_up` now passes its body on
  Windows; its teardown still errors in `_really_alive` (`os.kill(pid, 0)`), not fixed here.
