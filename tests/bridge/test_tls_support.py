"""Tests for R6: TLS support."""

from __future__ import annotations

import errno
import io
import sys
from pathlib import Path

import pytest

import kitty.bridge.server as server_module
import kitty.io_encoding
from kitty.bridge.server import BridgeServer
from kitty.providers.zai import ZaiRegularAdapter

from .tls_certs import generate_self_signed_cert


def _make_server(**kwargs):
    return BridgeServer(
        adapter=None,
        provider=ZaiRegularAdapter(),
        resolved_key="test-key",
        model="gpt-4o",
        provider_config={},
        **kwargs,
    )


class TestTLSSupport:
    """TLS configuration for the bridge server."""

    @pytest.mark.asyncio
    async def test_tls_cert_and_key_enables_https(self, tmp_path: Path):
        """Providing both cert and key enables HTTPS."""
        cert, key = generate_self_signed_cert(tmp_path)
        server = _make_server(tls_cert=str(cert), tls_key=str(key))
        port = await server.start_async()
        try:
            import aiohttp

            # Connect without TLS verification (self-signed)
            conn = aiohttp.TCPConnector(ssl=False)
            async with (
                aiohttp.ClientSession(connector=conn) as session,
                session.get(f"https://127.0.0.1:{port}/healthz") as resp,
            ):
                assert resp.status == 200
        finally:
            await server.stop_async()

    @pytest.mark.asyncio
    async def test_only_cert_raises_error(self, tmp_path: Path):
        """Providing only tls_cert without tls_key raises an error."""
        cert = tmp_path / "cert.pem"
        cert.write_text("dummy")
        with pytest.raises(ValueError, match="tls_key"):
            _make_server(tls_cert=str(cert), tls_key=None)

    @pytest.mark.asyncio
    async def test_only_key_raises_error(self, tmp_path: Path):
        """Providing only tls_key without tls_cert raises an error."""
        key = tmp_path / "key.pem"
        key.write_text("dummy")
        with pytest.raises(ValueError, match="tls_cert"):
            _make_server(tls_cert=None, tls_key=str(key))

    @pytest.mark.asyncio
    async def test_no_tls_works_as_http(self):
        """Without TLS, the server serves plain HTTP."""
        server = _make_server()
        port = await server.start_async()
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session, session.get(f"http://127.0.0.1:{port}/healthz") as resp:
                assert resp.status == 200
        finally:
            await server.stop_async()


class TestTLSWarning:
    """Warning on non-localhost binding without TLS."""

    def test_non_localhost_without_tls_warns(self, capsys):
        """Binding to 0.0.0.0 without TLS should print a warning."""
        server = _make_server(host="0.0.0.0")
        # Check that _check_tls_warning is called during start_async
        # We test the method directly for simplicity
        assert server._should_warn_no_tls() is True

    def test_localhost_without_tls_no_warn(self):
        server = _make_server(host="127.0.0.1")
        assert server._should_warn_no_tls() is False

    def test_non_localhost_with_tls_no_warn(self, tmp_path: Path):
        cert, key = generate_self_signed_cert(tmp_path)
        server = _make_server(host="0.0.0.0", tls_cert=str(cert), tls_key=str(key))
        assert server._should_warn_no_tls() is False


class _FailingStream(io.StringIO):
    """A ``stderr`` stand-in whose every write raises one prepared error."""

    def __init__(self, error: OSError) -> None:
        """Remember the error to raise.

        Args:
            error: What :meth:`write` raises.
        """
        super().__init__()
        self._error = error

    def write(self, text: str) -> int:
        """Fail the way a write to an unusable stream does.

        Args:
            text: Ignored.

        Raises:
            OSError: Always, the prepared one.
        """
        raise self._error


class _NoSocketRunner:
    """Stand-in for ``web.AppRunner``: the warning is what these cases study."""

    sites: tuple = ()

    def __init__(self, app: object) -> None:
        """Accept the application and ignore it.

        Args:
            app: The aiohttp application.
        """

    async def setup(self) -> None:
        """Do nothing."""


class _NoSocketSite:
    """Stand-in for ``web.TCPSite`` that binds nothing."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Accept any arguments and ignore them.

        Args:
            *args: Ignored.
            **kwargs: Ignored.
        """

    async def start(self) -> None:
        """Do nothing."""


class TestTLSWarningOnAClosedPipe:
    """The no-TLS warning must not stop a bridge whose parent has stopped listening (KBR-219)."""

    @staticmethod
    def _arrange(monkeypatch: pytest.MonkeyPatch, error: OSError) -> tuple[BridgeServer, list[bool]]:
        """Build a server whose warning will fail with ``error``.

        Args:
            monkeypatch: Pytest's patcher.
            error: What writing the warning raises.

        Returns:
            The server, and a list that gains one item per call to
            ``relinquish_output_streams``.
        """
        relinquished: list[bool] = []
        # The real helper would redirect pytest's own file descriptors.
        monkeypatch.setattr(kitty.io_encoding, "relinquish_output_streams", lambda: relinquished.append(True))
        # Crash handlers are process-wide and log to the developer's home directory.
        monkeypatch.setattr(server_module, "_setup_crash_handlers", lambda *args, **kwargs: None)
        monkeypatch.setattr(server_module.web, "AppRunner", _NoSocketRunner)
        monkeypatch.setattr(server_module.web, "TCPSite", _NoSocketSite)
        server = _make_server(host="0.0.0.0")
        monkeypatch.setattr(sys, "stderr", _FailingStream(error))
        return server, relinquished

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(BrokenPipeError(), id="broken-pipe-without-errno"),
            pytest.param(BrokenPipeError(errno.EPIPE, "Broken pipe"), id="broken-pipe"),
            pytest.param(OSError(errno.EINVAL, "Invalid argument"), id="windows-closed-pipe"),
        ],
    )
    async def test_a_closed_pipe_is_survived(self, monkeypatch: pytest.MonkeyPatch, error: OSError):
        """Start-up finishes, and the dead streams are given up once."""
        server, relinquished = self._arrange(monkeypatch, error)

        await server.start_async()

        assert relinquished == [True]

    @pytest.mark.asyncio
    async def test_another_write_error_still_propagates(self, monkeypatch: pytest.MonkeyPatch):
        """A full disk is not a closed pipe, and keeps failing loudly."""
        server, relinquished = self._arrange(monkeypatch, OSError(errno.ENOSPC, "No space left on device"))

        with pytest.raises(OSError, match="No space left"):
            await server.start_async()

        assert relinquished == []
