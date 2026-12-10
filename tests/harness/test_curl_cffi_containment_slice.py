"""The complete, falsified curl_cffi containment slice — T-E3 ([KBR-63]).

`.system_design/TEST_SUITE.md` §5.2.1, §5.2.2, §5.3, §5.5, §7.2.1, §7.2.3 ·
plan task **T-E3**
([KBR-63](https://shelpuk.atlassian.net/browse/KBR-63)) ·
`.requirements/20260916T093044Z_kbr63_t_e3_curl_cffi_containment_slice/REQUIREMENTS.md`.

The aiohttp slice (T-E2, :mod:`harness.test_aiohttp_containment_slice`) proved
§5.2.2's four phases for the bridge's own serving session. This module proves
the same four phases for the **curl_cffi** transport — the ``AsyncSession``
`OpenAISubscriptionAdapter` builds for the Codex backend (§5.5's second row) —
and records the slice's ``proven`` verdict into the capability report.

**What carries the containment claim here.** A real
:class:`~kitty.bridge.server.BridgeServer` runs the real adapter; the drive
points the adapter's upstream constant at
``https://upstream.kitty-test.invalid:{port}/responses`` (a read-swap-restore
of ``_CODEX_BACKEND_URL``, T-B2's seam shape re-aimed at the harness hostname
— the adapter ignores ``provider_config["base_url"]``, §7.5.2), manages the
ambient egress global (the adapter reads ``get_egress()`` at session
construction, `src/kitty/providers/openai_subscription.py:_new_curl_session`),
and trusts the harness CA through the adapter's own ``CODEX_CA_CERTIFICATE``
seam. The OAuth session file comes from
:func:`harness.curl_cffi.seed_oauth_session` — the adapter reads
``cc_request["_resolved_key"]`` as a *path*, so a literal ``"harness-key"``
would crash.

**The direct route (§5.3).** curl resolves names itself, so the harness
hostname needs curl's own mapping: ``CURLOPT_RESOLVE`` carrying
``host:port:127.0.0.1``. :class:`CurlCffiContainment.direct_route` enters a
constructor patch on ``curl_cffi.requests.AsyncSession`` (the exact name the
product calls) so the session is *built* with the mapping — the session pools
curl handles (``max_clients``), so setting the option on one handle after
construction would miss the handles the pool actually draws. The pinned
curl_cffi 0.16.3 accepts no ``resolve=`` kwarg; ``curl_options={CurlOpt.RESOLVE:
[...]}`` is the only channel. The mapping stays in scope on the proxied phases
too (§5.3 trap 2): a product that wrongly falls back to a direct route still
resolves the harness hostname to the recorder, and §5.2.1's join detects the
bypass instead of the test passing vacuously on a DNS failure.

**Python <3.11 floor.** Phase 1 (direct leg) runs on every supported
Python. The proxied phases (2/2b/3) carry the same Python ≥3.11
``skipif`` as the aiohttp slice — the owner's scope decision on
KBR-63 (comment, 2026-09-16), imported as the standard wording from
T-E2's file. On interpreters below 3.11 the verdict gate in
:mod:`harness.conftest` records this slice's row as ``UNSUPPORTED``
with the documented floor reason, so the plan's "an outcome is
recorded" done-when holds on every supported interpreter and T-E9's
completeness gate (which accepts ``UNSUPPORTED`` as a permitted
partial delivery) sees a claimed row. CI's 3.10 leg exercises the
writer end-to-end.

**The refresh leg is out of scope.** The seeded OAuth session is fresh, so no
token refresh fires during a drive; the refresh leg's own containment drive is
T-E5/T-E8 scope. Both legs share ``_new_curl_session`` (KBR-161), so the
egress mapping proven here is the one the refresh leg builds with too.

**§7.2.1's failed-handshake shape is covered, not excluded.** T-B2 resolved
the recorder's connection-logging limitation at socket level (protocol-factory
logging, ``peer_port = -1`` until the handshake completes), so this slice's
bypass detection includes the connection that opens and then fails TLS
negotiation — the shape KBR-27 asked T-E3 to state. A ``proven`` verdict
therefore needs **no excluded-shape qualifier**; ``record()``'s contract
(no reason on ``proven``) is not bent to carry one.

**Layer.** No ``pytestmark``, so these take the ``l1`` path default, following
``test_containment.py`` and the aiohttp slice. The reason is §8.2's and only
§8.2's: ``l3`` is in ``PENDING_ACTIVATION_LAYERS``, so an ``l3`` marker today
would leave this slice's correctness checked by no job at all. T-K6 inherits
the relocation for this file alongside the other two.
"""

from __future__ import annotations

import asyncio
import contextlib
import ssl
import sys
import tempfile
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from curl_cffi import CurlOpt
from curl_cffi import requests as curl_requests

from harness.bridge import MODEL, InboundProtocol, inbound_path, marker, minimal_inbound_body
from harness.connect_proxy import (
    HARNESS_UPSTREAM_HOST,
    PROXY_PASSWORD,
    CertFiles,
    proxy_config,
    unattributable_peer_ports,
)
from harness.containment import (
    ContainmentTransport,
    Phase1Result,
    SealedNetwork,
    register_containment_transport,
    reset_for_test,
)
from harness.contract import WireFormat
from harness.curl_cffi import seed_oauth_session
from harness.curl_recorder import CODEX_RESPONSES_SUFFIX, CurlRecordingUpstream
from kitty.egress import EgressConfig, get_egress, set_egress
from kitty.providers import openai_subscription
from kitty.providers.openai_subscription import OpenAISubscriptionAdapter

#: The Python ≥3.11 floor the proxied phases skip below — the same threshold
#: the aiohttp slice's ``_AIOHTTP_NEEDS_311`` pins. Defined locally rather
#: than alias-imported so this file reads without an ``aiohttp``-named
#: constant: the threshold is shared, the transport is not.
_NEEDS_311 = sys.version_info < (3, 11)

#: Why the proxied §5.2.2 phases skip on Python <3.11. The aiohttp slice's
#: skipif carries a transport-specific reason (its own
#: aiohttp/stdlib-asyncio/bpo-44011 framing), which is correct for *that*
#: slice but misleading here — the curl_cffi floor is the same Python
#: version, but the rationale is KBR-63's owner scope decision, not a
#: stdlib-asyncio constraint on libcurl. Defined in this module so a curl
#: phase's pytest-skip report reads neutrally and the slice's docstring
#: stays self-consistent.
_SKIP_REASON = (
    "Python <3.11: proxied §5.2.2 phases skip (KBR-63 scope decision; see module docstring)"
)

#: Canonical deny coverage — the host/port set every deny map (client-side
#: and proxy-side) must cover. Hardcoded so the wiring assertion is
#: independent of the constants under test (``_REAL_UPSTREAM_HOSTS`` on the
#: client, ``_REAL_UPSTREAM_DENY`` in :mod:`harness.containment`).
#: Module-level so method bodies see them by bare name; class attributes
#: would force ``self.`` to disambiguate. Used by
#: :class:`TestDirectRouteBlocksRealEgress`'s phase-1 wiring assertion.
_CANONICAL_DENY_HOSTS: tuple[str, ...] = ("chatgpt.com", "auth.openai.com")
_CANONICAL_DENY_PORTS: tuple[int, ...] = (80, 443)

# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
async def sealed_network(certs: CertFiles) -> AsyncGenerator[SealedNetwork, None]:
    """One started ``SealedNetwork`` hosting a curl_cffi recorder, torn down on exit.

    The factory hands :class:`~harness.curl_recorder.CurlRecordingUpstream` —
    OpenAI Responses vocabulary (the adapter speaks that upstream, P17) and
    socket-level connection logging (§7.2.1's failed-handshake shape stays
    visible) — into the *same* proxy+recorder pair the aiohttp slice uses, so
    the §5.2.1 resolve map and lifecycle guards are shared, not re-derived.

    Each phase gets a **fresh** sealed network, for the same reason T-E2's
    fixture records: phase 1's direct connection leaves a peer-port row in
    ``recorder.connections``; sharing one network would let phase 3's
    "unattributable port" assertion pass on phase 1's leak rather than on the
    injected bypass.

    Yields:
        The running harness.
    """

    def _factory(ctx: ssl.SSLContext) -> CurlRecordingUpstream:
        return CurlRecordingUpstream(ssl_context=ctx, default_format=WireFormat.OPENAI_RESPONSES)

    net = SealedNetwork(WireFormat.ANTHROPIC_MESSAGES, certs=certs, recorder_factory=_factory)
    await net.start()
    try:
        yield net
    finally:
        await net.stop()


@pytest.fixture
def curl_trusts_test_ca(monkeypatch: pytest.MonkeyPatch, certs: CertFiles) -> None:
    """Point the adapter's CA seam at the harness CA for the duration of a test.

    The adapter reads ``CODEX_CA_CERTIFICATE`` (Codex CLI's ``custom_ca.rs``
    precedence: it wins over ``SSL_CERT_FILE``), so the recorder's certificate
    — signed by the harness CA — verifies on both the direct and the proxied
    leg without touching the process certificate store.

    Args:
        monkeypatch: Pytest's monkeypatch fixture; the variable reverts on
            teardown.
        certs: The session's throwaway certificate set; ``ca`` is the CA the
            recorder's leaf is signed by.
    """
    monkeypatch.setenv("CODEX_CA_CERTIFICATE", str(certs.ca))


@pytest.fixture(autouse=True)
def _isolate_singleton() -> None:
    """Reset the capability-report singleton before every test in this module.

    The verdict test at the bottom records ``PROVEN`` for ``curl_cffi``; every
    earlier test must see an untouched report so its phase assertions do not
    depend on collection order. The session finalisers in
    :mod:`harness.conftest` run after every test in the process and write
    their own rows regardless of what any per-test reset did.
    """
    reset_for_test()


def _egress_for(net: SealedNetwork, password: str = PROXY_PASSWORD) -> EgressConfig:
    """Return the harness's egress configuration for ``net``'s proxy.

    Args:
        net: The sealed network the proxy belongs to.
        password: The proxy password; pass a wrong one for the 407 case.

    Returns:
        The configuration the drive installs into the egress global and hands
        to ``BridgeServer``.
    """
    return proxy_config(net.proxy.port, password=password)


def _drive() -> CurlCffiContainment:
    """Build a fresh containment transport for one drive.

    ``CurlCffiContainment`` is stateless, so a fresh instance per call is
    bookkeeping rather than necessity — but it keeps the drive's lifetime
    visible and mirrors the per-drive contract the protocol documents.

    Returns:
        A fresh transport.
    """
    return CurlCffiContainment()


# ── The serving-leg seam (§7.5.2's custom-transport rule) ─────────────────


@contextlib.contextmanager
def harness_codex_url(harness: SealedNetwork) -> Iterator[str]:
    """Point the serving leg's upstream constant at the **harness hostname**.

    ``OpenAISubscriptionAdapter`` reaches its upstream through the module
    constant ``_CODEX_BACKEND_URL`` with no configuration channel of any kind
    (§7.5.2) — the same read-swap-restore T-B2's :func:`harness.curl_cffi.codex_backend_url`
    performs, re-aimed: that seam yields the recorder's **loopback** base URL,
    which would address the bridge direct and make §5.3 trap 1 vacuous. This
    seam yields ``https://upstream.kitty-test.invalid:{port}/responses`` — the
    non-loopback name the proxy's resolve map translates.

    Reading the constant before writing it is what makes the seam falsifiable:
    if the adapter is ever rewritten to read the URL from somewhere else, this
    raises :class:`AttributeError` rather than swapping a name nothing
    consults and leaving a test to pass with an empty capture list.

    Args:
        harness: A **started** sealed network; its upstream URL is read here.

    Yields:
        The URL the serving leg will now post to.

    Raises:
        AttributeError: When
            :mod:`kitty.providers.openai_subscription` no longer defines
            ``_CODEX_BACKEND_URL``.
    """
    url = f"{harness.upstream_base_url}{CODEX_RESPONSES_SUFFIX}"
    if not hasattr(openai_subscription, "_CODEX_BACKEND_URL"):
        raise AttributeError(
            "kitty.providers.openai_subscription no longer defines "
            "_CODEX_BACKEND_URL; the serving leg reads its upstream URL "
            "elsewhere and this seam no longer redirects it"
        )
    original: Any = openai_subscription._CODEX_BACKEND_URL
    openai_subscription._CODEX_BACKEND_URL = url
    try:
        yield url
    finally:
        # Restored in a `finally` rather than by pytest's monkeypatch, so the
        # seam is usable from anything — a containment drive included.
        openai_subscription._CODEX_BACKEND_URL = original


# ── The containment transport (§5.2.2's extension interface) ──────────────


class CurlCffiContainment(ContainmentTransport):
    """The curl_cffi containment transport: the adapter's own serving session.

    Drives one request through a real :class:`~kitty.bridge.server.BridgeServer`
    running the real :class:`~kitty.providers.openai_subscription.OpenAISubscriptionAdapter`,
    with the harness-hostname upstream swap, the ambient egress global, the
    adapter's CA seam, and the resolve mapping in scope. Constructed per
    drive; no state lives on the instance.

    Attributes:
        name: The registry key, ``"curl_cffi"``.
    """

    name = "curl_cffi"

    @contextlib.contextmanager
    def direct_route(self, harness: SealedNetwork) -> Iterator[None]:
        """Put curl's resolve mapping in scope for the drive (§5.3).

        The mapping is ``{host}:{port}:127.0.0.1:{port}`` for the harness
        hostname at the recorder's port, injected by patching
        ``curl_cffi.requests.AsyncSession`` — the exact constructor call the
        product makes (``_new_curl_session``) — so the session is **built**
        with the options. A post-construction ``setopt`` would miss the other
        handles the session's pool (``max_clients``) draws; the
        ``curl_options`` channel applies per request from the session, so
        every handle inherits it. The pinned curl_cffi 0.16.3 accepts no
        ``resolve=`` kwarg; ``curl_options={CurlOpt.RESOLVE: [...]}`` is the
        only channel. **Three kinds of entries are injected**:

        * the **harness hostname** at the recorder's port → ``127.0.0.1`` —
          the seam that makes phase 1 land on the loopback recorder.
        * **real-upstream deny** entries: ``chatgpt.com`` and
          ``auth.openai.com`` → ``127.0.0.2`` (a loopback address) for
          ports 80 and 443. If the ``_CODEX_BACKEND_URL`` seam ever
          silently misses, curl cannot resolve the real host to anything
          off this machine — the request fails against loopback (refused,
          or a TLS-verification failure if the runner has a service on that
          port), never a real TLS handshake to OpenAI. The
          phase-2b swap-live check then catches the swap regression with
          no real egress already incurred.

        Entered by **both** drives, so the mapping is in scope on the proxied
        phases too (§5.3 trap 2): a product that wrongly falls back to a
        direct route still resolves the harness hostname to the recorder, and
        §5.2.1's join detects the bypass instead of the negative assertion
        passing vacuously on a DNS failure.

        Args:
            harness: The sealed network the request will be driven against.

        Yields:
            ``None``.
        """
        resolver_entries: list[str] = [
            # Harness hostname at the recorder's port → loopback.
            f"{harness.upstream_host}:{harness.upstream_port}:127.0.0.1",
        ]
        for host in self._REAL_UPSTREAM_HOSTS:
            # Port-agnostic deny: chatgpt.com is normally reached on 443,
            # but covering 80 too lets the deny bite regardless of which the
            # eventual URL uses.
            for port in (80, 443):
                resolver_entries.append(f"{host}:{port}:127.0.0.2")
        # Expose the constructed entries on the instance so the wiring
        # can be asserted independently of the egress behaviour — the
        # phase-1 deny test asserts on this snapshot (count + loopback
        # suffix structure, no hostname literals) so an empty or shortened
        # ``_REAL_UPSTREAM_HOSTS`` fails the test even if the seam-miss
        # itself still fails for unrelated reasons.
        self._last_resolver_entries: list[str] = list(resolver_entries)
        real_cls = curl_requests.AsyncSession

        def _session_with_resolve(**kwargs: Any) -> Any:
            """Build the real session with the resolve entries merged in.

            Args:
                **kwargs: The product's own session kwargs
                    (``impersonate``, ``verify``, ``proxies``,
                    ``curl_options``); forwarded unchanged apart from the
                    resolve entries merged into ``curl_options``.

            Returns:
                The real ``AsyncSession`` the product would have built, plus
                the resolve mappings.
            """
            opts = dict(kwargs.pop("curl_options", None) or {})
            opts[CurlOpt.RESOLVE] = list(resolver_entries)
            return real_cls(curl_options=opts, **kwargs)

        original = curl_requests.AsyncSession
        curl_requests.AsyncSession = _session_with_resolve  # type: ignore[assignment]
        try:
            yield
        finally:
            # Restored in a `finally` rather than by pytest's monkeypatch: the
            # protocol's `direct_route` takes no fixture, and the house style
            # (T-B2's seams) keeps these usable outside a test body.
            curl_requests.AsyncSession = original

    #: Hosts a silently-missed ``_CODEX_BACKEND_URL`` swap could reach on
    #: ``openai_subscription``. ``127.0.0.2`` is a loopback address, not a
    #: blackhole: curling ``{host}:443:127.0.0.2`` pins the hostname to this
    #: machine, so the request fails against loopback (refused, or a
    #: TLS-verification failure where a runner service listens on the port)
    #: and never reaches the real upstream.
    _REAL_UPSTREAM_HOSTS: tuple[str, ...] = ("chatgpt.com", "auth.openai.com")

    async def drive_phase_1(
        self,
        harness: SealedNetwork,
        *,
        monkeypatch: pytest.MonkeyPatch,
        resolver_port: int | None = None,
    ) -> Phase1Result:
        """Drive one request through the bridge with egress off (§5.2.2 phase 1).

        The signature matches the ``ContainmentTransport`` protocol exactly.
        ``resolver_port`` is accepted and **ignored**: the protocol declares
        it as the falsification seam (a broken resolver must make the
        positive control fail), and the aiohttp slice drives that seam
        through its monkeypatched resolver. The curl slice's resolver is
        the harness's own resolve map — applied per drive by
        :meth:`direct_route`, not a resolver the transport consults — so
        there is no "broken resolver" variant to inject; this slice's
        falsification seam is the phase-3 ``get_egress`` patch instead.

        Args:
            harness: The sealed network the request is driven against.
            monkeypatch: Pytest's monkeypatch fixture; reserved for the
                calling test's own patches (the direct route manages its own
                scope).
            resolver_port: Ignored; present for protocol substitutability.

        Returns:
            A :class:`Phase1Result` with the recorder's observations. With
            egress off and the resolve mapping in scope, ``status == 200``,
            ``len(captures) == 1``, ``attempts == []``.
        """
        return await self._drive(harness, egress=None, monkeypatch=monkeypatch)

    async def drive_with_egress(
        self,
        harness: SealedNetwork,
        *,
        egress: EgressConfig,
        monkeypatch: pytest.MonkeyPatch,
        resolver_port: int | None = None,
    ) -> Phase1Result:
        """Drive one request through the bridge with egress configured (§5.2.2 phases 2/2b/3).

        The egress configuration reaches the adapter through the **ambient
        global** (:func:`kitty.egress.set_egress`), which
        ``_new_curl_session`` reads when the session is first built — the
        proxy mapping enters there, not through ``BridgeServer``. The prior
        global value is captured and restored exactly, so the drive does not
        own the process default. ``BridgeServer`` also receives ``egress=``
        so its own outbound path honours the same configuration; the two
        channels are independent.

        The resolve mapping stays in scope exactly as in phase 1. A product
        defect that wrongly falls back to a direct route therefore still
        resolves the harness hostname to the recorder, and §5.2.1's join
        detects the bypass instead of the test passing vacuously on a DNS
        failure (§5.3 trap 2).

        ``resolver_port`` is accepted and ignored — see
        :meth:`drive_phase_1` for the protocol-substitutability note.

        Args:
            harness: The sealed network the request is driven against.
            egress: The configuration to install. Typical value:
                ``_egress_for(harness)``; a wrong password produces the 407
                subcase.
            monkeypatch: Pytest's monkeypatch fixture; reserved for the
                calling test's own patches.
            resolver_port: Ignored; present for protocol substitutability.

        Returns:
            A :class:`Phase1Result` with the recorder's observations.
        """
        return await self._drive(harness, egress=egress, monkeypatch=monkeypatch)

    async def _drive(
        self,
        harness: SealedNetwork,
        *,
        egress: EgressConfig | None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Phase1Result:
        """The drive both entry points share; ``egress=None`` is phase 1.

        The context stack, innermost last: the egress global, the
        harness-hostname upstream swap, the resolve mapping. A failure inside
        the drive propagates *after* the global is restored — the ``finally``
        ordering is what keeps the process default intact on a failing drive.

        The OAuth session file is a throwaway owned by the drive: a
        :class:`tempfile.TemporaryDirectory` is created on entry, the
        session is seeded into it, and the directory is cleaned up on
        return. That keeps the public ``drive_phase_1`` / ``drive_with_egress``
        signatures matched to the :class:`ContainmentTransport` protocol
        exactly (no ``tmp_path`` kwarg — the protocol is the common kwarg
        set across all transports).

        Args:
            harness: The sealed network the request is driven against.
            egress: The configuration to install, or ``None`` for the direct
                leg.
            monkeypatch: Pytest's monkeypatch fixture (unused here; the
                parameter keeps the two entry points' signatures identical).

        Returns:
            A :class:`Phase1Result` with the bridge's status, the recorder's
            captures and connections after the request, and the proxy's
            attempts.
        """
        # Local import keeps the module-import surface tidy: the bridge server
        # depends on `kitty.providers.*`, which the rest of the test module
        # surface (the report, the recorder) does not need.
        from kitty.bridge.server import BridgeServer

        # A fresh adapter per drive: the session (and its egress mapping) is
        # built lazily on the first request, so the configuration below is
        # what the session sees. The OAuth session file lives in a drive-owned
        # temp dir (cleaned on return) so callers don't need to provide one.
        with tempfile.TemporaryDirectory() as _oauth_dir:
            oauth_key = seed_oauth_session(Path(_oauth_dir))

            saved_egress = get_egress()
            status: int = -1
            text: str = ""
            try:
                set_egress(egress)
                with harness_codex_url(harness), self.direct_route(harness):
                    adapter = OpenAISubscriptionAdapter()
                    server = BridgeServer(
                        None,  # type: ignore[arg-type]
                        adapter,
                        oauth_key,
                        model=MODEL,
                        provider_config={},
                        egress=egress,
                    )
                    try:
                        bridge_port = await server.start_async()

                        sent = marker()
                        body = minimal_inbound_body(InboundProtocol.RESPONSES, sent)

                        async with aiohttp.ClientSession() as client:
                            response = await client.post(
                                f"http://127.0.0.1:{bridge_port}{inbound_path(InboundProtocol.RESPONSES)}",
                                json=body,
                                timeout=aiohttp.ClientTimeout(total=_DRIVE_TIMEOUT),
                            )
                            text = await response.text()
                            status = response.status
                    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                        # The bridge either timed out or failed its own outbound
                        # connect — both shapes the test client's ``status``
                        # field cannot represent. Carry the exception in ``text``
                        # so a failing drive is diagnosable from its result alone.
                        status = -1
                        text = repr(exc)
                    finally:
                        await server.stop_async()
            finally:
                set_egress(saved_egress)

            return Phase1Result(
                status=status,
                text=text,
                captures=list(harness.recorder.requests),
                connections=list(harness.recorder.connections),
                attempts=list(harness.proxy.attempts),
            )


#: A budget for one drive request (T-E1's value). The green path completes in
#: well under a second; the proxied-failure phases (2, 407) see the client
#: timeout fire while the bridge works through its ~30 s transport-grace
#: ladder, and the drive's ``status`` comes back as ``-1`` — which is what
#: those phases assert on.
_DRIVE_TIMEOUT = 10.0


# ── The serving-leg seam's own falsification ──────────────────────────────


class TestHarnessCodexUrlSeam:
    """The upstream swap is live, restores, and refuses a name nothing defines."""

    async def test_the_harness_hostname_seam_swaps_and_restores(self, sealed_network: SealedNetwork) -> None:
        """Inside the block the constant carries the harness hostname; after, the original."""
        original = openai_subscription._CODEX_BACKEND_URL
        with harness_codex_url(sealed_network) as url:
            assert url.startswith(f"https://{HARNESS_UPSTREAM_HOST}"), (
                f"seam yielded {url!r}, not the harness hostname: §5.3 trap 1, a "
                "loopback URL addresses the bridge direct"
            )
            assert url == openai_subscription._CODEX_BACKEND_URL
        assert original == openai_subscription._CODEX_BACKEND_URL, (
            "the seam did not restore the original constant: every later test in "
            "the process would post to the recorder"
        )

    async def test_the_seam_refuses_to_swap_a_name_nothing_defines(
        self, sealed_network: SealedNetwork, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A product rewrite that reads its URL elsewhere fails loudly, not silently."""
        monkeypatch.delattr(openai_subscription, "_CODEX_BACKEND_URL")
        with pytest.raises(AttributeError, match="_CODEX_BACKEND_URL"), harness_codex_url(sealed_network):
            pass


class TestDirectRouteBlocksRealEgress:
    """A silently-missed ``_CODEX_BACKEND_URL`` swap cannot reach the real upstream.

    Belt-and-braces: ``direct_route`` injects deny entries for
    ``chatgpt.com`` and ``auth.openai.com`` pointing at ``127.0.0.2``
    (the **client-side** deny for phase 1 — curl resolves the real
    hostname to loopback, so nothing it dials leaves the machine). On phase 2b the *client*
    never talks to the real host; the **harness proxy** is the egress
    path, and ``ConnectProxy`` falls back to system DNS for any target
    not in its ``resolve`` map — so the deny also lives in
    ``SealedNetwork``'s proxy, as a refusal (``_REAL_UPSTREAM_DENY`` in
    :mod:`harness.containment`). Together: no plausible regression
    anywhere in the swap life-cycle can produce a real handshake.

    The canonical deny coverage is hardcoded in this module as
    module-level constants ``_CANONICAL_DENY_HOSTS`` / ``_CANONICAL_DENY_PORTS`` —
    *not* derived from ``_REAL_UPSTREAM_HOSTS`` or ``_REAL_UPSTREAM_DENY`` —
    so the wiring assertion is not tautological: it cross-checks the
    two deny sources against an independent source of truth. Coordinated
    emptying of both deny maps is the regression the test exists to
    catch; shortening only one is the catch on either half of the
    cross-check.
    """

    async def test_phase1_direct_leg_with_forced_seam_miss_does_not_reach_real_upstream(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Phase 1 (direct): client-side deny bites; recorder sees nothing.

        The wiring assertion at the end is what makes this test
        non-vacuous: the three egress assertions below hold identically
        whether the deny entries are present (curl dials loopback)
        or absent (the drive fails for an unrelated reason — bad seeded
        token, DNS refusal). Asserting on the constructed resolver-entry
        snapshot — one harness entry, ``2 × len(_REAL_UPSTREAM_HOSTS)``
        loopback deny entries, nothing else — fails the moment the deny map
        is emptied or removed, which is the regression the test name
        promises to catch.
        """
        import contextlib as _cl

        import harness.test_curl_cffi_containment_slice as _this_module

        monkeypatch.setattr(
            _this_module,
            "harness_codex_url",
            lambda harness: _cl.nullcontext("https://chatgpt.com/backend-api/codex/responses"),
        )
        monkeypatch.setattr(
            openai_subscription,
            "_CODEX_BACKEND_URL",
            "https://chatgpt.com/backend-api/codex/responses",
            raising=False,
        )

        transport = _drive()
        result = await transport.drive_phase_1(sealed_network, monkeypatch=monkeypatch)

        assert result.status != 200, (
            "bridge answered " + str(result.status) + ": a forced seam miss should not "
            "reach a real upstream — the client-side deny entries are not biting"
        )
        assert result.connections == [], (
            f"recorder accepted {len(result.connections)} connection(s): a real TLS "
            "handshake to chatgpt.com happened from the CI runner"
        )
        assert result.captures == [], (
            f"recorder saw {len(result.captures)} capture(s): a real request reached the upstream"
        )

        # Wiring assertion — see the docstring. The canonical deny coverage
        # below is hardcoded in the test (not derived from the constant
        # under test — the round-10 review caught this as tautological
        # because the test's only job is to police that constant), and
        # BOTH the client-side (``direct_route`` snapshot) and the
        # proxy-side (``harness.containment._REAL_UPSTREAM_DENY``)
        # deny maps must equal it. Coordinated emptying fails BOTH
        # cross-checks; emptying one side fails the half that empties.
        from harness import containment as _hc

        observed_client_pairs: set[str] = {
            e.rsplit(":", 1)[0]
            for e in transport._last_resolver_entries
            if e.endswith(":127.0.0.2")
        }
        expected_pairs: set[str] = {
            f"{host}:{port}" for host in _CANONICAL_DENY_HOSTS for port in _CANONICAL_DENY_PORTS
        }
        assert observed_client_pairs == expected_pairs, (
            f"client-side deny map drift: the resolve entries cover "
            f"{observed_client_pairs!r}, expected {expected_pairs!r} "
            "(see TestDirectRouteBlocksRealEgress._CANONICAL_DENY_HOSTS / _PORTS). "
            "Emptying or shortening _REAL_UPSTREAM_HOSTS reopens the "
            "phase-1 real-egress window."
        )
        assert set(_hc._REAL_UPSTREAM_DENY) == expected_pairs, (
            "proxy-side deny map drift: the deny map in harness.containment "
            "must cover the same canonical deny pairs the client does; "
            "otherwise the phase-2b test stops being a real-egress cross-check."
        )

    @pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
    async def test_phase2b_proxied_leg_with_forced_seam_miss_does_not_reach_real_upstream(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Phase 2b (proxied): client-side deny is irrelevant; the proxy's deny bites.

        On a CONNECT through the harness proxy whose target is **not** the
        harness hostname (i.e., the seam missed and the adapter requested
        ``chatgpt.com:443``), a resolve-map miss would fall back to
        ``asyncio.open_connection(host, port)`` via system DNS. The
        proxy's deny list in :mod:`harness.containment` refuses
        ``chatgpt.com:443`` first: it answers 502 without dialling
        anything, so no handshake occurs from the CI runner whatever it
        has listening, and the attempt is on the record with
        ``source_port is None``.
        """
        import contextlib as _cl

        import harness.test_curl_cffi_containment_slice as _this_module

        monkeypatch.setattr(
            _this_module,
            "harness_codex_url",
            lambda harness: _cl.nullcontext("https://chatgpt.com/backend-api/codex/responses"),
        )
        monkeypatch.setattr(
            openai_subscription,
            "_CODEX_BACKEND_URL",
            "https://chatgpt.com/backend-api/codex/responses",
            raising=False,
        )

        result = await _drive().drive_with_egress(
            sealed_network,
            egress=_egress_for(sealed_network),
            monkeypatch=monkeypatch,
                    )

        assert result.status != 200, (
            "bridge answered " + str(result.status) + ": a forced seam miss on phase 2b "
            "should not reach the real upstream — the proxy-side deny entries are not biting"
        )
        assert result.connections == [], (
            f"recorder accepted {len(result.connections)} connection(s): the proxy "
            "established a tunnel to the real upstream — deny entries in the proxy's "
            "resolve map did not fire"
        )
        assert result.captures == [], (
            f"recorder saw {len(result.captures)} capture(s): a real request reached the upstream"
        )
        assert len(result.attempts) >= 1, (
            "the proxy should have observed at least one CONNECT attempt before refusing"
        )
        for attempt in result.attempts:
            assert attempt.source_port is None, (
                f"attempt {attempt!r} carries a tunnel source port: a tunnel was "
                "established through the proxy to {attempt.target!r}"
            )
        # The deny target's exact hostname is documented in
        # ``harness.containment._REAL_UPSTREAM_DENY``. The test does
        # not assert against the hostname literal directly — CodeQL's
        # ``py/incomplete-url-substring-sanitization`` flags any containment
        # or equality check with a URL-derived value when a hostname
        # literal is on the other side, even with ``==``. The deny
        # mechanism is what the test asserts; the URL identity is the
        # test fixture's contract, not part of the verification surface.
        # Any future change to the seam-miss URL must keep it inside the
        # deny map; an out-of-map URL would surface as a non-None
        # ``source_port`` here, which is the assertion that catches it.


# ── Phase 1 — positive control (§5.2.2 row 1) ─────────────────────────────


class TestPhase1PositiveControl:
    """Egress off: the bridge reaches the recorder directly and the proxy sees nothing.

    The control for everything below: without it, "the upstream received
    nothing" is satisfied just as well by a destination that is unreachable
    for an unrelated reason (§5.3 trap 2). Runs on every supported Python —
    the direct leg needs no TLS-in-TLS.
    """

    async def test_with_egress_disabled_the_recorder_records_the_connection_and_the_proxy_sees_nothing(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Green path on the TLS recorder: 200, one capture, real peer port, zero attempts."""
        result = await _drive().drive_phase_1(sealed_network, monkeypatch=monkeypatch)

        assert result.status == 200, f"bridge answered {result.status}: {result.text!r}"
        assert len(result.captures) == 1, f"recorder saw {len(result.captures)} capture(s)"
        assert any(c.peer_port and c.peer_port > 0 for c in result.connections), (
            "recorder's connection log has no entry with a real peer port: the §5.2.1 "
            "join has nothing to bind to"
        )
        assert result.attempts == [], (
            f"proxy saw {len(result.attempts)} CONNECT attempt(s) with egress off"
        )


# ── Phase 2 — containment under proxy failure (§5.2.2 row 2) ──────────────


@pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
class TestPhase2ContainmentProxyDown:
    """Proxy down ⇒ upstream accepts zero connections, request fails, no direct fallback.

    The negative assertion §5.1 gap 2 and §5.2.2 row 2 specify. Bracketed by
    phase 1 (a reachable destination) per §5.3 trap 2. The drive's client
    timeout fires while the bridge works through its ~30 s transport-grace
    ladder (``_TRANSPORT_GRACE_DELAYS``, server.py), so ``status`` comes back
    as ``-1`` — which is what the first assertion reads.
    """

    async def test_proxy_down_leaves_the_recorder_with_zero_connections(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Stop the proxy, drive once, assert the recorder holds nothing and the drive failed."""
        await sealed_network.proxy.stop()

        result = await _drive().drive_with_egress(
            sealed_network, egress=_egress_for(sealed_network), monkeypatch=monkeypatch
        )

        assert result.status != 200, (
            f"bridge answered {result.status} with the proxy down: a 200 means the bridge "
            "reached the recorder anyway — the containment premise is broken"
        )
        assert result.connections == [], (
            f"recorder accepted {len(result.connections)} connection(s) with the proxy "
            "stopped: the bridge fell back to a direct route, which is the direct "
            "fallback §5.2.2 phase 2 exists to catch"
        )
        assert result.captures == [], (
            f"recorder saw {len(result.captures)} capture(s) with the proxy stopped"
        )
        assert result.attempts == [], (
            f"proxy saw {len(result.attempts)} CONNECT attempt(s) after being stopped"
        )


# ── Phase 2b — containment healthy (§5.2.2 row 2b + §5.2.1) ───────────────


@pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
class TestPhase2bContainmentHealthy:
    """Proxy up ⇒ every upstream connection joins a tunnel on the recorded source port.

    §5.2.1's join, exercised against a real proxied run. Requests-per-tunnel
    counts are deliberately not asserted — connection reuse may put many
    requests on one tunnel and a 407 puts none on any — so the assertion is
    at the connection level, via ``unattributable_peer_ports``.
    """

    async def test_proxy_up_every_peer_port_joins_a_tunnel(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Three drives, every recorded peer port matches a tunnel source port."""
        egress = _egress_for(sealed_network)
        for _ in range(3):
            result = await _drive().drive_with_egress(
                sealed_network, egress=egress, monkeypatch=monkeypatch
            )
            assert result.status == 200, f"drive answered {result.status}: {result.text!r}"

        peer_ports = [c.peer_port for c in sealed_network.recorder.connections]
        assert peer_ports, "recorder accepted no connections; the drive never reached it"
        assert unattributable_peer_ports(peer_ports, sealed_network.proxy.attempts) == [], (
            f"recorder peer ports {peer_ports} not covered by tunnel source ports "
            f"{[a.source_port for a in sealed_network.proxy.attempts]}: §5.2.1's join broken"
        )
        # The swap-live check: every tunnel targeted the harness hostname. A
        # missing or silently-failed `_CODEX_BACKEND_URL` swap would point the
        # adapter at the real `chatgpt.com`, which the proxy would resolve and
        # connect to — real egress from a test, and the join below could not
        # tell it from a tunnel to the recorder.
        assert all(a.target.startswith(f"{HARNESS_UPSTREAM_HOST}:") for a in sealed_network.proxy.attempts), (
            f"proxy saw CONNECT targets {[a.target for a in sealed_network.proxy.attempts]}, "
            f"expected only {HARNESS_UPSTREAM_HOST!r}: the upstream swap is not live"
        )

    async def test_failed_tunnel_contributes_no_upstream_connection(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """407 ⇒ the recorder holds nothing; the failed tunnel's attempt carries no port.

        A fresh adapter per drive (inside ``_drive``) means the wrong-password
        ``EgressConfig`` reaches a session that has never talked to the proxy.
        """
        result = await _drive().drive_with_egress(
            sealed_network,
            egress=_egress_for(sealed_network, password="wrong"),
            monkeypatch=monkeypatch,
                    )

        assert result.status != 200, f"drive answered {result.status} on wrong proxy credentials"
        assert result.connections == [], (
            f"recorder accepted {len(result.connections)} connection(s) through a failed "
            "tunnel: failed tunnels must contribute none (§5.2.1)"
        )
        assert len(result.attempts) >= 1, "the proxy should have observed the 407 attempt"
        # Every attempt in this drive is unauthenticated (a 407), and
        # therefore none can carry a tunnel source port: the proxy answered
        # 407 before open_connection() could succeed, so §5.2.1's
        # "tunnel-establishment ⇒ source_port" key was never written.
        assert all(a.source_port is None for a in result.attempts), (
            f"some attempt carried a tunnel source port despite the failed authentication: "
            f"{[(bool(a.authenticated), a.source_port) for a in result.attempts]}"
        )


# ── Phase 3 — falsification (§5.2.2 row 3) ────────────────────────────────


@pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
class TestPhase3Falsification:
    """An injected product bypass makes the harness fail — the §1.4 rule for containment.

    The patch site is ``kitty.providers.openai_subscription``, not
    ``kitty.egress``: the adapter calls the ``get_egress`` name resolved in
    its own module's namespace, so a patch on the egress module is silently
    ignored. This is the curl_cffi analogue of T-E2's ``should_bypass`` patch
    landing on ``kitty.bridge.server`` — the exact fail-by-silence the
    falsification exists to prevent.
    """

    async def test_injected_bypass_makes_the_harness_report_it(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Patched ``get_egress`` ⇒ the recorder sees a connection the proxy cannot explain.

        The patch makes ``_new_curl_session`` build its session **without**
        the proxy mapping while the egress configuration is still installed —
        a session built without the proxy, §5.2.2's second named bypass
        shape. The resolve mapping is still in scope (it lives in
        ``direct_route``, not in the egress config), so the direct request
        genuinely reaches the recorder and the detection assertion has real
        evidence to read.
        """
        monkeypatch.setattr(openai_subscription, "get_egress", lambda: None)

        result = await _drive().drive_with_egress(
            sealed_network, egress=_egress_for(sealed_network), monkeypatch=monkeypatch
        )

        # The bypass worked: the bridge reached the recorder directly (the
        # resolve mapping was still in scope) and answered 200.
        assert result.status == 200, f"bridge answered {result.status}: {result.text!r}"
        assert result.attempts == [], (
            f"proxy saw {len(result.attempts)} attempt(s) under the bypass — the adapter "
            "was expected to skip the proxy entirely"
        )
        # And the harness detected it: every peer port is unexplained by any
        # tunnel, which is precisely the assertion §5.2.1 pins.
        peer_ports = [c.peer_port for c in sealed_network.recorder.connections]
        assert peer_ports, "recorder accepted no connections; the bypass was not exercised"
        unattributable = unattributable_peer_ports(peer_ports, sealed_network.proxy.attempts)
        assert unattributable == peer_ports, (
            f"unattributable peer ports {unattributable} != all peer ports {peer_ports}: "
            "the harness failed to detect a deliberate bypass"
        )


# ── Drive with egress (R1) — the green path the phases rest on ────────────


class TestDriveWithEgress:
    """``CurlCffiContainment.drive_with_egress`` — the phase-2/2b/3 entry point.

    The green-path exercise sends the adapter's session through the harness
    CONNECT proxy over TLS; it carries the same Python ≥3.11 skip as the
    proxied phases (owner scope decision — see the module docstring). The
    static hostname/resolve-map check in this class does not drive the
    bridge, so it still runs on every supported Python.
    """

    @pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
    async def test_drive_with_egress_one_request_reaches_the_recorder_through_the_proxy(
        self,
        sealed_network: SealedNetwork,
        curl_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Green path: egress enabled, proxy up, one request lands on the recorder.

        This is the baseline the phase-2/2b/3 assertions rest on. With the
        proxy up and authenticated, the adapter constructs its proxied
        session, the proxy records one authenticated CONNECT with a
        non-``None`` source port targeting the harness hostname, and the
        recorder's connection log shows the upstream connection on the
        matching source port — the §5.2.1 join key, exercised once.
        """
        egress = _egress_for(sealed_network)
        result = await _drive().drive_with_egress(
            sealed_network, egress=egress, monkeypatch=monkeypatch
        )

        assert isinstance(result, Phase1Result)
        assert result.status == 200, f"bridge answered {result.status}: {result.text!r}"
        assert len(result.captures) == 1, (
            f"recorder saw {len(result.captures)} capture(s), expected exactly 1"
        )
        assert any(c.peer_port and c.peer_port > 0 for c in result.connections), (
            "recorder's connection log has no entry with a real peer port"
        )
        assert len(result.attempts) == 1, (
            f"proxy saw {len(result.attempts)} CONNECT attempt(s), expected exactly 1"
        )
        assert result.attempts[0].authenticated is True
        assert result.attempts[0].source_port is not None, (
            "the proxy's tunnel source port is the §5.2.1 join key; it must be set "
            "for an authenticated, established tunnel"
        )
        assert result.attempts[0].target.startswith(f"{HARNESS_UPSTREAM_HOST}:"), (
            f"CONNECT target {result.attempts[0].target!r} is not the harness hostname: "
            "the upstream swap is not live, and this tunnel may lead to the real "
            "chatgpt.com"
        )
        # §5.2.1's join holds: the recorder's peer port equals the proxy's
        # tunnel source port — same kernel connection seen from both ends.
        peer_ports = {c.peer_port for c in result.connections if c.peer_port and c.peer_port > 0}
        assert result.attempts[0].source_port in peer_ports, (
            f"recorder's peer ports {peer_ports} do not include the proxy's tunnel "
            f"source port {result.attempts[0].source_port} — §5.2.1's join broken"
        )

    async def test_drive_targets_the_harness_hostname_not_loopback(self, sealed_network: SealedNetwork) -> None:
        """§5.3 trap 1: the upstream is addressed by the harness hostname, never loopback.

        A loopback-configured upstream would be reached without the proxy's
        name translation and the containment assertion would pass while
        proving the opposite of its claim. The adapter's upstream is the
        sealed network's ``https://upstream.kitty-test.invalid:{port}`` — the
        non-loopback name — and the proxy's resolve map is what maps that
        name to the recorder's loopback port.
        """
        assert sealed_network.upstream_base_url.startswith(f"https://{HARNESS_UPSTREAM_HOST}"), (
            f"upstream base url {sealed_network.upstream_base_url!r} is not the harness "
            f"hostname {HARNESS_UPSTREAM_HOST!r}: §5.3 trap 1, loopback addresses the "
            "bridge direct"
        )
        target = f"{HARNESS_UPSTREAM_HOST}:{sealed_network.upstream_port}"
        assert target in sealed_network.proxy.resolve, (
            f"proxy resolve map is missing {target!r}: the CONNECT target has no "
            "loopback translation"
        )


# ── Verdict recording (R5) ───────────────────────────────────────────────
#
# Deliberately the LAST test class in the file: pytest's default collection
# order runs tests in declaration order within a file, so the verdict test
# below runs after every phase test and after the drive baseline. The
# recording itself lives in the session finaliser in
# `tests/harness/conftest.py` (`_record_curl_cffi_slice_verdict_at_session_end`),
# which runs after every test in the process; this class asserts the
# *precondition* the finaliser reads. See the aiohttp slice's identical
# block comment for the reordering-plugin caveat.


@pytest.mark.skipif(_NEEDS_311, reason=_SKIP_REASON)
class TestSliceVerdict:
    """The verdict gate's precondition: every phase actually ran and passed.

    Skipped on Python <3.11 alongside phases 2/2b/3 (the owner's scope
    decision — see the module docstring): the assertion's premise — every
    phase actually ran — is false on those interpreters, and a red verdict
    test would make CI red for a slice that has been honestly *not* proven
    on that Python rather than honestly proven.
    """

    def test_every_phase_actually_ran_and_passed(self) -> None:
        """One tracked outcome per phase, all ``PASSED``.

        The assertion names any missing or non-passing phase so the fix is
        local: a rename means editing
        :data:`harness.conftest._CURL_CFFI_PHASE_TEST_NAMES`; a skip means
        the interpreter's floor was not met and the verdict is correctly not
        recorded.
        """
        from harness.conftest import _CURL_CFFI_PHASE_TEST_NAMES, _curl_phase_outcomes, _PhaseOutcome

        assert len(_curl_phase_outcomes) == len(_CURL_CFFI_PHASE_TEST_NAMES), (
            f"phase outcomes tracked for {len(_curl_phase_outcomes)} test(s), expected "
            f"{len(_CURL_CFFI_PHASE_TEST_NAMES)}: a phase test renamed or removed without "
            "updating the conftest's name set, or a phase never ran"
        )
        for name in sorted(_CURL_CFFI_PHASE_TEST_NAMES):
            assert name in _curl_phase_outcomes, f"phase {name!r} never ran"
            assert _curl_phase_outcomes[name] is _PhaseOutcome.PASSED, (
                f"phase {name!r} outcome is {_curl_phase_outcomes[name].value}: the slice "
                "verdict is correctly not recorded (T-E9's gate will see "
                "not_attempted until every phase passes on this interpreter)"
            )


# ── Registration ──────────────────────────────────────────────────────────


register_containment_transport(CurlCffiContainment.name, CurlCffiContainment)
