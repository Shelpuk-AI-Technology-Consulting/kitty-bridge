"""The sealed-network containment harness and its capability report.

`.system_design/TEST_SUITE.md` §5.2, §5.3, §5.4, §7.3 · plan task **T-E1**
([KBR-61](https://shelpuk.atlassian.net/browse/KBR-61)) ·
`.requirements/20260914T201610Z_kbr61_t_e1_containment_harness_core/REQUIREMENTS.md`.

This module tests the **harness core** T-E1 ships: the sealed network (proxy +
recording upstream addressed by ``HARNESS_UPSTREAM_HOST``), the monkeypatched
aiohttp resolver that gives the bridge's direct leg a name the public DNS
cannot resolve, the per-transport capability report initialised with every
transport ``not_attempted``, and the containment transport extension interface
with the bridge-aiohttp route registered as the default.

Phases 2 / 2b / 3 (proxy-down ⇒ zero connections, proxy-up ⇒ every connection
joins a tunnel, injected bypass into the product makes the harness fail) are
T-E2 ([KBR-62](https://shelpuk.atlassian.net/browse/KBR-62)). T-E1 ships the
machinery and demonstrates the **direct leg**, per §5.2.2 phase 1.

**Falsification (plan §1.4).** ``TestBridgeAiohttpContainment`` ships a
deliberately broken direct route: a resolver mapped to a port with no
listener. The harness's positive control fails — recorder receives zero
connections and the bridge answers an error — and the green assertion
"exactly one capture" is what catches it. Shipping the falsification here
fulfils §1.4 and is *not* T-E2's own phase-3 obligation, which injects a
bypass into the product.

**Layer.** The only ``pytestmark`` is the KBR-272 timeout bound (below); no
layer marker, so these take the ``l1`` path default, following
``test_bridge.py`` and ``test_vertical_slice.py``. The reason is §8.2's and
only §8.2's: ``l3`` is in ``PENDING_ACTIVATION_LAYERS``, so an ``l3`` marker
today would leave the containment harness's correctness checked by no job at
all. §8.2 names this module as the T-E1 bullet, so T-K6 inherits the
relocation. ``test_default_resolver_is_threaded``
([KBR-259](https://shelpuk.atlassian.net/browse/KBR-259)) pins the aiohttp
``DefaultResolver`` premise of ``monkeypatched_aiohttp_resolver``; it belongs
to the same l1 cohort, so the pin and the seam move together when T-K6
activates the Subsystem job.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import socket
import ssl
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from harness import containment
from harness.conftest import _PHASE_1_NAME, _PhaseOutcome
from harness.connect_proxy import HARNESS_UPSTREAM_HOST, CertFiles, ConnectProxy
from harness.containment import (
    BridgeAiohttpContainment,
    CapabilityReport,
    Outcome,
    Phase1Result,
    SealedNetwork,
    get_containment_transport,
    monkeypatched_aiohttp_resolver,
    register_containment_transport,
    registered_containment_transports,
    reset_for_test,
)
from harness.containment import (
    instance as report_instance,
)
from harness.contract import WireFormat
from harness.recorder import RecordingUpstream

# ── Fixtures ───────────────────────────────────────────────────────────────


# KBR-272: bounded by the §8.2 registry (tests/test_socket_binding_l1_timeout_marks.py).
pytestmark = pytest.mark.timeout(120)

@pytest.fixture
def capability_report() -> CapabilityReport:
    """A fresh capability report per test, so unit assertions are independent.

    The subsystem-wide singleton (:func:`harness.containment.instance`)
    is the wire T-E2..T-E5 record into and T-E9's completeness gate reads.
    T-E1's own unit tests use a fresh report so a ``record()`` in one test
    cannot leak into another's assertion.
    """
    return CapabilityReport()


@pytest.fixture
async def sealed_network(certs: CertFiles) -> AsyncGenerator[SealedNetwork, None]:
    """One started ``SealedNetwork`` for the test, torn down on exit.

    Yields:
        The running harness.
    """
    net = SealedNetwork(WireFormat.ANTHROPIC_MESSAGES, certs=certs)
    await net.start()
    try:
        yield net
    finally:
        await net.stop()


# ── R2: the monkeypatched resolver ─────────────────────────────────────────


class TestMonkeypatchedResolver:
    """``socket.getaddrinfo`` maps the harness hostname and defers the rest (§5.3)."""

    def test_mapping_returns_the_target_sockaddr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The patched call for the harness hostname returns the mapped address."""
        with monkeypatched_aiohttp_resolver(monkeypatch, "upstream.kitty-test.invalid", 9001):
            entries = socket.getaddrinfo("upstream.kitty-test.invalid", 9001, type=socket.SOCK_STREAM)
            assert entries == [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 9001))]

    def test_deferral_keeps_other_names_unmapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Names outside the mapping fall through to the real resolver.

        ``127.0.0.1`` is an IP literal; the kernel resolves it without a DNS
        round trip, so this is a pure deferral check with no network.
        """
        with monkeypatched_aiohttp_resolver(monkeypatch, "upstream.kitty-test.invalid", 9001):
            entries = socket.getaddrinfo("127.0.0.1", 80, type=socket.SOCK_STREAM)
            assert any(entry[4] == ("127.0.0.1", 80) for entry in entries)

    def test_monkeypatch_teardown_restores_the_real_resolver(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After ``monkeypatch.undo()``, ``getaddrinfo`` behaves as before.

        ``monkeypatch`` is function-scoped: its reverts run at test teardown,
        not at context-manager exit. ``undo()`` is the seam to observe the
        revert synchronously; the assertion is what "restored" means in
        observable terms — the mapped name is no longer mapped, so the
        system call cannot return an address.
        """
        with monkeypatched_aiohttp_resolver(monkeypatch, "upstream.kitty-test.invalid", 9001):
            inside = socket.getaddrinfo("upstream.kitty-test.invalid", 9001, type=socket.SOCK_STREAM)
            assert inside[0][4] == ("127.0.0.1", 9001)
        monkeypatch.undo()

        # The real resolver, against an RFC-2606 .invalid name, raises. The
        # negative form is intentional: ``gaierror`` is what an un-mapped
        # .invalid lookup produces on Linux and macOS alike.
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("upstream.kitty-test.invalid", 9001, type=socket.SOCK_STREAM)

    def test_deferral_passes_a_hostname_through_to_the_real_resolver(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A hostname-shaped deferral under the patch lands on the real resolver.

        AC-R2's "example.com returns the real result" maps cleanly to this:
        any name other than ``host`` is dispatched to the un-patched resolver.
        An RFC-2606 ``.invalid`` name raises ``gaierror`` from the real
        resolver — the same shape the negative test above asserts, here
        observed *under* the patch.
        """
        with (
            monkeypatched_aiohttp_resolver(monkeypatch, "upstream.kitty-test.invalid", 9001),
            pytest.raises(socket.gaierror),
        ):
            socket.getaddrinfo("other.invalid", 80, type=socket.SOCK_STREAM)

    def test_default_resolver_is_threaded(self) -> None:
        """Pin aiohttp's ``DefaultResolver`` to ``ThreadedResolver`` (TEST_SUITE.md §5.3).

        The direct-leg seam this class tests — ``monkeypatched_aiohttp_resolver``
        — works only because the connector the bridge builds resolves through
        ``socket.getaddrinfo``. With no resolver injected, ``TCPConnector``
        picks ``aiohttp.resolver.DefaultResolver``; in the no-``aiodns`` build
        that is ``ThreadedResolver``, whose ``resolve`` calls ``loop.getaddrinfo``.
        Adding ``aiodns`` ≥ 3.2 (the version whose ``DNSResolver`` exposes
        ``getaddrinfo``) flips the selection at aiohttp import time to
        ``AsyncResolver``, which resolves via c-ares and never calls
        ``socket.getaddrinfo``: the patch silently stops working and every
        §5.2.2 phase-1 positive control fails for the wrong reason.

        The message names both ``AsyncResolver`` and ``aiodns`` so a future
        failure points at the cause, and preempts the false-alarm path (a
        future aiohttp default that still routes through ``socket.getaddrinfo``):
        update this pin deliberately rather than delete it.
        """
        assert aiohttp.resolver.DefaultResolver is aiohttp.resolver.ThreadedResolver, (
            "aiohttp's DefaultResolver is "
            f"{aiohttp.resolver.DefaultResolver.__name__}, not ThreadedResolver: "
            "an aiodns install flips aiohttp.resolver.DefaultResolver to "
            "AsyncResolver, which resolves via c-ares and never calls "
            "socket.getaddrinfo, so monkeypatched_aiohttp_resolver "
            "(tests/harness/containment.py) silently stops working and every "
            "§5.2.2 phase-1 positive control fails for the wrong reason "
            "(TEST_SUITE.md §5.3). If a future aiohttp default still routes "
            "through socket.getaddrinfo, update this pin deliberately rather "
            "than delete it."
        )


# ── R3: the capability report ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolate_singleton() -> None:
    """Reset the capability-report singleton before every test in this module.

    The autouse fixture is declared at module scope (unindented between
    :class:`TestMonkeypatchedResolver` and :class:`TestCapabilityReport`),
    so its ``autouse=True`` applies to **every** test in the file, not just
    the class below it; a class-scoped autouse would be impossible to write
    in pytest, and the wording here is what the reader needs to know when
    they look for the seam.

    The singleton is the wire T-E2..T-E5 record into and T-E9's completeness
    gate reads; a sibling slice's verdict written earlier in the process would
    leave the per-test "initial state" assertion false. ``reset_for_test``
    replaces it with a fresh every-``not_attempted`` report before each test;
    the per-test :func:`capability_report` fixture is unchanged, so unit tests
    constructing a fresh :class:`CapabilityReport` directly are unaffected.
    """
    reset_for_test()


class TestCapabilityReport:
    """The in-process report the completeness gate reads (§5.3, §5.4)."""

    def test_initial_state_has_every_transport_not_attempted(self, capability_report: CapabilityReport) -> None:
        """Every §5.5 transport starts ``not_attempted``, so T-E9's gate is meaningful."""
        outcomes = {entry.outcome for entry in capability_report.entries().values()}
        assert outcomes == {Outcome.NOT_ATTEMPTED}

    def test_record_marks_an_entry_as_proven(self, capability_report: CapabilityReport) -> None:
        """A successful slice writes ``proven``; the verdict is one record call."""
        capability_report.record("bridge_aiohttp", Outcome.PROVEN)
        assert capability_report.outcome("bridge_aiohttp") is Outcome.PROVEN

    def test_record_unsupported_carries_a_reason(self, capability_report: CapabilityReport) -> None:
        """``unsupported`` is permitted for partial delivery and carries its reason."""
        capability_report.record("curl_cffi", Outcome.UNSUPPORTED, reason="curl resolve unsupported")
        entry = capability_report.entry("curl_cffi")
        assert entry.outcome is Outcome.UNSUPPORTED
        assert entry.reason == "curl resolve unsupported"

    def test_record_failed_carries_no_reason(self, capability_report: CapabilityReport) -> None:
        """``failed`` is a product defect; the verdict is the outcome itself."""
        capability_report.record("botocore", Outcome.FAILED)
        assert capability_report.outcome("botocore") is Outcome.FAILED

    def test_not_attempted_names_returns_remaining_pending(self, capability_report: CapabilityReport) -> None:
        """Names whose outcome is still ``not_attempted`` are the gate's input."""
        capability_report.record("bridge_aiohttp", Outcome.PROVEN)
        capability_report.record("curl_cffi", Outcome.UNSUPPORTED, reason="x")
        assert set(capability_report.not_attempted_names()) == {"provider_aiohttp", "botocore"}

    def test_record_an_unknown_transport_raises(self, capability_report: CapabilityReport) -> None:
        """Adding a new transport is a deliberate decision, not a silent default."""
        with pytest.raises(KeyError, match="not_a_real_transport"):
            capability_report.record("not_a_real_transport", Outcome.PROVEN)  # type: ignore[arg-type]

    def test_record_rejects_an_unregistered_outcome(self, capability_report: CapabilityReport) -> None:
        """An outcome outside the closed enum is a caller bug, not a verdict."""
        with pytest.raises(ValueError, match="outcome"):
            capability_report.record("bridge_aiohttp", "passed")  # type: ignore[arg-type]

    def test_singleton_exposes_every_transport_not_attempted(self) -> None:
        """``instance()`` hands back the same four rows on call.

        The all-``not_attempted`` assertion is scoped to **T-E1's** run: it
        states the report's *initial* state, which is what this ticket ships
        and what the future T-E9 gate reads. T-E2's own obligation is to
        record the first verdict into this singleton — from that commit
        onward, the assertion below is T-E2's to narrow, not T-E1's to
        defend.
        """
        report = report_instance()
        names = sorted(report.entries())
        assert names == ["botocore", "bridge_aiohttp", "curl_cffi", "provider_aiohttp"]
        outcomes = {entry.outcome for entry in report.entries().values()}
        assert outcomes == {Outcome.NOT_ATTEMPTED}
        # Same instance every call (in this process): the singleton is the
        # wire T-E2..T-E5 record into and T-E9's gate reads.
        assert report_instance() is report

    def test_require_completeness_raises_when_any_transport_unrecorded(
        self, capability_report: CapabilityReport
    ) -> None:
        """``require_completeness`` is what the T-E9 completeness gate calls.

        The strict interpretation (no ``landed_rows`` argument) checks every
        registered transport and rejects both ``not_attempted`` and ``failed``
        rows. The KBR-69 session-end gate passes a narrower ``landed_rows``
        set; this test pins the broader, unfiltered contract that backs it.
        """
        capability_report.record("bridge_aiohttp", Outcome.PROVEN)
        capability_report.record("curl_cffi", Outcome.PROVEN)
        capability_report.record("provider_aiohttp", Outcome.PROVEN)
        capability_report.record("botocore", Outcome.PROVEN)
        # No `pending` rows; the gate stays quiet.
        capability_report.require_completeness()

        fresh = CapabilityReport()
        fresh.record("bridge_aiohttp", Outcome.PROVEN)
        with pytest.raises(AssertionError) as excinfo:
            fresh.require_completeness()
        # The message names every pending transport so a CI failure is
        # diagnosable without a re-run.
        message = str(excinfo.value)
        for name in ("curl_cffi", "provider_aiohttp", "botocore"):
            assert name in message, f"missing unrecorded transport {name!r} in gate message"

    def test_require_completeness_accepts_unsupported(self, capability_report: CapabilityReport) -> None:
        """``unsupported`` is a permitted partial-delivery verdict (KBR-69 done-when)."""
        capability_report.record("bridge_aiohttp", Outcome.UNSUPPORTED, reason="no direct route")
        capability_report.record("curl_cffi", Outcome.PROVEN)
        capability_report.record("provider_aiohttp", Outcome.PROVEN)
        capability_report.record("botocore", Outcome.PROVEN)
        # No raise: the one permitted verdict short of `proven`.
        capability_report.require_completeness()

    def test_require_completeness_rejects_failed_outcome(self, capability_report: CapabilityReport) -> None:
        """``failed`` is a product defect the gate must surface, never a pass.

        Falsification case (plan §1.4) for the gate's second half: KBR-69's
        done-when is "``unsupported`` is permitted … ``failed`` is not" — a
        gate that has never been shown to reject a ``failed`` row is
        indistinguishable from one that cannot.
        """
        capability_report.record("bridge_aiohttp", Outcome.PROVEN)
        capability_report.record("curl_cffi", Outcome.PROVEN)
        capability_report.record("provider_aiohttp", Outcome.PROVEN)
        capability_report.record("botocore", Outcome.FAILED)
        with pytest.raises(AssertionError, match="botocore") as excinfo:
            capability_report.require_completeness()
        assert "failed" in str(excinfo.value)

    def test_require_completeness_message_lists_every_offending_row(self, capability_report: CapabilityReport) -> None:
        """One run, every defect named — a CI failure is diagnosable without a re-run."""
        capability_report.record("curl_cffi", Outcome.FAILED)
        with pytest.raises(AssertionError) as excinfo:
            capability_report.require_completeness()
        message = str(excinfo.value)
        # Every row that is neither PROVEN nor UNSUPPORTED is named: the
        # FAILED row, and the three rows still not_attempted.
        for name in ("bridge_aiohttp", "curl_cffi", "provider_aiohttp", "botocore"):
            assert name in message, f"missing offending transport {name!r} in gate message"
        assert "not_attempted" in message
        assert "failed" in message

    def test_require_completeness_exempts_unlanded_rows(self, capability_report: CapabilityReport) -> None:
        """``landed_rows`` is the registry of slices the gate checks (KBR-69 done-when).

        A row that is still ``not_attempted`` because its slice has not
        landed yet (no finaliser registered, no descriptor in the
        ``_SLICES`` table) is *not* the gate's failure — the gate's job is
        to surface incomplete containment for slices that have shipped, not
        to demand slices that have not. The T-E9 session-end fixture passes
        exactly this set; the unit test pins the property at the seam.
        """
        # `provider_aiohttp` and `botocore` are still not_attempted — KBR-64
        # and KBR-65 are in flight. Without `landed_rows`, the gate raises.
        with pytest.raises(AssertionError):
            capability_report.require_completeness()

        # The two landed slices (T-E2 bridge_aiohttp, T-E3 curl_cffi) record
        # their verdicts. The gate passes when only those rows are checked:
        # the unlanded rows remain `not_attempted`, but they are exempt.
        capability_report.record("bridge_aiohttp", Outcome.PROVEN)
        capability_report.record("curl_cffi", Outcome.PROVEN)
        capability_report.require_completeness(
            landed_rows=frozenset({"bridge_aiohttp", "curl_cffi"})
        )

    def test_require_completeness_with_landed_rows_omits_exempt_rows_from_message(
        self, capability_report: CapabilityReport
    ) -> None:
        """The message names only the offending rows inside ``landed_rows``."""
        capability_report.record("bridge_aiohttp", Outcome.FAILED)
        with pytest.raises(AssertionError) as excinfo:
            capability_report.require_completeness(
                landed_rows=frozenset({"bridge_aiohttp", "curl_cffi"})
            )
        message = str(excinfo.value)
        assert "bridge_aiohttp" in message
        # curl_cffi is in `landed_rows` and is `not_attempted` → named.
        assert "curl_cffi" in message
        # provider_aiohttp and botocore are NOT in `landed_rows` → absent
        # from the message by construction, so the diagnostic is scoped to
        # what the caller asked for.
        assert "provider_aiohttp" not in message
        assert "botocore" not in message

    def test_reset_for_test_replaces_the_singleton_with_every_not_attempted(self) -> None:
        """``reset_for_test`` returns the singleton to its initial state.

        The autouse fixture in this class already does this; the test is the
        contract the fixture rests on. A sibling slice that records a verdict
        into ``instance()`` and then sees another test's
        ``test_singleton_exposes_every_transport_not_attempted`` go green is
        what makes the singleton co-tenant-safe.
        """
        before = report_instance()
        before.record("bridge_aiohttp", Outcome.PROVEN)
        # Before resetting: at least one row is *not* ``not_attempted``.
        assert before.outcome("bridge_aiohttp") is Outcome.PROVEN

        reset_for_test()

        # After resetting: a fresh object, every row ``not_attempted``.
        assert report_instance() is not before
        assert set(report_instance().not_attempted_names()) == {
            "bridge_aiohttp",
            "curl_cffi",
            "provider_aiohttp",
            "botocore",
        }


# ── R4: the session-end completeness gate ────────────────────────────────


class TestCompletenessGate:
    """The session-end gate the T-E9 fixture calls at finalisation.

    The gate is pure over :func:`harness.conftest._run_completeness_gate`:
    a unit test drives it directly with a synthetic singleton state, so the
    landed-rows detection and the no-slice-ran skip are tested without
    standing up a session-wide fixture.
    """

    def test_landed_verdict_rows_returns_descriptor_rows(
        self,
    ) -> None:
        """``_landed_verdict_rows`` mirrors the verdict_row of every ``_SLICES`` entry."""
        from harness.conftest import _SLICES, _landed_verdict_rows

        expected = {descriptor[4] for descriptor in _SLICES}
        assert _landed_verdict_rows() == frozenset(expected)

    def test_run_completeness_gate_skips_when_no_slice_ran(self) -> None:
        """An untouched singleton is not a defect — the gate is a no-op.

        Without the skip, running :mod:`tests.harness.test_containment` in
        isolation would fail every CI leg on the very gate the gate is
        supposed to enable: the singleton's initial every-``not_attempted``
        state would raise. Falsification: temporarily remove the ``any_recorded``
        guard and this test starts failing.
        """
        from harness.conftest import _run_completeness_gate

        # ``_isolate_singleton`` has reset to a fresh every-not_attempted
        # state before this test; the gate must accept that as "no work".
        _run_completeness_gate()  # no raise

    @pytest.mark.parametrize(
        ("tree_shape", "expected"),
        [
            ("repo", False),
            ("mutants", True),
        ],
    )
    def test_the_mutmut_stand_down_keys_on_the_tree_shape(
        self, tmp_path: Path, tree_shape: str, expected: bool
    ) -> None:
        """The stand-down matches mutmut's copied tree and nothing else.

        Args:
            tmp_path: Pytest's per-test temporary directory.
            tree_shape: ``"repo"`` builds a checkout-shaped path
                (``<root>/tests/harness/conftest.py``), ``"mutants"`` the
                tree mutmut copies (``<root>/mutants/tests/harness/conftest.py``).
            expected: Whether the stand-down must fire.

        The predicate reads three ``.parent``s up and the name there; a
        drift in the ancestor count re-fires the gate red on every
        mutation leg, and an over-match (any checkout rooted at a
        directory named ``mutants``) stands the gate down in ordinary
        runs, silently. Both directions are pinned here, following the
        repo's rule that every suppression carries its own test.
        """
        from harness.conftest import _in_mutants_tree

        middle = "mutants/tests" if tree_shape == "mutants" else "tests"
        conftest = tmp_path / middle / "harness" / "conftest.py"
        conftest.parent.mkdir(parents=True)
        conftest.write_text("", encoding="utf-8")

        assert _in_mutants_tree(conftest) is expected

    def test_run_completeness_gate_raises_on_failed_landed_row(self) -> None:
        """``failed`` on a landed row is a product defect the gate surfaces.

        Falsification case (plan §1.4) for the session-end path: a gate
        that has never been shown to fail on a real defect is
        indistinguishable from one that cannot.
        """
        from harness.conftest import _run_completeness_gate

        report_instance().record("bridge_aiohttp", Outcome.FAILED)
        with pytest.raises(AssertionError, match="bridge_aiohttp") as excinfo:
            _run_completeness_gate()
        assert "failed" in str(excinfo.value)

    def test_run_completeness_gate_accepts_unsupported_landed_row(self) -> None:
        """``UNSUPPORTED`` is the partial-delivery verdict the design accepts.

        With KBR-64 landed, ``botocore`` is now an enforced row too: every
        landed slice must record either ``PROVEN`` or (for the slices with
        a 3.11 floor) ``UNSUPPORTED``. Recording ``UNSUPPORTED`` for
        ``curl_cffi`` while every other landed row reads ``PROVEN`` still
        passes — the design accepts partial delivery.
        """
        from harness.conftest import _run_completeness_gate

        report_instance().record("bridge_aiohttp", Outcome.PROVEN)
        report_instance().record("curl_cffi", Outcome.UNSUPPORTED, reason="no direct route")
        report_instance().record("provider_aiohttp", Outcome.PROVEN)
        report_instance().record("botocore", Outcome.PROVEN)
        # No raise: the only landed-but-not-PROVEN outcome the gate accepts.
        _run_completeness_gate()

    def test_run_completeness_gate_ignores_unlanded_rows(self) -> None:
        """A row whose owning slice has not landed is exempt, regardless of outcome.

        The auto-tightening property KBR-69 ships: only rows whose owning
        slice has a descriptor in :data:`_SLICES` are enforced. After
        KBR-64, all four §5.5 transports are landed, so no real verdict
        row is unlanded today — but a synthetic row whose name does not
        match any descriptor still proves the property: it can read
        ``FAILED`` and the gate ignores it.

        This replaces the older test that wrote a verdict on ``botocore``
        while it was still unlanded (KBR-64 pre-landing). That test's
        docstring named the auto-tightening as the reason; the day
        KBR-64 landed, ``botocore`` joined the enforced set, and the test
        had to be rewritten to keep asserting the unlanded property in
        the now-all-landed world.

        The synthetic unlanded row bypasses ``record()`` (which validates
        names against the registered transports) and writes directly to
        the singleton's internal entry map — the same seam the gate's
        exemption iterates, so the test exercises the production code
        path with an unlanded-name injection rather than a separate
        recording channel.
        """
        from harness.conftest import _run_completeness_gate
        from harness.containment import ReportEntry

        # All four landed rows PROVEN — gate passes.
        report_instance().record("bridge_aiohttp", Outcome.PROVEN)
        report_instance().record("curl_cffi", Outcome.PROVEN)
        report_instance().record("botocore", Outcome.PROVEN)
        report_instance().record("provider_aiohttp", Outcome.PROVEN)
        # The unlanded row in any state — gate still passes because the
        # gate only iterates rows in ``_landed_verdict_rows()``, and this
        # synthetic name has no descriptor.
        report_instance()._entries["future_provider_x"] = ReportEntry(outcome=Outcome.FAILED)
        _run_completeness_gate()  # no raise

    def test_run_completeness_gate_enforces_botocore_after_landing(self) -> None:
        """KBR-64 closed the botocore descriptor — the gate enforces it now.

        Counterpart to ``test_run_completeness_gate_ignores_unlanded_rows``:
        ``botocore`` is no longer exempt, so a ``FAILED`` (or
        ``NOT_ATTEMPTED``) verdict on its row raises the gate. The test's
        purpose is to lock the auto-tightening at the now-landed state so
        future slices observe the same tightening when they ship.
        """
        from harness.conftest import _run_completeness_gate

        # All three sibling slices PROVEN — only botocore is FAILED.
        report_instance().record("bridge_aiohttp", Outcome.PROVEN)
        report_instance().record("curl_cffi", Outcome.PROVEN)
        report_instance().record("provider_aiohttp", Outcome.PROVEN)
        report_instance().record("botocore", Outcome.FAILED)
        with pytest.raises(AssertionError, match="botocore") as excinfo:
            _run_completeness_gate()
        assert "failed" in str(excinfo.value)

    def test_all_landed_slice_phases_ran_is_true_when_every_dict_is_populated(self) -> None:
        """Every landed slice's phase dict populated → the session was full → gate fires."""
        from harness.conftest import _SLICES, _all_landed_slice_phases_ran, _PhaseOutcome

        saved = [dict(outcomes) for _p, _n, outcomes, _t, _r in _SLICES]
        try:
            for _prefix, names, outcomes, _teardown, _row in _SLICES:
                outcomes.update((name, _PhaseOutcome.PASSED) for name in sorted(names)[:1])
            assert _all_landed_slice_phases_ran() is True
        finally:
            for descriptor, snapshot in zip(_SLICES, saved, strict=True):
                descriptor[2].clear()
                descriptor[2].update(snapshot)

    def test_all_landed_slice_phases_ran_is_false_for_an_empty_dict(self) -> None:
        """One empty outcomes dict — one slice that never ran — makes the check false.

        Falsification case (plan §1.4) for the session-skip: a single
        slice file selected alone (or a unit test writing a verdict into
        the singleton without running any slice) leaves at least one
        landed slice's dict empty; the gate must skip rather than enforce
        on a partial session.
        """
        from harness.conftest import _SLICES, _all_landed_slice_phases_ran

        saved = [dict(outcomes) for _p, _n, outcomes, _t, _r in _SLICES]
        try:
            # Clear exactly one landed slice's outcomes dict: that slice's
            # phases never ran, so the session was partial.
            for _prefix, _names, outcomes, _teardown, _row in _SLICES:
                outcomes.clear()
                break
            assert _all_landed_slice_phases_ran() is False
        finally:
            for descriptor, snapshot in zip(_SLICES, saved, strict=True):
                descriptor[2].clear()
                descriptor[2].update(snapshot)


# ── R5: descriptor-shape validation (rejection branches) ──────────────────


class TestValidateSlices:
    """``_validate_slices`` rejection branches — every ``raise`` has a test.

    The function runs at conftest import, so a refactor that drops a guard
    lands green on every CI leg without anything in the suite noticing.
    Each branch gets its own test against a synthetic malformed
    descriptor, parameterised over the function's ``descriptors``
    argument so a malformed conftest never has to be imported to drive
    the rejection paths.
    """

    @staticmethod
    def _well_formed_descriptor(prefix: str = "tests/harness/test_x.py::", row: str = "x") -> tuple[Any, ...]:
        """A descriptor that passes every branch when used alone."""
        return (prefix, frozenset(), {}, {}, row)

    def test_well_formed_descriptors_pass(self) -> None:
        """The happy path: one descriptor, no duplicates, no errors."""
        from harness.conftest import _validate_slices

        # No raise.
        _validate_slices([self._well_formed_descriptor(prefix="tests/a.py::", row="a")])

    def test_wrong_arity_raises(self) -> None:
        """A 4-tuple (forgetting ``verdict_row``) raises naming the descriptor."""
        from harness.conftest import _validate_slices

        with pytest.raises(ValueError, match="binds 4 fields, expected 5"):
            _validate_slices([(  # noqa: COM818 — multi-line tuple literal for readability
                "tests/a.py::", frozenset(), {}, {},
            )])

    def test_non_string_file_prefix_raises(self) -> None:
        """``file_prefix`` is a nodeid prefix, not a regex — must be a string."""
        from harness.conftest import _validate_slices

        with pytest.raises(ValueError, match="non-string file_prefix"):
            _validate_slices([(123, frozenset(), {}, {}, "x")])

    def test_non_string_verdict_row_raises(self) -> None:
        """``verdict_row`` is a registered transport name — must be a string."""
        from harness.conftest import _validate_slices

        with pytest.raises(ValueError, match="non-string verdict_row"):
            _validate_slices([("tests/a.py::", frozenset(), {}, {}, 42)])

    def test_duplicate_file_prefix_raises(self) -> None:
        """Two descriptors with the same ``file_prefix`` would mis-dispatch outcomes."""
        from harness.conftest import _validate_slices

        descriptors = [
            self._well_formed_descriptor(prefix="shared.py::", row="a"),
            self._well_formed_descriptor(prefix="shared.py::", row="b"),
        ]
        with pytest.raises(ValueError, match="share file prefixes"):
            _validate_slices(descriptors)

    def test_duplicate_verdict_row_raises(self) -> None:
        """Two descriptors with the same ``verdict_row`` would mis-record verdicts."""
        from harness.conftest import _validate_slices

        descriptors = [
            self._well_formed_descriptor(prefix="tests/a.py::", row="shared"),
            self._well_formed_descriptor(prefix="tests/b.py::", row="shared"),
        ]
        with pytest.raises(ValueError, match="share verdict rows"):
            _validate_slices(descriptors)


# ── R6: the gate fixture's definition order ────────────────────────────────


class TestCompletenessGateFixtureOrder:
    """The gate fixture must be defined **first** among the session-scope autouse.

    Pytest finalises independent session-scope fixtures in reverse
    definition order, so the gate's teardown runs **last**, after the
    slice finalisers (defined further down) have written their verdicts.
    Moving the fixture below the slice finalisers would either fail
    every green session outright or, worse, hide the regression behind
    the ``any_recorded`` skip and silently stop enforcing anything.

    This is a structural test rather than a behavioural one because the
    only signal that distinguishes the two orderings is the conftest's
    source layout: at runtime, the fixtures are independent, and a
    behavioural test would assert against whichever order happened to
    ship. The same approach the repo uses elsewhere (T-E7's
    AST-level domination) — parse, walk, compare positions.
    """

    @staticmethod
    def _session_scope_autouse_fixture_lines(source: str) -> dict[str, int]:
        """Return the line number of every session-scope autouse fixture in ``source``.

        A fixture qualifies when it carries the decorator
        ``@pytest.fixture(scope="session", autouse=True)`` (any keyword
        order). The dict maps the fixture function's name to its
        ``def`` line.
        """
        tree = ast.parse(source)
        out: dict[str, int] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                if not isinstance(decorator.func, ast.Attribute):
                    continue
                if decorator.func.attr != "fixture":
                    continue
                kwargs = {kw.arg: kw.value for kw in decorator.keywords if kw.arg is not None}
                if not (
                    isinstance(kwargs.get("scope"), ast.Constant)
                    and kwargs["scope"].value == "session"
                    and isinstance(kwargs.get("autouse"), ast.Constant)
                    and kwargs["autouse"].value is True
                ):
                    continue
                out[node.name] = node.lineno
        return out

    def test_gate_fixture_is_first_among_session_scope_autouse(self) -> None:
        """``_enforce_containment_completeness`` is the topmost session-scope autouse.

        The session-end gate's docstring names this ordering as the
        invariant; a future edit that moves the fixture below the slice
        finalisers would either fail every green session or hide behind
        the ``any_recorded`` skip and silently stop enforcing anything.
        This test fails on either move with a message naming both the
        gate and the offending fixture.
        """
        from pathlib import Path

        conftest_path = Path(__file__).parent.parent / "harness" / "conftest.py"
        source = conftest_path.read_text(encoding="utf-8")
        positions = self._session_scope_autouse_fixture_lines(source)

        gate_line = positions.get("_enforce_containment_completeness")
        assert gate_line is not None, (
            "_enforce_containment_completeness fixture is missing from the conftest; the "
            "completeness gate has been removed entirely"
        )
        for name, line in positions.items():
            assert name == "_enforce_containment_completeness" or line > gate_line, (
                f"session-scope autouse fixture {name!r} (line {line}) is defined before "
                f"_enforce_containment_completeness (line {gate_line}): pytest reverses "
                "finalisation order, so the gate would run before this fixture has had "
                "a chance to write its verdict — the exact mistake the docstring warns "
                "against"
            )


# ── R1: the sealed-network harness ─────────────────────────────────────────


class TestSealedNetwork:
    """The proxy + recording upstream stood up together, addressed by the harness hostname."""

    async def test_starts_a_proxy_and_a_recorder_sharing_one_resolved_name(self, sealed_network: SealedNetwork) -> None:
        """``HARNESS_UPSTREAM_HOST:{port}`` resolves to the recorder via the proxy's map."""
        assert sealed_network.upstream_host == HARNESS_UPSTREAM_HOST
        assert sealed_network.upstream_port > 0

        target = f"{HARNESS_UPSTREAM_HOST}:{sealed_network.upstream_port}"
        assert target in sealed_network.proxy.resolve
        host, port = sealed_network.proxy.resolve[target]
        assert host == "127.0.0.1"
        assert port == sealed_network.recorder.port

    async def test_proxy_denies_the_real_upstream_names(self, sealed_network: SealedNetwork) -> None:
        """The real upstreams a missed seam would reach are refused by the proxy itself.

        A deny that resolves the names to a loopback address relies on nothing
        listening there; a runner with a service on that port on all
        interfaces turned it into a live tunnel. The proxy's own deny list does
        not depend on the machine.
        """
        for target in ("chatgpt.com:80", "chatgpt.com:443", "auth.openai.com:80", "auth.openai.com:443"):
            assert target in sealed_network.proxy.deny, target

    async def test_proxy_records_no_attempts_with_no_client(self, sealed_network: SealedNetwork) -> None:
        """A sealed network with no client reports zero CONNECT attempts."""
        assert sealed_network.proxy.attempts == []

    async def test_stopping_releases_the_proxy_port(self, certs: CertFiles) -> None:
        """After ``stop()`` the proxy's port is dead, and ``start()`` again binds a new one.

        T-E2's phase 2 stops the proxy mid-test; T-E1's own unit test shows the
        seam T-W5 already gives it keeps working through this harness too.
        """
        net = SealedNetwork(WireFormat.ANTHROPIC_MESSAGES, certs=certs)
        await net.start()
        old_port = net.proxy.port
        try:
            await net.stop()
            with pytest.raises(OSError):  # ConnectionRefusedError is an OSError subclass.
                await _connect_to("127.0.0.1", old_port)

            await net.start()
            try:
                assert net.proxy.port != 0
            finally:
                await net.stop()
        finally:
            await net.stop()  # Idempotent (T-W5's contract).

    async def test_stop_releases_the_recorder_even_if_the_proxy_stop_raises(self, certs: CertFiles) -> None:
        """The recorder stops even when the proxy's ``stop()`` raised (review M3).

        ``ConnectProxy.stop`` can raise ``TimeoutError`` on a stuck client. A
        teardown that stops there would leak the recorder's port for the rest
        of the session. The defect this test catches is a ``stop()`` that
        does not wrap the proxy's stop in ``try/finally`` — a sibling copy
        without the guard would leave the recorder running when the proxy's
        stop raised.
        """
        net = SealedNetwork(WireFormat.ANTHROPIC_MESSAGES, certs=certs)
        await net.start()
        recorder = net.recorder

        # Force the proxy's stop to raise so the guard is exercised.
        async def _raising_stop() -> None:
            raise TimeoutError("forced by test")

        net.proxy.stop = _raising_stop  # type: ignore[method-assign]
        with contextlib.suppress(TimeoutError):
            await net.stop()

        # `RecordingUpstream.stop()` clears its runner, and `port` then
        # raises — the observable that says "the recorder is really stopped",
        # not merely "harness forgot about it".
        with pytest.raises(RuntimeError, match="not running"):
            _ = recorder.port

    async def test_start_releases_the_recorder_when_the_proxy_start_raises(
        self, certs: CertFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The recorder is released when the proxy's ``start()`` raised (review M3/N4).

        ``__aenter__`` propagates a failure and ``__aexit__`` is never called
        on the failed entry, so without the guard the recorder would hold its
        port for the rest of the session. The twin of the stop-side test
        above: inject a raising ``ConnectProxy.start``, capture the recorder
        ``SealedNetwork.start`` built, and observe that its runner is gone —
        the distinction between "harness forgot about it" and "it really
        stopped" is made by holding the recorder handle directly.
        """
        net = SealedNetwork(WireFormat.ANTHROPIC_MESSAGES, certs=certs)
        started: list[RecordingUpstream] = []

        class _CapturingRecorder(RecordingUpstream):
            async def start(self, *args: object, **kwargs: object) -> None:
                await super().start(*args, **kwargs)  # type: ignore[arg-type]
                started.append(self)

        monkeypatch.setattr(containment, "RecordingUpstream", _CapturingRecorder)

        async def _raising_start(_proxy: ConnectProxy, ssl_context: ssl.SSLContext) -> None:
            raise OSError("forced by test")

        monkeypatch.setattr(ConnectProxy, "start", _raising_start)

        with pytest.raises(OSError):
            await net.start()

        assert len(started) == 1, "the recorder SealedNetwork built was not observed"
        with pytest.raises(RuntimeError, match="not running"):
            _ = started[0].port

    async def test_factory_receives_the_target_ssl_context_and_starts_without_a_kwarg(
        self, certs: CertFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A factory-built recorder is started with no ``ssl_context`` argument.

        ``CurlRecordingUpstream`` takes ``ssl_context`` at construction and its
        ``start()`` takes no arguments; ``RecordingUpstream`` takes the context
        at ``start()``. The factory contract hands the factory the **ready**
        ``SSLContext`` so the leaf-cert wiring stays in one place, and
        ``SealedNetwork.start`` calls ``await recorder.start()`` for a
        factory-built recorder (no ``ssl_context=`` kwarg) so neither shape
        breaks. The cert identity (not just the shape) is asserted via a
        ``server_ssl_context`` spy — the spy and ``SealedNetwork.start`` see
        the **same** ``SSLContext`` object, so ``is`` is a real identity check.
        """
        from harness.connect_proxy import server_ssl_context

        spy_ctx: list[tuple[Path, Path, ssl.SSLContext]] = []
        real_server_ctx = server_ssl_context

        def _recording_server_ctx(cert: Path, key: Path) -> ssl.SSLContext:
            ctx = real_server_ctx(cert, key)
            # SealedNetwork.start builds TWO contexts — the proxy's and the
            # recorder's — so the spy records the cert/key alongside and the
            # assertion matches on the target pair, not on call order.
            spy_ctx.append((cert, key, ctx))
            return ctx

        monkeypatch.setattr(containment, "server_ssl_context", _recording_server_ctx)

        seen_factory_ctx: list[ssl.SSLContext] = []
        seen_args: list[dict[str, object]] = []
        built_recorder: list[RecordingUpstream] = []

        class _FactoryRecorder(RecordingUpstream):
            def __init__(self, ssl_context: ssl.SSLContext, **kwargs: object) -> None:
                super().__init__(default_format=WireFormat.OPENAI_RESPONSES)
                self._ssl_context = ssl_context

            def __post_init__(self) -> None:
                # Bypass the base recorder's format allow-list — irrelevant
                # to the factory contract this test asserts.
                ...  # noqa: PIE790

            async def start(self, *args: object, **kwargs: object) -> None:
                seen_args.append(kwargs)
                # Delegate to the real start so the recorder actually binds a
                # port; the resolve map built by SealedNetwork reads
                # ``self._recorder.port``, which the base class populates.
                await RecordingUpstream.start(self, ssl_context=self._ssl_context)

        def _factory(ctx: ssl.SSLContext) -> _FactoryRecorder:
            seen_factory_ctx.append(ctx)
            rec = _FactoryRecorder(ctx)
            built_recorder.append(rec)
            return rec

        net = SealedNetwork(
            WireFormat.ANTHROPIC_MESSAGES,
            certs=certs,
            recorder_factory=_factory,  # type: ignore[arg-type]
        )
        await net.start()
        try:
            assert len(seen_factory_ctx) == 1, "the factory was not invoked exactly once"
            target_spy = [(k, c) for cert, k, c in spy_ctx if cert == certs.target_cert]
            assert len(target_spy) == 1, (
                f"SealedNetwork did not build a recorder SSLContext from target_cert "
                f"via the spy (spy recorded {[(cert, k) for cert, k, _ in spy_ctx]})"
            )
            key_used, ctx_for_target = target_spy[0]
            assert key_used == certs.target_key, (
                "SealedNetwork's target-cert ctx was built with the wrong key "
                f"(got {key_used}, expected {certs.target_key})"
            )
            assert seen_factory_ctx[0] is ctx_for_target, (
                "factory did not receive the SSLContext SealedNetwork built from the "
                "target cert/key — cert ownership must stay with SealedNetwork "
                f"(target cert carries {HARNESS_UPSTREAM_HOST!r} in its SAN)"
            )
            assert len(seen_args) == 1, "the factory's recorder was never started"
            assert "ssl_context" not in seen_args[0], (
                f"factory-built recorder's start() received ssl_context kwarg "
                f"({seen_args[0]!r}); CurlRecordingUpstream.start() takes no arguments"
                " — the factory binds the context at construction"
            )
            assert built_recorder, "no recorder was built by the factory"
            assert net.recorder is built_recorder[0], (
                "SealedNetwork's recorder is not the factory-built instance: cert/ctx "
                "ownership must flow through the factory, not be re-constructed"
            )
        finally:
            await net.stop()

    async def test_factory_owns_the_served_format(self, certs: CertFiles) -> None:
        """When a factory is given, ``fmt`` on the constructor is ignored.

        The factory is the T-E3/T-E4/T-E5 extension point and decides which
        wire format the recorder serves (the curl_cffi slice needs
        ``OPENAI_RESPONSES``; the botocore slice needs its own). Passing a
        different ``fmt`` to ``SealedNetwork`` should not override the
        factory's choice — the test asserts the recorder ends up with the
        factory's format.
        """

        class _FormatRecorder(RecordingUpstream):
            def __init__(self, ssl_context: ssl.SSLContext, **kwargs: object) -> None:
                super().__init__(default_format=WireFormat.OPENAI_RESPONSES)

            def __post_init__(self) -> None:
                # Same allow-list bypass as in the factory-contract test above: the
                # harness factory is format-agnostic and this test asserts ownership,
                # not the validity of a specific format under the base recorder's
                # product-level invariant.
                ...  # noqa: PIE790 — intentional no-op stub

        net = SealedNetwork(
            WireFormat.ANTHROPIC_MESSAGES,  # deliberately not the factory's format
            certs=certs,
            recorder_factory=lambda ctx: _FormatRecorder(ctx),  # type: ignore[arg-type, return-value]
        )
        await net.start()
        try:
            assert net.recorder.default_format is WireFormat.OPENAI_RESPONSES, (
                "factory-built recorder did not own the served format: the factory's "
                "default_format was overridden by the SealedNetwork fmt argument"
            )
        finally:
            await net.stop()


# ── R4: the containment transport extension interface ──────────────────────


class TestContainmentRegistry:
    """The protocol + registry T-E3..T-E5 plug into."""

    def test_bridge_aiohttp_is_registered_by_default(self) -> None:
        """``BridgeAiohttpContainment`` ships as the default registration."""
        assert "bridge_aiohttp" in registered_containment_transports()
        assert isinstance(get_containment_transport("bridge_aiohttp"), BridgeAiohttpContainment)

    def test_registering_a_duplicate_name_raises(self) -> None:
        """Two definitions for one transport is a coordination failure."""
        with pytest.raises(ValueError, match="already registered"):
            register_containment_transport("bridge_aiohttp", BridgeAiohttpContainment)

    def test_unknown_transport_lookup_raises(self) -> None:
        """Looking up an unregistered name is a caller bug, not a fallback."""
        with pytest.raises(LookupError):
            get_containment_transport("definitely_not_registered")


class TestBridgeAiohttpContainment:
    """``BridgeAiohttpContainment.drive_phase_1`` — the direct leg T-E2 builds on."""

    def test_direct_route_is_a_context_manager_over_sealed_network(self, sealed_network: SealedNetwork) -> None:
        """The protocol exposes ``direct_route``; the default implementation yields once.

        T-E3..T-E5 override this with their own transport-specific override
        (curl_cffi's ``--resolve`` mapping, botocore's ``endpoint_url``, the
        provider-aiohttp session's resolver hook). The bridge-aiohttp default
        is a no-op ``yield`` — the mechanism it needs (``socket.getaddrinfo``
        mapping) lives on ``drive_phase_1``, which enters
        ``self.direct_route(harness)`` so the override is in scope.
        """
        transport = BridgeAiohttpContainment()

        # The no-op ``direct_route`` is enterable and yields once; whatever
        # the with-body does runs inside.
        with transport.direct_route(sealed_network):
            pass  # Body ran; the with-block completed without raising.

    async def test_drive_phase_1_one_request_reaches_the_recorder_directly(
        self,
        sealed_network: SealedNetwork,
        aiohttp_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The bridge, egress off, resolver patched, posts once and lands on the harness.

        The recorder is TLS (see :attr:`SealedNetwork.upstream_base_url`), so
        the bridge's outbound aiohttp client must trust the harness CA — the
        fixture's job, on this hop and on the proxied phases' hop alike.
        """
        result = await BridgeAiohttpContainment().drive_phase_1(sealed_network, monkeypatch=monkeypatch)

        assert isinstance(result, Phase1Result)
        # Green-path expectations, stated separately so a defect that breaks
        # only one fails the test rather than masking another.
        assert result.status == 200, f"bridge answered {result.status}: {result.text!r}"
        assert len(result.captures) == 1, (
            f"recorder saw {len(result.captures)} capture(s), expected exactly 1: "
            "0 means the bridge reached some other upstream or the resolver mapping "
            "was bypassed; more than 1 means a retry ladder fired"
        )
        assert any(c.peer_port and c.peer_port > 0 for c in result.connections), (
            "recorder's connection log has no entry with a real peer port: the bridge's "
            "outbound connection was never logged, so the §5.2.1 join has nothing to bind to"
        )
        assert result.attempts == [], (
            f"proxy saw {len(result.attempts)} CONNECT attempt(s) with egress off: the "
            "direct leg went through the proxy by mistake, so phase 1 proved nothing"
        )

    async def test_drive_phase_1_with_a_broken_resolver_records_zero_connections(
        self,
        sealed_network: SealedNetwork,
        aiohttp_trusts_test_ca: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Falsification (plan §1.4): a wrong-port resolver must make the green path fail.

        The defect is "the resolver maps the harness hostname to a port with no
        listener". The bridge's aiohttp client attempts to connect, the
        kernel refuses; the test's outer ``aiohttp.ClientSession`` then times
        out at ``_DRIVE_TIMEOUT`` while :meth:`BridgeServer._make_upstream_request`'s
        :meth:`_wait_out_transport_blip` (server.py:8579) sleeps through
        ``_TRANSPORT_GRACE_DELAYS = (2.0, 4.0, 8.0, 16.0)`` (server.py:1030,
        summing to ``_TRANSPORT_GRACE_PERIOD = 30.0``, server.py:1029); the
        drive's ``status`` comes back as ``-1`` and
        ``text`` carries the ``TimeoutError`` repr. The recorder receives
        nothing in any of those shapes, which is what the green assertion
        ``captures == 1`` catches. The fixture is taken so the bridge's TLS
        verify step is in scope on the green path's notional branch — the
        broken-resolver branch never reaches TLS verify, but the
        consistency between this test and the green-path one is what the
        reader expects.

        **Cost: ~30 s.** The 10-second client timeout plus ``stop_async()``
        waiting out the bridge's in-flight retries is the price of driving
        a real bridge rather than a stub; the only way to make this test
        fast is to stop driving a real bridge, which would falsify a
        different claim.
        """
        broken_port = _find_closed_port()
        result = await BridgeAiohttpContainment().drive_phase_1(
            sealed_network, monkeypatch=monkeypatch, resolver_port=broken_port
        )

        # The phase-1 positive control failed; the bridge's reply is non-200
        # and the recorder holds no observation of the request.
        assert result.status != 200, (
            f"bridge answered {result.status} with a broken resolver: the positive control "
            "was supposed to fail, but a 200 means the resolver was bypassed"
        )
        assert result.captures == [], (
            f"recorder saw {len(result.captures)} capture(s) with a broken resolver: "
            "if the bridge really failed to reach it, the recorder must hold nothing"
        )


class TestVerdictFloorDetection:
    """The Python <3.11 floor-skip shape — the plan §8 done-when, honoured.

    The floor shape is: phase 1 ran and passed, the proxied phases are
    setup-skipped (absent from the outcomes dict), on an interpreter below
    3.11. The plan T-E3 row's done-when ("an outcome is recorded") requires
    the row to be claimed on every supported interpreter; T-E9's
    completeness gate accepts ``UNSUPPORTED`` as a permitted partial
    delivery. These tests pin the helper that detects the shape and the
    recorder that writes it.
    """

    def test_helper_true_on_below_311_with_phase1_passed_and_proxied_absent(self) -> None:
        """Phase 1 passed on <3.11 with all proxied phases absent — the floor shape."""
        from harness.conftest import _floor_unsupported_shape

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        assert _floor_unsupported_shape(outcomes, clean, version_info=(3, 10, 0)) is True, (
            "phase 1 passed on <3.11 with all proxied phases absent must be the floor shape"
        )

    def test_helper_false_on_or_above_311(self) -> None:
        """From 3.11 up, the floor shape never applies — the gate decides."""
        from harness.conftest import _floor_unsupported_shape

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        assert _floor_unsupported_shape(outcomes, clean, version_info=(3, 11, 0)) is False
        assert _floor_unsupported_shape(outcomes, clean, version_info=(3, 12, 1)) is False
        assert _floor_unsupported_shape(outcomes, clean, version_info=(3, 13, 0)) is False

    def test_helper_false_when_phase1_did_not_pass(self) -> None:
        """Phase 1 absent, failed, or skipped means the slice did not run clean — not the floor."""
        from harness.conftest import _floor_unsupported_shape

        # Phase 1 absent — a deleted/renamed phase; the finaliser's length
        # check catches that case, not the floor shape.
        assert _floor_unsupported_shape({}, {}, version_info=(3, 10, 0)) is False
        # Phase 1 FAILED — a real failure, not a floor.
        failed = {_PHASE_1_NAME: _PhaseOutcome.FAILED}
        assert _floor_unsupported_shape(failed, {}, version_info=(3, 10, 0)) is False
        # Phase 1 runtime-skipped — also not the floor.
        skipped = {_PHASE_1_NAME: _PhaseOutcome.SKIPPED}
        assert _floor_unsupported_shape(skipped, {}, version_info=(3, 10, 0)) is False

    def test_helper_false_when_phase1_teardown_failed(self) -> None:
        """Phase 1 call passed but teardown errored — same standard the gate applies."""
        from harness.conftest import _floor_unsupported_shape

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        teardown_failed = {_PHASE_1_NAME: _PhaseOutcome.FAILED}
        assert _floor_unsupported_shape(outcomes, teardown_failed, version_info=(3, 10, 0)) is False, (
            "phase 1 call passed but teardown failed must disqualify the floor shape: the "
            "gate's standard for every phase is PASSED call + PASSED teardown — the reason "
            "text would otherwise lie ('phase 1 passed' when phase 1 did not come back clean)"
        )

    def test_helper_false_when_phase1_teardown_absent(self) -> None:
        """Phase 1 teardown entry missing — strict form: phase 1 did not come back clean.

        :func:`_gate_passed` requires the teardown entry to be present and PASSED (same
        as call); the floor helper keeps the same standard. Absent is *not* a free pass
        — it would otherwise hide a setup-skipped phase 1 from the floor check.
        """
        from harness.conftest import _floor_unsupported_shape

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        # No teardown entry at all.
        assert _floor_unsupported_shape(outcomes, {}, version_info=(3, 10, 0)) is False

    def test_helper_false_when_any_proxied_phase_is_present(self) -> None:
        """A present proxied phase means real proxied work happened — not the floor."""
        from harness.conftest import _PROXIED_PHASE_NAMES, _floor_unsupported_shape

        one_passed = {
            _PHASE_1_NAME: _PhaseOutcome.PASSED,
            "test_proxy_up_every_peer_port_joins_a_tunnel": _PhaseOutcome.PASSED,
        }
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        assert _floor_unsupported_shape(one_passed, clean, version_info=(3, 10, 0)) is False
        assert any(n in one_passed for n in _PROXIED_PHASE_NAMES)
        # A present-but-failed proxied phase is observed work, not absence.
        one_failed = {
            _PHASE_1_NAME: _PhaseOutcome.PASSED,
            "test_proxy_down_leaves_the_recorder_with_zero_connections": _PhaseOutcome.FAILED,
        }
        assert _floor_unsupported_shape(one_failed, clean, version_info=(3, 10, 0)) is False

    def test_recorder_writes_unsupported_with_the_documented_reason(self) -> None:
        """A floor-shape recorder call writes ``UNSUPPORTED`` carrying the reason.

        The autouse ``_isolate_singleton`` at module scope resets the
        singleton before this test, so the only mutation observed is the
        recorder's own. The writer path is driven through the recorder's
        ``version_info`` override, so the test proves the row's shape on
        any interpreter — the 3.10 CI leg exercises the real path.
        """
        from harness.conftest import _record_unsupported_if_floor_shape
        from harness.containment import instance as report_instance

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        recorded = _record_unsupported_if_floor_shape(outcomes, clean, "curl_cffi", version_info=(3, 10, 0))

        assert recorded is True, "the recorder must claim the floor shape it was given"
        row = report_instance().entry("curl_cffi")
        assert row.outcome is Outcome.UNSUPPORTED
        assert row.reason is not None and "Python <3.11" in row.reason, (
            f"the recorded reason must name the floor (got {row.reason!r}) so a "
            "future maintainer can re-derive the decision"
        )

    def test_recorder_does_not_overwrite_an_existing_verdict(self) -> None:
        """A row that is no longer ``NOT_ATTEMPTED`` is left untouched."""
        from harness.conftest import _record_unsupported_if_floor_shape
        from harness.containment import instance as report_instance

        report_instance().record("curl_cffi", Outcome.PROVEN)
        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        recorded = _record_unsupported_if_floor_shape(outcomes, clean, "curl_cffi", version_info=(3, 10, 0))

        assert recorded is False, "an existing verdict must not be overwritten"
        assert report_instance().entry("curl_cffi").outcome is Outcome.PROVEN

    def test_recorder_noop_when_phase1_teardown_failed(self) -> None:
        """A phase-1 teardown failure on <3.11 must NOT be claimed as ``UNSUPPORTED``.

        The recorder's reason text is "phase 1 (direct leg) passed" — a claim
        that is false when the teardown errored. Leaving the row
        ``NOT_ATTEMPTED`` lets T-E9 surface the real failure.
        """
        from harness.conftest import _record_unsupported_if_floor_shape
        from harness.containment import instance as report_instance

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        teardown_failed = {_PHASE_1_NAME: _PhaseOutcome.FAILED}
        recorded = _record_unsupported_if_floor_shape(outcomes, teardown_failed, "curl_cffi", version_info=(3, 10, 0))

        assert recorded is False, (
            "the recorder must not claim UNSUPPORTED for a slice whose phase 1 teardown "
            "errored — that is a real failure, not a partial delivery"
        )
        assert report_instance().entry("curl_cffi").outcome is Outcome.NOT_ATTEMPTED, (
            "T-E9 must see the row as not_attempted (the slice failed at teardown, not at "
            "the floor); the floor-recording path here is the one that would have recorded "
            "UNSUPPORTED were teardowns not consulted"
        )

    def test_recorder_noop_above_311(self) -> None:
        """Above the floor the recorder is a no-op — the gate owns the verdict."""
        from harness.conftest import _record_unsupported_if_floor_shape
        from harness.containment import instance as report_instance

        outcomes = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        clean = {_PHASE_1_NAME: _PhaseOutcome.PASSED}
        assert _record_unsupported_if_floor_shape(outcomes, clean, "curl_cffi", version_info=(3, 11, 0)) is False
        assert report_instance().entry("curl_cffi").outcome is Outcome.NOT_ATTEMPTED


class TestProviderGate:
    """The T-E5 gate: nine names, two direct legs, three siblings.

    The T-E5 slice covers **both** aiohttp paths §5.5 names that bypass
    ``_session_for``, so its gate tracks nine tests and its floor shape
    is signalled by **two** direct-leg names (the serving leg's phase 1
    and the OAuth login leg's direct phase), not one. These tests pin
    the generalised floor helper and the writer against that shape, and
    the sibling guard against a third sibling row.
    """

    #: The T-E5 gate names, imported from the conftest so a rename in the
    #: slice file fails here (and in the slice's own verdict test) rather
    #: than drifting silently.
    def _names(self) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        """Return the T-E5 gate, direct-leg, and proxied name sets.

        Returns:
            ``(gate_names, direct_names, proxied_names)`` from
            :mod:`harness.conftest`.
        """
        from harness.conftest import (
            _PROVIDER_AIOHTTP_DIRECT_PHASE_NAMES,
            _PROVIDER_AIOHTTP_PHASE_TEST_NAMES,
            _PROVIDER_AIOHTTP_PROXIED_PHASE_NAMES,
        )

        return (
            _PROVIDER_AIOHTTP_PHASE_TEST_NAMES,
            _PROVIDER_AIOHTTP_DIRECT_PHASE_NAMES,
            _PROVIDER_AIOHTTP_PROXIED_PHASE_NAMES,
        )

    def test_floor_true_on_311_minus_with_both_direct_legs_passed(self) -> None:
        """Both direct-leg names passed on <3.11, all proxied absent — the floor."""
        from harness.conftest import _floor_unsupported_shape

        gate, direct, proxied = self._names()
        outcomes = {name: _PhaseOutcome.PASSED for name in direct}
        clean = dict(outcomes)
        assert (
            _floor_unsupported_shape(
                outcomes, clean, direct_leg_names=direct, proxied_names=proxied, version_info=(3, 10, 0)
            )
            is True
        ), "both direct-leg names passed on <3.11 with all seven proxied phases absent must be the T-E5 floor shape"
        assert len(gate) == 9 and len(direct) == 2 and len(proxied) == 7, (
            f"the T-E5 name sets drifted: gate={len(gate)}, direct={len(direct)}, "
            f"proxied={len(proxied)} — expected 9/2/7; a phase was added or "
            "removed without updating the sets"
        )

    def test_floor_false_when_one_direct_leg_did_not_pass(self) -> None:
        """One direct leg passed, the other absent — not the floor."""
        from harness.conftest import _floor_unsupported_shape

        _gate, direct, proxied = self._names()
        serving_only = {sorted(direct)[0]: _PhaseOutcome.PASSED}
        clean = dict(serving_only)
        assert (
            _floor_unsupported_shape(
                serving_only, clean, direct_leg_names=direct, proxied_names=proxied, version_info=(3, 10, 0)
            )
            is False
        ), (
            "a missing direct-leg phase disqualifies the floor shape: the slice "
            "did not run clean even on the legs that carry no skipif"
        )

    def test_floor_false_when_proxied_phase_present(self) -> None:
        """A present proxied phase means real proxied work happened — not the floor."""
        from harness.conftest import _floor_unsupported_shape

        _gate, direct, proxied = self._names()
        outcomes = {name: _PhaseOutcome.PASSED for name in direct}
        outcomes["test_the_oauth_login_leg_connects_nowhere_with_the_proxy_down"] = _PhaseOutcome.FAILED
        clean = {name: _PhaseOutcome.PASSED for name in direct}
        assert (
            _floor_unsupported_shape(
                outcomes, clean, direct_leg_names=direct, proxied_names=proxied, version_info=(3, 10, 0)
            )
            is False
        )

    def test_writer_claims_provider_row_under_floor_shape(self) -> None:
        """The floor writer records ``UNSUPPORTED`` on the ``provider_aiohttp`` row."""
        from harness.conftest import _record_unsupported_if_floor_shape
        from harness.containment import instance as report_instance

        _gate, direct, proxied = self._names()
        outcomes = {name: _PhaseOutcome.PASSED for name in direct}
        clean = dict(outcomes)
        recorded = _record_unsupported_if_floor_shape(
            outcomes,
            clean,
            "provider_aiohttp",
            direct_leg_names=direct,
            proxied_names=proxied,
            version_info=(3, 10, 0),
        )

        assert recorded is True
        row = report_instance().entry("provider_aiohttp")
        assert row.outcome is Outcome.UNSUPPORTED
        assert row.reason is not None and "Python <3.11" in row.reason

    def test_gate_passed_requires_every_nine_name_present_and_passed(self) -> None:
        """The nine-name gate passes only with all nine PASSED call and teardown."""
        from harness.conftest import _gate_passed

        gate, _direct, _proxied = self._names()
        all_passed = {name: _PhaseOutcome.PASSED for name in gate}
        assert _gate_passed(all_passed, dict(all_passed), gate) is True
        # One name short: the length check fails even though every entry passed.
        short = {name: _PhaseOutcome.PASSED for name in sorted(gate)[:-1]}
        assert _gate_passed(short, dict(short), gate) is False

    def test_third_sibling_row_exempt_when_its_gate_passed_and_row_is_proven(self) -> None:
        """A ``PROVEN`` third-sibling row is exempt; a non-passing gate is not."""
        from harness.conftest import _PHASE_TEST_NAMES, _record_proven_with_sibling_guard
        from harness.containment import instance as report_instance

        # The T-E2 gate passes, and both sibling rows are legitimately
        # PROVEN (their gates passed too). The guard must accept both
        # exemptions and write the bridge_aiohttp row.
        report_instance().record("curl_cffi", Outcome.PROVEN)
        report_instance().record("provider_aiohttp", Outcome.PROVEN)
        outcomes = {name: _PhaseOutcome.PASSED for name in _PHASE_TEST_NAMES}
        _record_proven_with_sibling_guard(
            outcomes,
            dict(outcomes),
            _PHASE_TEST_NAMES,
            "bridge_aiohttp",
            siblings=(
                ("curl_cffi", lambda: True),
                ("provider_aiohttp", lambda: True),
            ),
        )
        assert report_instance().entry("bridge_aiohttp").outcome is Outcome.PROVEN

    def test_third_sibling_row_not_exempt_when_its_gate_failed(self) -> None:
        """A rogue ``PROVEN`` on a sibling whose gate failed is still caught."""
        from harness.conftest import _PHASE_TEST_NAMES, _record_proven_with_sibling_guard

        report_instance().record("curl_cffi", Outcome.PROVEN)
        report_instance().record("provider_aiohttp", Outcome.PROVEN)
        outcomes = {name: _PhaseOutcome.PASSED for name in _PHASE_TEST_NAMES}
        with pytest.raises(AssertionError, match="provider_aiohttp"):
            _record_proven_with_sibling_guard(
                outcomes,
                dict(outcomes),
                _PHASE_TEST_NAMES,
                "bridge_aiohttp",
                siblings=(
                    ("curl_cffi", lambda: True),
                    # The provider gate did NOT pass — its PROVEN row is a
                    # rogue write the guard must surface.
                    ("provider_aiohttp", lambda: False),
                ),
            )

    def test_finaliser_writes_proven_when_every_phase_actually_passed(self) -> None:
        """End-to-end: the T-E5 finaliser writes ``PROVEN`` for ``provider_aiohttp``.

        Manually invokes :func:`_record_proven_with_sibling_guard` with the
        T-E5 names and a clean outcomes dict, exactly the shape the session
        finaliser feeds it when every gated test ran and passed. The sibling
        rows (``bridge_aiohttp``, ``curl_cffi``) are also ``PROVEN`` with
        their gates passed — the exemptions the guard accepts. The test
        proves the write happens, not that some test happened to record the
        verdict by accident.
        """
        from harness.conftest import (  # noqa: I001 -- grouped for readability
            _PROVIDER_AIOHTTP_PHASE_TEST_NAMES,
            _record_proven_with_sibling_guard,
        )
        from harness.containment import instance as report_instance

        report_instance().record("bridge_aiohttp", Outcome.PROVEN)
        report_instance().record("curl_cffi", Outcome.PROVEN)
        outcomes = {name: _PhaseOutcome.PASSED for name in _PROVIDER_AIOHTTP_PHASE_TEST_NAMES}
        teardown = {name: _PhaseOutcome.PASSED for name in _PROVIDER_AIOHTTP_PHASE_TEST_NAMES}
        _record_proven_with_sibling_guard(
            outcomes,
            teardown,
            _PROVIDER_AIOHTTP_PHASE_TEST_NAMES,
            "provider_aiohttp",
            siblings=(
                ("bridge_aiohttp", lambda: True),
                ("curl_cffi", lambda: True),
            ),
        )
        assert report_instance().entry("provider_aiohttp").outcome is Outcome.PROVEN

    def test_finaliser_writes_unsupported_on_311_minus_with_two_direct_legs(self) -> None:
        """End-to-end: the T-E5 finaliser writes ``UNSUPPORTED`` on the floor shape.

        Both direct-leg names passed on <3.11 with every proxied phase
        absent — the floor shape for T-E5. The writer records
        ``UNSUPPORTED`` with the documented reason so the plan's "an outcome
        is recorded" done-when holds on the floor interpreter.
        """
        from harness.conftest import (  # noqa: I001 -- grouped for readability
            _PROVIDER_AIOHTTP_DIRECT_PHASE_NAMES,
            _PROVIDER_AIOHTTP_PROXIED_PHASE_NAMES,
            _record_unsupported_if_floor_shape,
        )

        outcomes = {name: _PhaseOutcome.PASSED for name in _PROVIDER_AIOHTTP_DIRECT_PHASE_NAMES}
        clean = dict(outcomes)
        recorded = _record_unsupported_if_floor_shape(
            outcomes,
            clean,
            "provider_aiohttp",
            direct_leg_names=_PROVIDER_AIOHTTP_DIRECT_PHASE_NAMES,
            proxied_names=_PROVIDER_AIOHTTP_PROXIED_PHASE_NAMES,
            version_info=(3, 10, 0),
        )
        assert recorded is True
        row = report_instance().entry("provider_aiohttp")
        assert row.outcome is Outcome.UNSUPPORTED
        assert row.reason is not None and "Python <3.11" in row.reason


# ── Helpers (private) ─────────────────────────────────────────────────────


def _find_closed_port() -> int:
    """Reserve an ephemeral port and close it, returning a port whose socket is gone.

    Used by the falsification case to produce a number the client cannot dial.
    A subsequent ``connect()`` against this port is expected to fail with
    ``ConnectionRefusedError`` on every supported platform.

    Returns:
        A TCP port number that is no longer listening.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
    return port


async def _connect_to(host: str, port: int) -> None:
    """Open a TCP connection and close it immediately.

    Args:
        host: The host to dial.
        port: The port to dial.

    Raises:
        ConnectionRefusedError: When nothing is listening on ``port``.
    """
    _reader, writer = await asyncio.open_connection(host, port)
    writer.close()
