"""The register's schema and its trigger vocabulary.

``.system_design/TEST_SUITE.md`` §3.2 · plan task **T-W3** (KBR-26).

Everything here is a property of the data alone — it reads no file and resolves
no symbol, so it belongs at L1 by §2.2's allocation rule.  The guards that
compare the data against the design document and against the source tree read
real artifacts and live in :mod:`tests.harness.test_register_agreement` at L2.

The schema is small, and every assertion below exists because a specific way of
filling it in would be wrong in a way no later test could see.  A row escaping
the path vocabulary without a reason, a trigger member nothing uses, a row
declared conditional whose trigger is ``ALWAYS`` — each would ship green today
and surface months later as an oracle that claims too much or a corpus entry
nobody knows to write.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from harness import contract as c
from harness import register as r
from harness.test_contract import _KITTY_IMPORT

#: The path roots a register row may start at. ``residual`` is deliberately
#: **absent**: §3.3.1a makes it never a legal anchor, because a bare collection
#: claims its members and a non-empty residual fails the run before matching, so
#: such a row could only ever claim a delta the oracle was meant to stop at.
_LEGAL_ROOTS = ("envelope.", "conversation.", "headers[", "reply.", "route.")

#: The bare-collection anchors §3.3.1a defines, which claim their members and so
#: need the same "does this match anything" proof a wildcard does.
_COLLECTION_ANCHORS = (
    c.CONVERSATION_SYSTEM,
    c.CONVERSATION_TURNS,
    c.CONVERSATION_TOOLS,
    c.CONVERSATION_SAMPLING,
)

#: Every spelling that claims the whole ``envelope.extra`` collection, and which
#: §3.3.1a therefore makes illegal as a register anchor. The wildcard and its
#: legacy ``[]`` form reach an arbitrary wire key exactly as the bare collection
#: does, so a rule naming only the bare one has a one-character bypass.
_WHOLE_EXTRA = ("envelope.extra", "envelope.extra[*]", "envelope.extra[]")

def whole_extra_anchors(rows: tuple[r.MutationRow, ...]) -> tuple[str, ...]:
    """Report every row anchored at the whole ``envelope.extra`` collection.

    Pure, and separate from the assertion that applies it, for
    :func:`~harness.register.row_shape_problems`'s reason: plan §1.4 requires the
    falsification case to run in the suite, and a rule written inline in a ``for``
    over :data:`~harness.register.REGISTER` cannot be handed a deliberately bad
    row.  That matters more here than elsewhere — §3.3.1a's bare-``extra``
    prohibition is the one rule nothing else in the suite would notice, so an
    inline ``assert`` is one ``pass`` away from silent.

    Args:
        rows: The register data, normally :data:`~harness.register.REGISTER`.

    Returns:
        One ``<row id>:<path>`` entry per offending anchor, in register order.
        Empty when no row claims the collection.
    """
    return tuple(f"{row.id}:{path}" for row in rows for path in row.paths if path in _WHOLE_EXTRA)


#: Every register path whose *pattern* form differs from its concrete form,
#: paired with a concrete path built from the same helper. Module-level so the
#: parametrised test and the coverage check below read one list rather than two
#: that agree by luck.
#:
#: **Only those.** A path with no wildcard that claims no members -- ``envelope.
#: model``, ``headers[user-agent]``, ``conversation.sampling[max_tokens]``,
#: ``reply.parts[0]`` -- *is* its own concrete form, so asserting it matches
#: itself proves nothing: `_segment_matches` returns ``True`` on string equality
#: for any bracket-balanced string. Those paths are covered by
#: :meth:`TestThePathsEachRowTouches.test_every_path_has_balanced_brackets` and
#: by :data:`_LEGAL_ROOTS`, which is the honest division of labour. An earlier
#: draft listed ``reply.parts[0]`` against itself here and was exactly that
#: tautology.
_SHAPES: tuple[tuple[str, str], ...] = (
    (c.part_path(c.WILDCARD, c.WILDCARD), c.part_path(2, 0)),
    (c.tool_path(c.WILDCARD, "strict"), c.tool_path("get_weather", "strict")),
    (c.CONVERSATION_SAMPLING, c.sampling_path("temperature")),
    (c.CONVERSATION_SYSTEM, c.system_path(1)),
    (c.CONVERSATION_TURNS, c.turn_path(0, "role")),
    # M16's three, one per carrier Anthropic permits a cache breakpoint on.
    (c.system_path(c.WILDCARD, "cache_control"), c.system_path(1, "cache_control")),
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "cache_control"),
        c.part_path(2, 0, "cache_control"),
    ),
    (c.tool_path(c.WILDCARD, "cache_control"), c.tool_path("Bash", "cache_control")),
    # KBR-195 — M18's anchor (functionCall id synth on the Gemini route).
    (c.part_path(c.WILDCARD, c.WILDCARD, "id"), c.part_path(2, 0, "id")),
    # KBR-195 — M19's anchor (functionResponse tool_use_id synth).
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "tool_use_id"),
        c.part_path(2, 0, "tool_use_id"),
    ),
    # KBR-195 — M21's anchor (Gemini NON_BLOCKING calling toggle on a tool decl).
    (c.tool_path(c.WILDCARD, "behavior"), c.tool_path("get_weather", "behavior")),
    # KBR-195 — M22's anchor (Gemini thoughtSignature on a functionCall).
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "signature"),
        c.part_path(2, 0, "signature"),
    ),
    # KBR-195 — M23's anchor (Gemini functionResponse scheduling).
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "scheduling"),
        c.part_path(2, 0, "scheduling"),
    ),
    # KBR-195 — M24's anchor (Gemini part videoMetadata).
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "video_metadata"),
        c.part_path(2, 0, "video_metadata"),
    ),
    # KBR-195 — M25's anchor (Gemini image displayName).
    (
        c.part_path(c.WILDCARD, c.WILDCARD, "display_name"),
        c.part_path(2, 0, "display_name"),
    ),
    # KBR-59 (T-D10) — M30's anchor (Gemini response-direction functionCall-id
    # echo from KBR-257). The reply-side twin of M18/M19 — same field name,
    # response direction. ``_SHAPES`` carries both the request-side
    # ``part_path(WILDCARD, WILDCARD, "id")`` (M18's anchor) and the
    # reply-side ``reply_part_path(WILDCARD, "id")`` (M30's anchor); the
    # row text in ``register.py`` keeps the two paths distinct so
    # ``test_no_two_rows_are_indistinguishable`` does not collapse them.
    (c.reply_part_path(c.WILDCARD, "id"), c.reply_part_path(2, "id")),
    # KBR-59 (T-D10) — M32's anchor (Ollama-vs-CC part ordering on rare
    # Thinking+ToolUse replies).
    (c.reply_part_path(c.WILDCARD), c.reply_part_path(2)),
)


class TestTheRowsThemselves:
    """§3.2 publishes 89 live rows; the data must be those rows and no others."""

    def test_the_register_holds_every_live_row(self) -> None:
        """36 bridge-level rows less the withdrawn M13, plus 53 provider-level.

        The newest +1 is M35, the subscription relay's MCP beta declaration;
        before it came M34, the ``redacted_thinking`` strip. The +8 over the
        pre-KBR-195 count is the eight Gemini inbound rows
        KBR-195 added (M18..M25). The +1 over the pre-KBR-44 count is P5f
        (KBR-44). The +5 over the pre-KBR-258 count is P26..P30, the five
        Chat Completions cache-breakpoint drops the Anthropic adapter family
        performs on the translated route. The +7 over the pre-KBR-184 count is
        KBR-184: M26 (G31 metadata drop on the Anthropic family), P24 (G26
        CC-origin twin of P23), P31/P32 (G32 ollama + bedrock route drops),
        P33 (G33 Bedrock auto-toolChoice rewrite), P34 (G34 Anthropic
        parallel-false omission), P35 (G35 omitted legal tool_choice). The +4
        over the pre-KBR-137 count is P36/P37/P38/P42, the OpenCode Go
        Responses-route mutations (whole-body translate, eight CC-only drops,
        the max_tokens rename, the reasoning injection). The +2 over the
        pre-KBR-271 count is M9a/M9b, the two cache-breakpoint drops the M9
        fallback converter performs (KBR-271). The +1 over the pre-KBR-305
        count is P43, the six KBR-301 sampling keys dropped on the rebuild
        trio (Anthropic family + Bedrock + Ollama Cloud for ``n``; the
        other five carried on Ollama Cloud, the row's claims dormant on
        that route). The +3 over the pre-KBR-55 count is KBR-55: M27 (G28
        top_k drop on the translated non-Anthropic routes), M28 (G29 empty
        stop_sequences omission), M29 (G30 string-form stop rewritten into
        the list form). The +3 over the pre-KBR-59 count is the three
        response-direction rows KBR-59 adds (M30, M31, M32). The +1 over
        the pre-KBR-309 count is KBR-309's M33 (translated-route
        ``context_management`` drop, beta-gated) — id-renumbered from
        KBR-309's first-draft M27 because KBR-55 took that id on
        `origin/main`, and again from M30 because KBR-59 took M30/M31/M32
        (the KBR-271 "register-edit companion sites" lesson). KBR-309's
        first-draft M28 (parts-join claim) was dropped entirely on the
        rebase: KBR-308 already expanded `carry_cache_control=True` to hop 1,
        closing the join on every cache_control-bearing multi-part turn, and
        a bare-`parts[*]` claim would mask §3.3.1's "deleted part"
        falsification case — see `test_oracle_curl_cffi.py`'s
        `test_inbound_content_survives_while_introduced_is_caught`. All
        literals are the no-reflow damage test — a future change that
        drops a row or adds one without updating the guard fails loudly.
        """
        assert len(r.REGISTER) == 89

    def test_the_register_is_a_tuple_and_not_a_list(self) -> None:
        """`mypy` does not run over `tests/`, so the annotation is not enforcement.

        A mutable `REGISTER` would let one test's edit leak into the next.
        """
        assert isinstance(r.REGISTER, tuple)

    def test_row_ids_are_unique(self) -> None:
        """Every document and ticket refers to a row by id, so a duplicate is ambiguous."""
        ids = [row.id for row in r.REGISTER]
        # KBR-305: P43 must claim exactly the six KBR-301 sampling keys, in
        # the documented order. ``register_disagreements`` compares
        # membership + conditionality + order but not path content (the
        # row's ``paths`` tuple), so without this pin a data-side drift
        # goes uncaught — and the markdown row's path list is review-only.
        # Pinned here, in one place, against the closed ``SAMPLING_KEYS``
        # set so a future widening is a deliberate edit to both halves
        # rather than a silent one.
        p43 = next(row for row in r.REGISTER if row.id == "P43")
        assert p43.paths, "P43 must claim at least one sampling-path delta"
        assert p43.paths == tuple(c.sampling_path(k) for k in (
            "n",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "logprobs",
            "top_logprobs",
        )), (
            "P43 path tuple drifted from the documented six (KBR-305); "
            "update the markdown row in TEST_SUITE.md §3.2.2 to match"
        )
        for path in p43.paths:
            m = re.fullmatch(r"conversation\.sampling\[(.+)\]", path)
            assert m, f"P43 path {path!r} is not a sampling_path form"
            assert m.group(1) in c.SAMPLING_KEYS, (
                f"P43 path {path!r} names a sampling key outside the closed "
                f"SAMPLING_KEYS set — the projection cannot match it"
            )

        assert len(set(ids)) == len(ids)

    def test_a_row_cannot_be_edited_in_place(self) -> None:
        """The register is a specification.

        A test able to edit a row could make its own failure disappear; the
        falsification cases build a modified copy instead.
        """
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.REGISTER[0].conditional = True  # type: ignore[misc]

    def test_every_row_is_fully_populated(self) -> None:
        """An empty cell is a row that claims nothing while appearing to."""
        for row in r.REGISTER:
            assert row.site, f"{row.id} names no site"
            assert row.paths, f"{row.id} names no path"
            assert row.design_ref.startswith("§"), f"{row.id} does not point back at the design"
            assert row.scope, f"{row.id} names no scope (KBR-139)"

    def test_every_site_is_addressed_as_a_file_and_a_qualified_name(self) -> None:
        """A bare method name resolves in twelve provider modules at once.

        ``build_upstream_headers`` alone is defined in twelve of them, so an
        unqualified site would go on resolving no matter which class was renamed
        — the failure :mod:`tests.harness.test_register_agreement` exists to
        catch, made impossible here by the address form.
        """
        for row in r.REGISTER:
            for site in row.site:
                path, separator, qualified = site.partition(":")
                assert separator, f"{row.id}: site {site!r} names no file"
                assert path.startswith("kitty/") and path.endswith(".py"), f"{row.id}: {site!r}"
                assert qualified, f"{row.id}: site {site!r} names no symbol"


class TestTheTriggerVocabulary:
    """T-W6 indexes the corpus by these names, so the vocabulary is load-bearing."""

    def test_every_row_names_a_trigger_from_the_closed_vocabulary(self) -> None:
        """A free-form string would let two authors spell one condition two ways."""
        for row in r.REGISTER:
            assert isinstance(row.trigger, r.Trigger), f"{row.id} carries {row.trigger!r}"

    def test_every_trigger_in_the_vocabulary_is_used(self) -> None:
        """Drift in the other direction: a member nothing names is a stale condition."""
        used = {row.trigger for row in r.REGISTER}

        assert set(r.Trigger) - used == set()

    def test_a_row_that_always_fires_cannot_also_be_conditional(self) -> None:
        """The two fields must agree, or the row is permanently unsatisfiable.

        §3.3.2 assertion 2 would demand a corpus entry in which an
        ``ALWAYS`` row's mutation is absent. Nobody can write one. This is the
        defect class that reached §3.2.2's own unconditional list — M14, P20 and
        P21 sat outside it while their trigger cells read ``Always``.
        """
        for row in r.REGISTER:
            if row.trigger is r.Trigger.ALWAYS:
                assert not row.conditional, f"{row.id} always fires but is declared conditional"

    def test_rows_sharing_a_trigger_agree_on_whether_it_is_conditional(self) -> None:
        """One condition cannot be a request property for one row and a route property for another."""
        by_trigger: dict[r.Trigger, set[bool]] = {}
        for row in r.REGISTER:
            by_trigger.setdefault(row.trigger, set()).add(row.conditional)

        disagreements = {trigger.name for trigger, flags in by_trigger.items() if len(flags) > 1}

        assert disagreements == set()

    def test_no_two_rows_are_indistinguishable(self) -> None:
        """Guards against a degenerate vocabulary.

        A two-member enum (``ALWAYS``, ``CONDITIONAL``) would satisfy every other
        assertion here and destroy T-W6's index. Sharing is not forbidden
        outright — a row is allowed to be told apart by any of the three axes:

        * P3 and P4 share ``REASONING_EFFORT_PRESENT`` and differ by site;
        * P2a and P2b share a site and a path and differ by trigger, which
          §3.2.2 requires ("the oracle must not treat one as covering the other");
        * P9a and P9b share a site and a trigger and differ by path — one sets
          the User-Agent on three adapters, the other swaps MiMo's auth scheme.

        What must never happen is two rows alike on all three, because then no
        test could show that one fired and the other did not.
        """
        seen: set[tuple[r.Trigger, tuple[str, ...], tuple[str, ...]]] = set()
        for row in r.REGISTER:
            key = (row.trigger, row.site, row.paths)
            assert key not in seen, f"{row.id} is indistinguishable from an earlier row"
            seen.add(key)

    def test_the_two_truncation_rows_do_not_share_a_trigger(self) -> None:
        """§3.2.2 insists M3 and M4 are distinct, and the distinction is the trigger.

        M3 is the pre-processing pass and M4 the one inside compaction. (§3.2.1
        calls M3 "unconditional" meaning the *step* always runs; both rows are
        `conditional=True` here, since neither mutates without an oversized
        result.) One shared trigger would make M4's complement case wrong
        — it would be satisfied by a request that simply carries a small tool
        result, which says nothing about compaction.
        """
        rows = {row.id: row for row in r.REGISTER}

        assert rows["M3"].trigger is not rows["M4"].trigger


class TestThePathsEachRowTouches:
    """KBR-26 acceptance criterion 1: a path, or an escape with a reason."""

    def test_every_row_carries_a_path_or_an_escape_with_a_reason(self) -> None:
        """Asserted over the data, so a newly added row cannot slip past it."""
        assert [problem for row in r.REGISTER for problem in r.row_shape_problems(row)] == []

    def test_a_row_escaping_without_a_reason_is_rejected(self) -> None:
        """The falsification case for the rule above.

        §3.3.1a: an escape with an empty cell "would leave those rows silently
        unfalsifiable". A rule that never rejects anything is the same defect one
        level up.
        """
        silent_escape = dataclasses.replace(
            next(row for row in r.REGISTER if row.id == "P16"),
            not_projectable_reason=None,
        )

        assert any("without a reason" in problem for problem in r.row_shape_problems(silent_escape))

    def test_a_row_mixing_the_escape_with_real_paths_is_rejected(self) -> None:
        """The other malformed shape: a row that claims both to model its effect and not to."""
        both = dataclasses.replace(
            next(row for row in r.REGISTER if row.id == "M1"),
            paths=(c.ENVELOPE_MODEL, c.NOT_PROJECTABLE),
        )

        assert any("mixes the escape" in problem for problem in r.row_shape_problems(both))

    def test_every_path_has_balanced_brackets(self) -> None:
        """`path_matches` raises on an unbalanced bracket rather than mis-splitting.

        Named for what it proves and no more: ``path_matches(p, p)`` is ``True``
        for *any* bracket-balanced string, so this is a syntax check. That a
        pattern names something real is the next test's job.
        """
        for row in r.REGISTER:
            if not row.is_projectable:
                continue
            for path in row.paths:
                assert c.path_matches(path, path), f"{row.id}: {path!r} does not even match itself"

    @pytest.mark.parametrize(("pattern", "concrete"), _SHAPES)
    def test_each_pattern_shape_the_register_uses_names_a_concrete_path(self, pattern: str, concrete: str) -> None:
        """AC R3: a pattern must match a concrete path built from the same helper.

        A row whose pattern matches nothing claims nothing, and §3.3.2 assertion
        1 then reports a *false* I1 breach on a mutation that **is** registered.
        Every wildcard and bare-collection shape the register actually uses is
        listed here, so a change to the matcher that broke one would be caught.
        """
        assert pattern in {path for row in r.REGISTER for path in row.paths}, f"{pattern} is unused by the register"
        assert c.path_matches(pattern, concrete)

    def test_every_register_path_that_is_a_pattern_is_listed_in_the_shapes(self) -> None:
        """Otherwise a newly introduced pattern joins the register unproven.

        :data:`_SHAPES` is hand-written, so nothing would force
        ``turn_path(WILDCARD, "role")`` into it if a future row used one. A
        pattern that matches no concrete path claims nothing, and §3.3.2
        assertion 1 then reports a false I1 breach on a *registered* mutation —
        the direction §3.3.1a calls unrecoverable.

        Named for what it checks: a *pattern*, meaning a path whose form differs
        from the concrete path it names — one carrying a wildcard, or a bare
        collection that claims its members. A plain path such as
        ``headers[user-agent]`` is its own concrete form, so it is out of scope
        here by construction rather than by oversight; :data:`_SHAPES` records
        why.
        """
        covered = {pattern for pattern, _ in _SHAPES}
        used = {path for row in r.REGISTER for path in row.paths if c.WILDCARD in path or path in _COLLECTION_ANCHORS}

        assert used - covered == set(), (
            f"used by the register but never shown to match anything: {sorted(used - covered)}"
        )

    def test_every_path_starts_at_a_root_the_vocabulary_defines(self) -> None:
        """§3.3.1a closes the set of roots. A typo would build an unreachable path."""
        for row in r.REGISTER:
            if not row.is_projectable:
                continue
            for path in row.paths:
                assert path.startswith(_LEGAL_ROOTS), f"{row.id}: {path!r} names no root in the vocabulary"

    def test_every_legal_root_is_one_the_register_actually_uses(self) -> None:
        """The other half, and the half that caught a contradiction.

        ``residual`` was on this list while
        :meth:`test_no_row_is_anchored_at_the_residual` forbade it and §3.3.1a
        called it never legal — two assertions in one class stating opposite
        rules, with nothing to say which was the rule. A permitted-roots list
        nothing checks drifts into describing a vocabulary rather than this
        register's use of it.
        """
        unused = [
            root
            for root in _LEGAL_ROOTS
            if not any(path.startswith(root) for row in r.REGISTER if row.is_projectable for path in row.paths)
        ]

        assert unused == [], f"declared legal but used by no row: {unused}"

    def test_no_row_is_anchored_at_the_residual(self) -> None:
        """§3.3.1a: `residual` is never a legal anchor.

        A bare collection claims its members, and a non-empty residual fails the
        run *before* register matching, so such a row could only ever claim a
        delta the oracle was supposed to stop at — including the injected
        ``x-kitty-trace`` field that is one of §3.3.1's five mandatory
        falsification cases. P1 is the row that wanted it.
        """
        for row in r.REGISTER:
            for path in row.paths:
                assert not path.startswith("residual"), f"{row.id} is anchored at the residual"

    def test_no_row_claims_the_whole_extra_collection(self) -> None:
        """§3.3.1a: `envelope.extra` is never a legal anchor, and the matcher will not say so.

        The bare form *matches* — a bracket-free pattern segment claims a
        bracketed member of itself — so nothing else in this suite would notice a
        row using it. `extra` is where the injections live (P2a, P2b, P3, P4, P10
        and P22's `reasoning` row), so a bare anchor would claim a registered
        *injection* on the same route as a registered *drop*.

        P13/P14's bare `conversation.sampling` is not a precedent, and §3.3.1a
        says why at length: not because bare and enumerated agree there — they do
        not — but because a closed set nothing injects into absorbs at worst
        another sampling key, while `envelope.extra` absorbs whole rows.

        All three spellings, because they claim the same thing: the wildcard and
        its legacy `[]` form over-claim exactly as the bare collection does, and
        a rule naming only the bare one is a rule with a one-character bypass.
        """
        assert whole_extra_anchors(r.REGISTER) == ()

    @pytest.mark.parametrize("spelling", _WHOLE_EXTRA)
    def test_a_doctored_row_claiming_the_whole_collection_is_reported(self, spelling: str) -> None:
        """Plan §1.4's deliberate defect for the rule above.

        Measured during review: with the rule written inline, replacing its
        `assert` with `pass` left the whole suite green — because the rule's own
        docstring is right that nothing else notices. A prohibition whose
        negative control is missing is a prohibition on the honour system.
        """
        doctored = dataclasses.replace(next(row for row in r.REGISTER if row.id == "P23"), paths=(spelling,))

        assert whole_extra_anchors((doctored,)) == (f"P23:{spelling}",)

    @pytest.mark.parametrize("spelling", _WHOLE_EXTRA)
    def test_every_whole_extra_spelling_really_claims_a_wire_key(self, spelling: str) -> None:
        """The forbidden list must name paths that are actually dangerous.

        A spelling the matcher rejects claims nothing and forbidding it would be
        theatre; the rule earns its place only for patterns that *do* reach an
        arbitrary key. This is the positive control §6.2 asks of any guard.
        """
        assert c.path_matches(spelling, c.extra_path("truncation"))

    def test_p23_enumerates_its_keys_and_does_not_reach_the_reasoning_injection(self) -> None:
        """The regression case for the rule above, on the row that wanted to break it.

        KBR-171. P23 claims sixteen dropped control fields on the
        Responses-origin path; P22 (§9.2's G23) claims an injected `reasoning`
        on the same route. Over-claiming is silent, so the boundary is asserted
        rather than left to the anchoring comment.
        """
        p23 = next(row for row in r.REGISTER if row.id == "P23")

        # `==` on both, because set equality elsewhere cannot see a duplicated key.
        assert len(p23.paths) == len(set(p23.paths)) == 16
        assert all(path.startswith("envelope.extra[") for path in p23.paths)
        assert not any(c.path_matches(path, c.extra_path("reasoning")) for path in p23.paths)

    def test_p22_claims_the_reasoning_injection_across_all_four_sites(self) -> None:
        """The positive counterpart of the guard above: G23's row, landed (KBR-149).

        The gap walk counted three injection sites; the fourth --
        `_cc_to_responses`, the CC-origin builder P13 names -- injects from the
        same key and predates the ticket, so the row names all four. P23 may
        not reach this address (the guard above); P22 is the row that may.
        """
        p22 = next(row for row in r.REGISTER if row.id == "P22")

        assert p22.trigger is r.Trigger.REASONING_EFFORT_PRESENT
        assert p22.paths == (c.extra_path("reasoning"),)
        assert p22.conditional is True
        assert p22.site == (
            "kitty/providers/openai_subscription.py:OpenAISubscriptionAdapter._prepare_responses_body",
            "kitty/providers/openai_subscription.py:OpenAISubscriptionAdapter._cc_to_responses",
            "kitty/providers/openai_subscription.py:OpenAISubscriptionAdapter.make_request",
            "kitty/providers/openai_subscription.py:OpenAISubscriptionAdapter.stream_request",
        )

    def test_p15_is_anchored_at_strict_and_not_at_the_whole_tool(self) -> None:
        """The regression case §3.3.1a names by hand.

        A pattern is a prefix, so ``conversation.tools[*]`` would claim a
        *deleted tool description* — one of §3.3.1's five oracle falsification
        cases — and the matcher cannot detect that by construction.
        """
        p15 = next(row for row in r.REGISTER if row.id == "P15")

        assert p15.paths == ("conversation.tools[*].strict",)
        assert not c.path_matches(p15.paths[0], "conversation.tools[get_weather].description")

    def test_the_escape_is_used_only_where_the_design_expects_it(self) -> None:
        """§3.3.1a names the whole-body translations and P16; P1 and M15 were added with a reason.

        Pinned so that widening the escape is a deliberate edit here, not a
        quiet way to make a hard row go away.  M15 (KBR-144) is the seventh: the
        two spellings of a Responses ``input`` are one request, so the rewrite is
        invisible to a wire-independent projection for P16's reason.  P36
        (KBR-137) is the eighth: OpenAI Responses is a fifth wire format M2
        does not name, and the per-message / envelope-unwrap renames inside it
        have no path vocabulary, for the same reason P11/P12 have none.  M29
        (KBR-55 / G30) is the ninth: the ``stop: "END"`` and ``stop: ["END"]``
        spellings are one Chat Completions request, the rewrite is invisible
        to a wire-independent projection for M15's exact reason, and the
        ``not_projectable_reason`` binds T-A2 / KBR-34 to read both forms
        identically (the same clause M15 binds on T-A3).
        """
        escaped = {row.id for row in r.REGISTER if not row.is_projectable}

        assert escaped == {"M2", "M9", "M15", "M29", "P1", "P11", "P12", "P16", "P36"}

    def test_m15_still_binds_the_reader_its_escape_depends_on(self) -> None:
        """M15's escape is only sound while T-A3 reads both spellings alike.

        The binding lives in prose — this reason and the plan's T-A3 row — and
        nothing else reads either. A reword would delete it in silence, so the
        one word that makes it findable is pinned.
        """
        m15 = next(row for row in r.REGISTER if row.id == "M15")

        assert "T-A3" in (m15.not_projectable_reason or "")

    def test_m29_binds_the_reader_its_escape_depends_on(self) -> None:
        """M29's escape (KBR-55 / G30) is only sound while T-A2 reads both stop spellings alike.

        Same posture as :meth:`test_m15_still_binds_the_reader_its_escape_depends_on`:
        the binding lives in prose and a reword deletes it in silence, so the
        one binding token (``T-A2`` / KBR-34) is pinned.
        """
        m29 = next(row for row in r.REGISTER if row.id == "M29")

        assert "T-A2" in (m29.not_projectable_reason or "")


class TestTheModuleStandsAlone:
    """§3.3.1's independent-oracle rule, applied to the specification itself.

    The pattern is **imported from** :mod:`tests.harness.test_contract` rather
    than restated. A second regex written from memory is how one guard ends up
    catching nine spellings and its twin catching three, with nothing to say
    which is which — and this guard's only value is that it cannot rot.
    """

    def test_the_register_imports_nothing_from_kitty(self) -> None:
        """A specification that reads its subject is satisfied by whatever the subject does.

        :func:`~harness.register.defined_symbols` reads ``src/kitty`` as text,
        through :mod:`ast`, which is why the source scan does not breach this.

        Read from source rather than by inspecting imports, so an import inside a
        function body is caught as well as a module-level one.
        """
        source = Path(r.__file__).read_text(encoding="utf-8")

        # A guard that passes on an empty read is indistinguishable from one that
        # cannot fail (house rule, `tests/test_egress_coverage.py`).
        assert len(source) > 1000, "read no meaningful source; the guard would pass vacuously"

        offending = [line.strip() for line in source.splitlines() if _KITTY_IMPORT.search(line)]

        assert offending == [], f"register.py must not import kitty: {offending}"

    def test_the_import_guard_fires_on_every_form_it_claims_to_catch(self) -> None:
        """The positive control. Without it a dead pattern reads as a clean bill of health."""
        forms = [
            "from kitty.bridge import server",
            "import kitty",
            "from  kitty import server",
            "import  kitty.bridge",
            "from src.kitty import server",
            'mod = importlib.import_module("kitty.bridge.server")',
            '__import__("kitty")',
            'mod = importlib.import_module("src.kitty.bridge.server")',
            '__import__("src.kitty")',
        ]

        undetected = [form for form in forms if not _KITTY_IMPORT.search(form)]

        assert undetected == [], f"the guard would miss these: {undetected}"

    def test_the_import_guard_does_not_fire_on_innocent_text(self) -> None:
        """The negative control: a pattern matching everything would also pass above.

        The last two lines are real content of ``register.py`` — it discusses
        importing kitty at length and reads ``src/kitty`` through :mod:`ast`.
        """
        innocent = [
            "# kitty-bridge is the product under test",
            "from harness import contract as c",
            "**It imports nothing from ``src/kitty``, and must not.**",
            'for path in sorted(src_root.rglob("*.py")):',
        ]

        assert [line for line in innocent if _KITTY_IMPORT.search(line)] == []


class TestTheTriggerArrangingBy:
    """KBR-186 — every non-ALWAYS trigger declares how it is arranged.

    The classification table is the spec.  Moving any trigger to the wrong kind
    fails exactly the test that pins that trigger (``F1``); the falsification
    cases below are the design's adversarial twins for plan §1.4.
    """

    def test_arranging_by_is_a_four_value_enum(self) -> None:
        """The four kinds the ticket names — no fifth, no fourth.

        ``ALWAYS`` is the absence of a condition (per the register docstring) and
        does not carry an ``arranged_by``; the four real kinds are what the
        enum enumerates.
        """
        assert {member.name for member in r.ArrangingBy} == {
            "REQUEST",
            "ROUTE",
            "RESPONSE",
            "PROFILE",
        }

    def test_always_does_not_carry_an_arranging_by(self) -> None:
        """``ALWAYS`` is "the absence of a condition, not a condition".

        Attaching an ``arranged_by`` to it would classify something the register
        says is un-classifiable, and the derived ``NOT_CORPUS_DECIDABLE`` rule
        (REQUEST is the only corpus-decidable kind) would have to special-case
        it again.  Both halves of that are the drift this ticket exists to kill.
        """
        assert "arranged_by" not in vars(r.Trigger.ALWAYS)

    def test_every_non_always_trigger_has_an_arranging_by(self) -> None:
        """The positive control on the schema.

        A trigger without ``arranged_by`` would not be picked up by the
        derivation, and the corpus loader would silently treat it as
        corpus-decidable — the under-claiming hazard §3.3.1a calls unrecoverable.
        """
        for trigger in r.Trigger:
            if trigger is r.Trigger.ALWAYS:
                continue
            assert hasattr(trigger, "arranged_by"), f"{trigger.name} has no arranged_by"
            assert trigger.arranged_by in set(r.ArrangingBy), (
                f"{trigger.name}.arranged_by is {trigger.arranged_by!r}"
            )

    def test_classification_matches_the_specified_table(self) -> None:
        """F1 — the full (trigger → arranged_by) table, per the ticket.

        Any member moved to the wrong kind fails this test by name.  The table
        is the spec; the test is the guard.
        """
        expected: dict[r.Trigger, r.ArrangingBy] = {
            r.Trigger.PROFILE_SETS_MODEL: r.ArrangingBy.PROFILE,
            r.Trigger.NON_NATIVE_UPSTREAM_WIRE: r.ArrangingBy.ROUTE,
            r.Trigger.TOOL_RESULT_OVER_LIMIT: r.ArrangingBy.REQUEST,
            r.Trigger.COMPACTION_RAN_WITH_OVERSIZED_TOOL_RESULT: r.ArrangingBy.PROFILE,
            r.Trigger.OVER_COMPACTION_BUDGET: r.ArrangingBy.PROFILE,
            r.Trigger.UPSTREAM_REJECTED_OVERSIZED_ON_BALANCING: r.ArrangingBy.RESPONSE,
            r.Trigger.ORPHAN_TOOL_RESULT: r.ArrangingBy.REQUEST,
            r.Trigger.THINKING_ROUNDTRIP_REJECTED: r.ArrangingBy.RESPONSE,
            r.Trigger.NATIVE_TOOL_USE_FORMAT_ERROR: r.ArrangingBy.RESPONSE,
            r.Trigger.GEMINI_PROTOCOL: r.ArrangingBy.ROUTE,
            r.Trigger.GEMINI_NON_STREAMING: r.ArrangingBy.REQUEST,
            r.Trigger.GEMINI_INBOUND_ID_ABSENT: r.ArrangingBy.REQUEST,
            r.Trigger.UPSTREAM_EMPTY_RESPONSE: r.ArrangingBy.RESPONSE,
            r.Trigger.ZAI_THINKING_ENABLED: r.ArrangingBy.REQUEST,
            r.Trigger.ZAI_THINKING_DISABLED: r.ArrangingBy.REQUEST,
            r.Trigger.REASONING_EFFORT_PRESENT: r.ArrangingBy.REQUEST,
            r.Trigger.MAX_TOKENS_ABSENT: r.ArrangingBy.REQUEST,
            r.Trigger.MULTIPLE_SYSTEM_BLOCKS: r.ArrangingBy.REQUEST,
            r.Trigger.ANTHROPIC_THINKING_ENABLED: r.ArrangingBy.REQUEST,
            r.Trigger.ADAPTIVE_THINKING_KEYS_PRESENT: r.ArrangingBy.REQUEST,
            r.Trigger.ASSISTANT_TURN_LACKS_THINKING_BLOCK: r.ArrangingBy.REQUEST,
            r.Trigger.NON_STREAMING_MAX_TOKENS_OVER_4096: r.ArrangingBy.REQUEST,
            r.Trigger.THINKING_SIGNALLED_OR_INFERRED: r.ArrangingBy.REQUEST,
            r.Trigger.OUTPUT_CONFIG_PRESENT: r.ArrangingBy.REQUEST,
            r.Trigger.CC_ORIGIN_PATH: r.ArrangingBy.ROUTE,
            r.Trigger.RESPONSES_ORIGIN_PATH: r.ArrangingBy.REQUEST,
            r.Trigger.ALLOWLISTED_FIELD_IS_FALSY: r.ArrangingBy.REQUEST,
            r.Trigger.NON_ENTRA_CREDENTIAL: r.ArrangingBy.PROFILE,
            r.Trigger.CHATGPT_ACCOUNT_ID_PRESENT: r.ArrangingBy.PROFILE,
            r.Trigger.THINKING_SIGNATURE_REJECTED: r.ArrangingBy.RESPONSE,
            r.Trigger.REDACTED_THINKING_UNSUPPORTED: r.ArrangingBy.RESPONSE,
            r.Trigger.REPLAYED_MCP_BLOCKS: r.ArrangingBy.REQUEST,
            r.Trigger.BEDROCK_FORCES_AUTO_TOOL_CHOICE: r.ArrangingBy.REQUEST,
            r.Trigger.ANTHROPIC_PARALLEL_FALSE_OMITTED: r.ArrangingBy.REQUEST,
            r.Trigger.TOOL_CHOICE_OMITTED_AS_LEGAL_BUT_UNSUPPORTED: r.ArrangingBy.REQUEST,
            r.Trigger.ANTHROPIC_TOP_K_PRESENT: r.ArrangingBy.REQUEST,
            r.Trigger.EMPTY_STOP_SEQUENCES: r.ArrangingBy.REQUEST,
            # KBR-59 (T-D10) — three new response-direction triggers,
            # all RESPONSE per the row text in ``register.py``. The
            # classification matches the ArrangingBy.RESPONSE
            # enumeration update; KBR-59 spec documents why each is a
            # property of the captured reply rather than a corpus
            # entry.
            r.Trigger.CAPTURED_TOOL_CALL_ID_PRESENT: r.ArrangingBy.RESPONSE,
            r.Trigger.OLLAMA_CANONICAL_TOOL_CALLING_REPLY: r.ArrangingBy.RESPONSE,
            r.Trigger.REPLY_CONTAINS_THINKING_AND_TOOL_USE: r.ArrangingBy.RESPONSE,
        }

        assert set(expected) == set(r.Trigger) - {r.Trigger.ALWAYS}, (
            "the classification table and the vocabulary drifted — either a "
            "trigger was added without a row in expected or vice versa"
        )

        for trigger, want in expected.items():
            assert trigger.arranged_by is want, (
                f"{trigger.name} is classified as {trigger.arranged_by.name!r}; "
                f"the spec says {want.name!r}"
            )

    def test_cc_origin_path_docstring_states_route_through_cc_to_responses(self) -> None:
        """F4 — the docstring on ``CC_ORIGIN_PATH`` settles the KBR-178 ambiguity.

        KBR-178 made the ambiguity observable for the first time by carrying
        ``stop`` from the Messages ingress into the CC body.  The docstring must
        state reading (2) explicitly so an oracle run that meets the trigger on
        a Messages-origin entry does not report a false I1 breach.
        """
        doc = r.Trigger.CC_ORIGIN_PATH.__doc__ or ""
        assert "_cc_to_responses" in doc, (
            "the docstring must name the dispatch site, not the inbound wire"
        )
        # 'regardless of' or 'any non-Responses origin' — both forms name reading (2).
        assert ("regardless of" in doc.lower()) or ("non-responses origin" in doc.lower()), (
            "the docstring must explicitly state reading (2): the body reaching "
            "_cc_to_responses regardless of inbound wire"
        )

    def test_cc_origin_path_is_route_responses_origin_path_is_request(self) -> None:
        """The asymmetry, recorded as a test.

        The two triggers look like a symmetric pair — they share an adapter and
        the dispatch is the same single bit (``_original_body``).  The
        classification is asymmetric because the ticket says CC_ORIGIN_PATH is
        ROUTE (the provider decides) and RESPONSES_ORIGIN_PATH is REQUEST (the
        inbound wire is Responses).  A future reader who notices the symmetry
        must not silently unify them.
        """
        assert r.Trigger.CC_ORIGIN_PATH.arranged_by is r.ArrangingBy.ROUTE
        assert r.Trigger.RESPONSES_ORIGIN_PATH.arranged_by is r.ArrangingBy.REQUEST

    def test_responses_origin_path_docstring_names_inbound_wire(self) -> None:
        """The mirror-image half of F4 — the genuine inbound-wire trigger.

        Unlike ``CC_ORIGIN_PATH``, this trigger is decided by the body the
        inbound wire carries (Responses-shaped), not by the adapter's dispatch.
        A docstring that names the inbound wire makes the asymmetry explicit.
        """
        doc = r.Trigger.RESPONSES_ORIGIN_PATH.__doc__ or ""
        assert "responses" in doc.lower(), (
            "the docstring must name the inbound wire shape that decides the trigger"
        )


def _row(row_id: str) -> r.MutationRow:
    """Return the live row with ``row_id``, or fail the test loudly."""
    for row in r.REGISTER:
        if row.id == row_id:
            return row
    raise AssertionError(f"no live row with id {row_id!r}")


class TestTheScopeColumn:
    """The scope data is the reviewed record of where each row is reachable (KBR-139).

    Five load-bearing derived facts are pinned here with the reason alongside
    each, so a future row edit that silently drifts a scope value fails loudly
    rather than surfacing only as an oracle breach on a T-D9 run.
    """

    def test_the_sentinel_matches_any_provider(self) -> None:
        """``(ALL_PROVIDERS,)`` is the "every provider" value the deliverable names."""
        sentinel_row = _row("M1")  # any sentinel row; M1 is the example.
        assert r.row_is_in_scope(sentinel_row, "anthropic")
        assert r.row_is_in_scope(sentinel_row, "openai_subscription")
        # The sentinel interpretation is "sentinel IN scope", not "key IS sentinel".
        assert r.row_is_in_scope(sentinel_row, r.ALL_PROVIDERS)

    def test_an_explicit_scope_matches_only_its_members(self) -> None:
        """A non-sentinel tuple is a set membership test, not a substring match."""
        explicit_row = _row("P9b")  # ("mimo",)
        assert r.row_is_in_scope(explicit_row, "mimo")
        assert not r.row_is_in_scope(explicit_row, "kimi")
        assert not r.row_is_in_scope(explicit_row, "anthropic")
        assert not r.row_is_in_scope(explicit_row, r.ALL_PROVIDERS)

    def test_p8_scope_is_exactly_its_four_callers(self) -> None:
        """P8's base-class site is reached by exactly four adapters (ticket's own example).

        ``ProviderAdapter._inject_empty_reasoning_content`` is called from
        ``kimi.py:95``, ``custom_openai.py:105``, and ``zai.py:79``
        (the ``_ZaiBase`` whose two subclasses are ``ZaiRegularAdapter`` and
        ``ZaiCodingAdapter``). Over-scoping would oblige T-D8 to demand nineteen
        complement cases that cannot exist.
        """
        assert _row("P8").scope == ("kimi", "custom_openai", "zai_regular", "zai_coding_cc")

    def test_p5a_scope_is_the_five_adapter_delegation_family(self) -> None:
        """``AnthropicAdapter.translate_to_upstream`` is reached via four delegators.

        ``super()`` delegation at ``custom_anthropic.py:97``,
        ``minimax_token.py:135``, ``zai_anthropic.py:91``, and the explicit
        ``AnthropicAdapter.translate_to_upstream(self, …)`` at
        ``opencode.py:882`` for ``opencode_go``'s Messages-routed models add up
        to five adapters the base site reaches.
        """
        assert _row("P5a").scope == r._ANTHROPIC_FAMILY
        assert r._ANTHROPIC_FAMILY == (
            "anthropic",
            "custom_anthropic",
            "minimax_token",
            "zai_coding",
            "opencode_go",
        )

    def test_m16_excludes_the_hardcoded_native_adapters(self) -> None:
        """MessagesTranslator is skipped on the two hardcoded-native adapters.

        The /v1/messages handler (``server.py:5048``) skips
        :class:`MessagesTranslator` when ``self._active_provider.use_native_messages``
        is true. ``custom_anthropic`` and ``zai_coding`` hardcode it true;
        ``minimax_token`` is profile-driven and defaults off, so it stays in.
        Twenty-one adapters. The constant is pinned against a literal in
        addition to the row's agreement with it (the M9a posture): the
        site↔scope subset check cannot see this row — its site is a bridge
        file, not a providers file — so a swap inside the 21-key tuple would
        otherwise flip row and test together and still pass.
        """
        assert set(r._TRANSLATED_MESSAGES_ADAPTERS) == {
            "anthropic",
            "azure",
            "bedrock",
            "byteplus",
            "custom_openai",
            "fireworks",
            "google_aistudio",
            "kimi",
            "mimo",
            "minimax",
            "minimax_token",
            "novita",
            "ollama",
            "ollama_cloud",
            "openai",
            "openai_subscription",
            "openrouter",
            "opencode_go",
            "vertex",
            "zai_coding_cc",
            "zai_regular",
        }
        m16_scope = set(_row("M16").scope)
        assert r.ALL_PROVIDERS not in m16_scope
        assert "custom_anthropic" not in m16_scope
        assert "zai_coding" not in m16_scope
        assert "minimax_token" in m16_scope
        assert len(m16_scope) == 21

    def test_m9a_is_reachable_only_on_the_native_adapters(self) -> None:
        """``_convert_native_to_cc_format`` runs only behind the native flag.

        Three adapters — ``custom_anthropic``, ``minimax_token``, ``zai_coding``
        — have ``use_native_messages`` true. ``anthropic`` is *not* one:
        ``AnthropicAdapter`` inherits the base property, which returns False.
        The constant is pinned against a literal *in addition* to the row's
        agreement with it, so a future edit that changes
        ``_NATIVE_MESSAGES_ADAPTERS`` cannot flip the row and this test
        together and still pass (the M16 test's posture).
        """
        assert set(r._NATIVE_MESSAGES_ADAPTERS) == {
            "custom_anthropic",
            "minimax_token",
            "zai_coding",
        }
        assert _row("M9a").scope == r._NATIVE_MESSAGES_ADAPTERS
        assert "anthropic" not in r._NATIVE_MESSAGES_ADAPTERS

    def test_p4_excludes_the_custom_transport_subscription(self) -> None:
        """``openai_subscription``'s custom transport never reaches translate_to_upstream.

        §6.2.3 records that on ``openai_subscription`` the request path
        never executes ``translate_to_upstream``; ``P4`` is therefore
        ``openai`` only, not the inherited ``openai_subscription``.
        """
        assert _row("P4").scope == ("openai",)
