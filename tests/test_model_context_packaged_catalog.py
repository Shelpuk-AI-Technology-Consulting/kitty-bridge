"""Tests pinning the packaged model_context_overrides.json catalog.

Unlike ``test_model_context.py`` (which patches the overrides file with
synthetic data), these tests deliberately read the *real* packaged catalog
and metadata table. They exist so that drift between the shipped catalog and
the verified upstream context windows of the models we run is caught at CI
time.

Verified sources (2026-08, via Kindly Web Search):

- ``qwen3.8-max``: OpenRouter ``qwen/qwen3.8-max`` ("1,000,000-token context
  window"), Alibaba Cloud Model Studio pricing ("0<Token≤1M").
- ``MiniMax-M3``: MiniMax official blog ("1M context"), OpenRouter
  ("1,048,576-token context window").
- ``glm-5.3``: z.ai GLM-5.3 blog ("1M-token context window"), OpenRouter
  ``z-ai/glm-5.3`` ("1,048,576 token context window").
- ``glm-5.3-flash``: Z.AI developer docs
  (https://docs.z.ai/guides/vlm/glm-5.3-flash) — "Context Length: 1M", and
  "Text parameters are consistent with GLM-5.3, with support for a 1M-token
  context window". Absent from model_metadata.json when pinned, so without
  the entry it fell back to DEFAULT_CONTEXT_TOKENS (200k) — a five-fold
  under-estimate; the table has since gained ``z-ai/glm-5.3-flash``
  (1,048,576), and the pin is what keeps that window stable across the
  weekly refresh.
- ``glm-5.2``: OpenRouter ``z-ai/glm-5.2`` = 1,048,576.
- ``deepseek-v4-flash``: OpenRouter ``deepseek/deepseek-v4-flash`` FAQ
  ("1,048,576 token context window") for the canonical API name.
- ``MiniMax-M3.1-Flash`` (verified 2026-10-21): MiniMax API overview
  ("1,000,000-token context window", input + output combined) and the
  platform's Anthropic-API compatibility page (the endpoint supports
  ``MiniMax-M3.1-Flash`` and ``MiniMax-M3``).
- ``minimax-m3.1-flash:free`` (verified 2026-10-21): OpenRouter
  ``minimax/minimax-m3.1-flash:free`` ("1,000,000 token context window");
  no unsuffixed paid listing exists on OpenRouter. The key is
  OpenRouter-dialect (not the cloud-native ``MiniMax-M3.1-Flash``): a bare
  profile spelling exact-matches it, and a vendor-prefixed query reaches it
  through the key-as-suffix rule — the first-segment strip retry is never
  needed.
- ``MiniMax-M4`` (verified 2026-12-09; value set by the project owner):
  MiniMax API docs' model table ("1,000,000"), matching the owner's 1M;
  OpenRouter ``minimax/minimax-m4`` ("1,000,000 token context window", so
  the OpenRouter dialect the suffix rule maps onto this key agrees);
  Alibaba Cloud Model Studio lists 1,048,576. Pinned at MiniMax's own
  1,000,000, the lower figure, as for ``MiniMax-M3.1-Flash`` (D2). Absent
  from model_metadata.json, so without the pin it fell back to
  DEFAULT_CONTEXT_TOKENS (200k). Profiles reach it as ``custom_anthropic``
  pointed at ``https://api.minimax.io/anthropic``, or as ``minimax_token``;
  a plain ``anthropic`` profile cannot, because that adapter does not read
  ``provider_config["base_url"]`` (SYSTEM_DESIGN.md §10.1).
- ``deepseek-flash`` (verified 2026-12-14; value set by the project owner):
  DeepSeek's Anthropic API guide names ``deepseek-flash`` as a model id on
  ``https://api.deepseek.com/anthropic`` (``claude-sonnet``/``claude-haiku``
  names map to it); Tencent Cloud TokenHub lists it with a 1M window and a
  Fireworks router listing gives 1,000,000. The packaged metadata carries a
  third figure: OpenRouter's alias ``~deepseek/deepseek-flash-latest`` at
  1,048,576, which that alias spelling keeps resolving. Pinned at 1,000,000,
  the owner's 1M and the lower figure, as for ``MiniMax-M4`` (D2). The key
  is DeepSeek's own lowercase id; ``DeepSeek-Flash`` reaches it because
  lookups are case-insensitive. Absent from model_metadata.json under
  that name (OpenRouter has only ``~deepseek/deepseek-flash-latest``), so
  without the pin it fell back to DEFAULT_CONTEXT_TOKENS (200k). Profiles
  reach it as ``custom_anthropic`` pointed at DeepSeek's Anthropic endpoint,
  or as ``custom_openai`` pointed at its Chat Completions endpoint, where
  DeepSeek's Models & Pricing page names the same id. The Anthropic endpoint's
  ``claude-sonnet``/``claude-haiku`` aliases do not get the pin and still
  resolve the 200k default: the catalog is provider-agnostic, so pinning them
  would give every real Anthropic profile of those names a wrong 1M window.
  ``deepseek-pro`` is not a DeepSeek API id (its pro model is
  ``deepseek-v4-pro``, which resolves 1,048,576 through the metadata table);
  the spelling exists only as OpenRouter's ``~deepseek/deepseek-pro-latest``
  alias and is not pinned.
- ``gpt-6.2-sol`` (verified 2026-12-15): third-party listings of OpenRouter's
  ``openai/gpt-6.2-sol`` (pi.dev, Maxim's Bifrost model library, TypingMind)
  give a 1,050,000-token window, the figure the metadata table already holds
  for its siblings ``openai/gpt-6-sol`` and ``openai/gpt-6.1-sol``. Absent
  from model_metadata.json when pinned, so an ``openai_subscription`` profile
  naming it fell back to DEFAULT_CONTEXT_TOKENS (200k). The pin keeps the
  window stable once the weekly metadata refresh picks the model up.
- ``gpt-6.2-astra`` (verified 2026-12-15): OpenAI's own model page
  (developers.openai.com, "GPT-6.2 Astra") gives a 1,050,000-token context
  window, the figure the metadata table holds for ``openai/gpt-6-astra``.
  Pinned with ``gpt-6.2-sol`` because the same Codex client gate (>= 0.166.0)
  opened both, and it is just as absent from model_metadata.json.
- ``gpt-6.2-sol-pro`` and ``gpt-6.2-astra-pro`` (pinned 2026-12-15 from the
  family pattern, not a per-id listing): every GPT-6 ``-pro`` row in
  model_metadata.json (``openai/gpt-6-sol-pro``, ``openai/gpt-6.1-sol-pro``,
  ``openai/gpt-6-astra-pro``, ``openai/gpt-6-luna-pro``) holds 1,050,000, the
  same as its base id, and the README documents a ``-pro`` variant per tier on
  Pro subscriptions. No source lists ``gpt-6.2-sol-pro`` yet; the one listing
  found for GPT-6.2 Astra Pro gives 1.1M. Per SYSTEM_DESIGN §17.3 D5 (the
  recorded exception to D2), the pin takes the family's figure, the lower one:
  if a ``-pro`` window turns out larger, the cost is compacting a little
  early, while without the pin it is compacting at 200k.
- Figures that are deliberately not pins (SYSTEM_DESIGN §17.3 D6, D7), both
  verified 2026-12-27: the ChatGPT-subscription windows are the
  ``context_window`` values in openai/codex
  ``codex-rs/models-manager/models.json``; the Claude 1M list is from Claude
  Code's "Extended context" documentation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# L2: the subject of this file is an artifact outside `src/kitty` Python code,
# or a structural scan of source text -- two things edited separately that must
# agree. It gates pull requests exactly as before, in the `l1 or l2` job; the
# marker records which half of that expression it answers to, and keeps a
# source-text scan out of the L1 set that mutation testing will judge.
pytestmark = pytest.mark.l2

EXPECTED_CATALOG: dict[str, int] = {
    "qwen3.8-max": 1_000_000,
    "MiniMax-M3": 1_048_576,
    "MiniMax-M3.1-Flash": 1_000_000,
    "minimax-m3.1-flash:free": 1_000_000,
    "MiniMax-M4": 1_000_000,
    "glm-5.3": 1_048_576,
    "glm-5.3-flash": 1_048_576,
    "glm-5.2": 1_048_576,
    "deepseek-v4-flash": 1_048_576,
    "deepseek-flash": 1_000_000,
    "gpt-6.2-sol": 1_050_000,
    "gpt-6.2-astra": 1_050_000,
    "gpt-6.2-sol-pro": 1_050_000,
    "gpt-6.2-astra-pro": 1_050_000,
}

# The catalog is provider-agnostic: every cloud-native key resolves under any
# provider name (provider is log-only). Most entries are the cloud-native
# name shared across Qwen Cloud, MiniMax Coding Plan, Z.AI coding plan,
# DeepSeek cloud, and custom Anthropic-compatible endpoints; the OpenRouter
# entry (``minimax-m3.1-flash:free``) is OpenRouter-dialect and only
# OpenRouter actually serves it, but it still resolves under any provider
# via exact match.
#
# Rows split into registered provider types (``_PROVIDER_TYPES`` in
# ``profiles/schema.py``: ``zai_coding``, ``minimax_token``,
# ``custom_anthropic``) and descriptive service names (``qwen_cloud``,
# ``minimax_coding_plan``, ``deepseek`` — these name the service a profile
# would talk to, not a type kitty registers). The service rows are
# historical and kept as-is: they are free of the assertion because the
# provider argument reaches only log records, so every row resolves alike.
PROVIDER_VARIANTS = (
    "qwen_cloud",
    "minimax_coding_plan",
    "minimax_token",
    "zai_coding",
    "deepseek",
    "custom_anthropic",
)


@pytest.fixture(autouse=True)
def _isolate_module_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Clear the module-level lru_caches and isolate the remote cache path.

    The tests read the real packaged catalog and metadata files, so those
    paths are not patched. The remote-synced cache path is pointed at a
    nonexistent tmp path so a real synced cache on this machine cannot leak
    into the packaged-catalog assertions.
    """
    import kitty.providers.model_context as mc

    monkeypatch.setattr(
        mc,
        "REMOTE_OVERRIDES_CACHE_PATH",
        tmp_path / "remote-cache" / "model_context_overrides.json",
    )
    mc._load_metadata.cache_clear()
    mc._load_overrides.cache_clear()
    yield
    mc._load_metadata.cache_clear()
    mc._load_overrides.cache_clear()


class TestPackagedCatalogEntries:
    """Every pinned model resolves to its verified window for any provider."""

    @pytest.mark.parametrize("provider", PROVIDER_VARIANTS)
    @pytest.mark.parametrize("model,expected", sorted(EXPECTED_CATALOG.items()))
    def test_model_resolves_to_verified_window(self, provider, model, expected):
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens(provider, model, None) == expected


class TestShippedCatalogMatchesExpectations:
    """The shipped overrides file is exactly the reviewed pin set, both ways.

    The resolution tests prove pin→file (each expected value resolves from the
    shipped catalog) but nothing held the reverse: a row dropped from the
    shipped file goes unnoticed as soon as the metadata table can satisfy the
    lookup — the exact D3 undo this file exists to prevent — and an
    unreviewed extra row is caught by nothing at all. Full dict equality
    closes both directions in one assertion.
    """

    def test_shipped_file_equals_the_reviewed_catalog(self):
        import json

        from kitty.providers.model_context import _OVERRIDES_PATH

        shipped = json.loads(_OVERRIDES_PATH.read_text(encoding="utf-8"))
        assert shipped == EXPECTED_CATALOG


class TestPackagedCatalogSuffixSpelling:
    """Vendor-prefixed spellings resolve via the suffix rule to the same value."""

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("qwen/qwen3.8-max", 1_000_000),
            ("minimax/MiniMax-M3", 1_048_576),
            ("minimax/MiniMax-M3.1-Flash", 1_000_000),
            ("minimax/minimax-m3.1-flash", 1_000_000),
            ("minimax/minimax-m3.1-flash:free", 1_000_000),
            ("minimax/MiniMax-M4", 1_000_000),
            ("z-ai/glm-5.3", 1_048_576),
            ("z-ai/glm-5.3-flash", 1_048_576),
            ("z-ai/glm-5.2", 1_048_576),
            ("deepseek/deepseek-v4-flash", 1_048_576),
            ("deepseek/DeepSeek-Flash", 1_000_000),
            ("openai/gpt-6.2-sol", 1_050_000),
            ("openai/gpt-6.2-astra", 1_050_000),
            ("openai/gpt-6.2-sol-pro", 1_050_000),
            ("openai/gpt-6.2-astra-pro", 1_050_000),
        ],
    )
    def test_vendor_prefixed_model_matches_catalog(self, model, expected):
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens("openrouter", model, None) == expected


_MINIMAX_ANTHROPIC_ENDPOINT = "https://api.minimax.io/anthropic"


class TestMiniMaxM4Profiles:
    """MiniMax-M4 gets its 1M window however the profile reaches MiniMax.

    The rows mirror the profile shapes that reach the model through MiniMax's
    Anthropic-compatible endpoint: ``minimax_token`` and a
    ``custom_anthropic`` profile pointed at it. The regular ``minimax``
    provider talks to MiniMax's Chat Completions endpoint, which is not shown
    to serve M4, so it is not a row; nor is a plain ``anthropic`` profile:
    that adapter ignores ``provider_config["base_url"]`` and always talks to
    api.anthropic.com (SYSTEM_DESIGN.md §10.1). The lookup goes through a
    validated :class:`Profile`, so a profile shape the schema rejects fails
    here rather than in the field.
    """

    @pytest.mark.parametrize(
        ("provider", "provider_config"),
        [
            ("minimax_token", {}),
            ("custom_anthropic", {"base_url": _MINIMAX_ANTHROPIC_ENDPOINT}),
        ],
    )
    def test_profile_resolves_one_million_tokens(self, provider, provider_config):
        """Resolve the pin through a validated ``Profile`` rather than a bare lookup."""
        import uuid

        from kitty.profiles.schema import Profile
        from kitty.providers.model_context import get_model_context_tokens

        profile = Profile(
            name="minimax-m4",
            provider=provider,
            model="MiniMax-M4",
            auth_ref=str(uuid.uuid4()),
            provider_config=provider_config,
        )

        assert get_model_context_tokens(profile.provider, profile.model, profile.provider_config) == 1_000_000

    def test_balancing_pool_of_minimax_m4_members_keeps_one_million(self):
        """A pool made only of M4 members is not dragged down to the default."""
        from kitty.providers.model_context import get_balancing_min_context_tokens

        backends = [
            ("custom_anthropic", "MiniMax-M4", {"base_url": _MINIMAX_ANTHROPIC_ENDPOINT}),
            ("minimax_token", "MiniMax-M4", {}),
        ]
        assert get_balancing_min_context_tokens(backends) == 1_000_000


_DEEPSEEK_ANTHROPIC_ENDPOINT = "https://api.deepseek.com/anthropic"
_DEEPSEEK_OPENAI_ENDPOINT = "https://api.deepseek.com/v1"


class TestDeepSeekFlashProfiles:
    """DeepSeek-Flash gets its 1M window on either of DeepSeek's endpoints.

    The rows are the two shapes that reach the model: ``custom_anthropic``
    pointed at DeepSeek's Anthropic-compatible endpoint (the shape the project
    owner runs) and ``custom_openai`` pointed at its Chat Completions endpoint,
    the DeepSeek setup the README documents; DeepSeek's Models & Pricing page
    names ``deepseek-flash`` as the model id there too. Both the owner's
    ``DeepSeek-Flash`` spelling and DeepSeek's own lowercase id are rows. The
    lookup goes through a validated :class:`Profile`, so a shape the schema
    rejects fails here.
    """

    @pytest.mark.parametrize("model", ["DeepSeek-Flash", "deepseek-flash"])
    @pytest.mark.parametrize(
        ("provider", "base_url"),
        [
            ("custom_anthropic", _DEEPSEEK_ANTHROPIC_ENDPOINT),
            ("custom_openai", _DEEPSEEK_OPENAI_ENDPOINT),
        ],
    )
    def test_profile_resolves_one_million_tokens(self, provider, base_url, model):
        """Resolve the pin through a validated ``Profile`` rather than a bare lookup."""
        import uuid

        from kitty.profiles.schema import Profile
        from kitty.providers.model_context import get_model_context_tokens

        profile = Profile(
            name="deepseek-flash",
            provider=provider,
            model=model,
            auth_ref=str(uuid.uuid4()),
            provider_config={"base_url": base_url},
        )

        assert get_model_context_tokens(profile.provider, profile.model, profile.provider_config) == 1_000_000

    def test_balancing_pool_of_one_million_members_keeps_one_million(self):
        """A pool of DeepSeek-Flash and MiniMax-M4 members is not dragged down to the default."""
        from kitty.providers.model_context import get_balancing_min_context_tokens

        backends = [
            ("custom_anthropic", "DeepSeek-Flash", {"base_url": _DEEPSEEK_ANTHROPIC_ENDPOINT}),
            ("custom_anthropic", "MiniMax-M4", {"base_url": _MINIMAX_ANTHROPIC_ENDPOINT}),
        ]
        assert get_balancing_min_context_tokens(backends) == 1_000_000


class TestChatGptSubscriptionWindows:
    """A ChatGPT subscription resolves Codex's window, not the paid API's (KBR-330)."""

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("gpt-6.3-astra", 272_000),
            ("gpt-6.2-sol", 500_000),
            ("gpt-6.2-astra", 272_000),
            ("gpt-6.1-sol", 500_000),
            ("gpt-6.1-terra", 500_000),
            ("gpt-6-astra", 272_000),
            ("gpt-6-sol", 272_000),
            ("gpt-6-luna", 272_000),
            ("gpt-5.6-sol", 272_000),
            ("gpt-5.6-terra", 272_000),
            ("gpt-5.6-luna", 272_000),
            ("gpt-5.5", 272_000),
            ("gpt-6.2-sol-pro", 500_000),
            ("openai/gpt-6.2-sol", 500_000),
            ("GPT-6.2-Sol-Pro", 500_000),
        ],
    )
    def test_openai_subscription_resolves_the_codex_window(self, model, expected):
        """Resolve each listed id, its ``-pro`` variant and its spellings."""
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens("openai_subscription", model, {}) == expected

    def test_the_api_route_keeps_the_api_window(self):
        """The same id behind an API key is unaffected."""
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens("openai", "gpt-6.2-sol", {}) == 1_050_000

    def test_a_higher_profile_setting_cannot_raise_the_subscription_window(self):
        """A ``context_window`` above what the service allows is ignored."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 900_000}

        assert get_model_context_tokens("openai_subscription", "gpt-6.2-sol", config) == 500_000

    def test_a_lower_profile_setting_is_honoured(self):
        """A user can always compact earlier."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 200_000}

        assert get_model_context_tokens("openai_subscription", "gpt-6.2-sol", config) == 200_000

    def test_an_unlisted_model_never_takes_an_api_sized_window(self):
        """A model Codex does not list is capped at Codex's common window."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 1_050_000}

        assert get_model_context_tokens("openai_subscription", "gpt-6-sol-mini", config) == 272_000

    @pytest.mark.parametrize("model,ceiling", [("gpt-6.2-sol", 500_000), ("gpt-6-sol-mini", 272_000)])
    def test_an_ignored_setting_is_logged(self, model, ceiling, caplog):
        """A too-high ``context_window`` leaves a trace for listed and unlisted ids."""
        from kitty.providers import model_context

        model_context._log_shadowed_subscription_window.cache_clear()
        with caplog.at_level("INFO", logger=model_context.__name__):
            model_context.get_model_context_tokens("openai_subscription", model, {"context_window": 900_000})

        assert f"{model} on a ChatGPT subscription to {ceiling} tokens" in caplog.text

    def test_an_invalid_setting_is_warned_about(self, caplog):
        """A listed model still reports a ``context_window`` that is not a number."""
        from kitty.providers.model_context import get_model_context_tokens

        with caplog.at_level("WARNING", logger="kitty.providers.model_context"):
            window = get_model_context_tokens("openai_subscription", "gpt-6.2-sol", {"context_window": "lots"})

        assert window == 500_000
        assert "Invalid provider_config context_window" in caplog.text

    def test_a_lower_setting_beats_a_pin_on_an_unlisted_model(self):
        """A pin synced after this release must not remove the user's remedy."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 100_000}

        assert get_model_context_tokens("openai_subscription", "MiniMax-M4", config) == 100_000

    def test_an_unlisted_subscription_model_resolves_as_before(self):
        """An id Codex does not list still honours the profile setting."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 123_000}

        assert get_model_context_tokens("openai_subscription", "my-private-model", config) == 123_000

    def test_a_balancing_pool_is_capped_by_the_subscription_member(self):
        """The pool budget takes the subscription member's smaller window."""
        from kitty.providers.model_context import get_balancing_min_context_tokens

        backends = [("openai", "gpt-6.2-sol", {}), ("openai_subscription", "gpt-6.2-sol", {})]

        assert get_balancing_min_context_tokens(backends) == 500_000

    def test_the_wizard_default_has_a_listed_window(self):
        """A new default must arrive with its subscription window."""
        from kitty.profiles.schema import SUBSCRIPTION_DEFAULT_MODELS
        from kitty.providers.model_context import get_model_context_tokens

        default = SUBSCRIPTION_DEFAULT_MODELS["openai_subscription"]

        assert get_model_context_tokens("openai_subscription", default, {}) == 500_000


class TestClaudeWindows:
    """Current Claude ids in Anthropic's dash spelling resolve 1M (KBR-330)."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-fable-5",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-sonnet-5",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
            "claude-haiku-5-5",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "anthropic/claude-sonnet-5-6",
        ],
    )
    def test_a_one_million_model_resolves(self, model):
        """Resolve the id a real Anthropic profile carries."""
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens("anthropic", model, {}) == 1_000_000

    def test_a_profile_setting_still_wins(self):
        """A gateway capped below 1M stays protected by ``context_window``."""
        from kitty.providers.model_context import get_model_context_tokens

        config = {"context_window": 200_000}

        assert get_model_context_tokens("custom_anthropic", "claude-sonnet-5-6", config) == 200_000

    @pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-opus-4-6"])
    def test_models_needing_the_long_context_variant_are_not_raised(self, model):
        """4.6 reaches 1M only through ``[1m]``, so the bare id keeps the default."""
        from kitty.providers.model_context import get_model_context_tokens

        assert get_model_context_tokens("anthropic", model, {}) == 200_000


class TestPackagedCatalogPriority:
    """The packaged catalog outranks provider_config and the default.

    ``qwen3.8-max``, the two MiniMax M3.1 Flash entries, ``MiniMax-M4``,
    ``deepseek-flash`` and the four GPT-6.2 ids have no metadata counterpart, so
    for those rows the shipped catalog alone already distinguishes
    catalog-over-metadata: without the pins their spellings resolve the 200k
    default, since the metadata table cannot answer them at all. The other
    pinned rows still coincide with their metadata value, so precedence for a
    coincident row stays pinned with synthetic data
    in ``test_model_context.py``
    (``TestLocalOverrides.test_override_beats_metadata_exact_and_suffix``).
    """

    @pytest.mark.parametrize("model,expected", sorted(EXPECTED_CATALOG.items()))
    def test_catalog_beats_provider_config(self, model, expected):
        from kitty.providers.model_context import get_model_context_tokens

        result = get_model_context_tokens(
            provider="qwen_cloud",
            model=model,
            provider_config={"context_window": 12345},
        )
        assert result == expected

    def test_unknown_model_still_falls_back_to_default(self):
        from kitty.providers.model_context import DEFAULT_CONTEXT_TOKENS, get_model_context_tokens

        result = get_model_context_tokens("openai", "totally-unknown-model-xyz", None)
        assert result == DEFAULT_CONTEXT_TOKENS


def _metadata_window(catalog_id: str) -> int:
    """Return the packaged metadata table's context length for an exact id.

    Expectations are read from the catalog rather than hardcoded: the table is
    regenerated from OpenRouter, so a pinned literal would turn a routine
    refresh into a failure that reads as "the KBR-151 fix broke".

    Args:
        catalog_id: An exact, lowercase id in ``model_metadata.json``.

    Returns:
        The context length in tokens.
    """
    import json

    from kitty.providers.model_context import _METADATA_PATH

    models = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    return next(m["context_length"] for m in models if m["id"].lower() == catalog_id)


class TestProviderPrefixedProfileModels:
    """KBR-151: a profile model carrying a provider prefix resolves normally.

    ``OpenCodeGoAdapter`` and ``AzureOpenAIAdapter`` both define
    ``normalize_model_name`` precisely because users write their models that
    way, and OpenCode Go's own documentation names its models with the prefix.
    Before the fix these fell through to ``DEFAULT_CONTEXT_TOKENS``: on Azure
    that is 200,000 assumed against 128,000 real, so the bridge does not
    compact when it should and the upstream rejects the oversized request.
    """

    @pytest.mark.parametrize(
        ("provider", "prefixed", "bare"),
        [
            ("opencode_go", "opencode/minimax-m2.5", "minimax-m2.5"),
            ("opencode_go", "opencode/glm-5", "glm-5"),
            ("azure", "azure/gpt-4o", "gpt-4o"),
            ("azure", "Azure/GPT-4o", "gpt-4o"),
        ],
    )
    def test_prefixed_and_bare_resolve_alike(self, provider, prefixed, bare):
        from kitty.providers.model_context import DEFAULT_CONTEXT_TOKENS, get_model_context_tokens

        resolved = get_model_context_tokens(provider, prefixed, None)
        assert resolved == get_model_context_tokens(provider, bare, None)
        # Equality alone would pass with both sides sitting on the default,
        # which is the bug. The point is that a real window was found.
        assert resolved != DEFAULT_CONTEXT_TOKENS

    def test_balancing_minimum_sees_the_real_azure_window(self):
        """The pool's budget is its smallest member's, prefix or not.

        ``get_balancing_min_context_tokens`` takes a ``min()``, so a member
        that silently resolved the 200,000 default hid the Azure member's real
        128,000 and let the whole pool over-send.
        """
        from kitty.providers.model_context import (
            DEFAULT_CONTEXT_TOKENS,
            get_balancing_min_context_tokens,
            get_model_context_tokens,
        )

        backends = [
            ("azure", "azure/gpt-4o", None),
            ("opencode_go", "opencode/minimax-m2.5", None),
        ]
        # Pin each member's own window before the min: an expected value read
        # from the same catalog cannot see a member fall back to the default
        # when a smaller sibling sets the min, and which member is smallest can
        # flip at any refresh (2026-12: MiniMax M2.5 fell below GPT-4o).
        resolved = [get_model_context_tokens(provider, model, config) for provider, model, config in backends]
        assert resolved == [_metadata_window("openai/gpt-4o"), _metadata_window("minimax/minimax-m2.5")]
        assert get_balancing_min_context_tokens(backends) == min(resolved)
        assert max(resolved) < DEFAULT_CONTEXT_TOKENS


class TestNormalizeModelNameIsNotTheRightTransform:
    """KBR-151 rejected routing this lookup through ``normalize_model_name``.

    That method translates a model name into the **provider's** dialect; the
    catalogs are keyed in OpenRouter's. Measured over all 23 providers, doing
    so would have fixed 5,336 lookups and broken 754 — 395 on ``anthropic``,
    whose ``normalize_model_name`` replaces dots with hyphens, and 359 on
    ``vertex``, whose version prepends ``google/``.

    These two tests pin the windows that change would have destroyed, so it
    cannot be reintroduced silently.
    """

    def test_dotted_anthropic_model_keeps_its_window(self):
        """``claude-sonnet-4-5`` is absent from the catalog; the dotted id is not."""
        from kitty.providers.model_context import DEFAULT_CONTEXT_TOKENS, get_model_context_tokens

        resolved = get_model_context_tokens("anthropic", "claude-sonnet-4.5", None)
        assert resolved == _metadata_window("anthropic/claude-sonnet-4.5")
        assert resolved != DEFAULT_CONTEXT_TOKENS

    def test_bare_vertex_model_keeps_its_window(self):
        """Prepending ``google/`` would miss the exact id and the suffix rule."""
        from kitty.providers.model_context import DEFAULT_CONTEXT_TOKENS, get_model_context_tokens

        # ``gemini-2.5-pro`` until the 2026-12 refresh dropped it from the table.
        resolved = get_model_context_tokens("vertex", "gemini-3.5-flash", None)
        assert resolved == _metadata_window("google/gemini-3.5-flash")
        assert resolved != DEFAULT_CONTEXT_TOKENS


class TestCatalogTailsAreUnique:
    """Tail-uniqueness is what makes the KBR-151 matcher unambiguous.

    Two keys sharing a final segment both match one query, so every lookup for
    that name would go ambiguous and fall to the default. The metadata table is
    regenerated from OpenRouter, so a collision would arrive through a data
    refresh with nothing else red.
    """

    def test_no_two_metadata_ids_share_a_final_segment(self):
        import json

        from kitty.providers.model_context import _METADATA_PATH, _colliding_keys

        models = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
        ids = [m["id"].lower() for m in models if isinstance(m, dict) and "id" in m]
        assert _colliding_keys(ids) == [], (
            "two catalog ids share a final segment; every lookup for that model name "
            "will now resolve DEFAULT_CONTEXT_TOKENS"
        )

    def test_no_two_override_keys_share_a_final_segment(self):
        import json

        from kitty.providers.model_context import _OVERRIDES_PATH, _colliding_keys

        keys = [k.lower() for k in json.loads(_OVERRIDES_PATH.read_text(encoding="utf-8"))]
        assert _colliding_keys(keys) == []
