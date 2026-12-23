"""Tests for the anthropic_subscription eligibility gate.

Verifies that ``require_launcher_eligible_profile`` and
``filter_launcher_eligible_profiles`` correctly allow bridge mode (and the Claude
Code launcher) while blocking other launchers, and that the ``anthropic_subscription``
provider type is accepted by the ``Profile`` schema.
"""

from __future__ import annotations

import uuid

import pytest

from kitty.profiles.eligibility import ProfileEligibilityError, filter_launcher_eligible_profiles, require_launcher_eligible_profile
from kitty.profiles.schema import Profile


def _sub_profile(name: str = "my-claude-sub") -> Profile:
    """Return a minimal anthropic_subscription Profile."""
    return Profile(
        name=name,
        provider="anthropic_subscription",
        model="claude-sonnet-4-6",
        auth_ref=str(uuid.uuid4()),
    )


def _regular_profile(name: str = "regular") -> Profile:
    """Return a minimal anthropic Profile."""
    return Profile(
        name=name,
        provider="anthropic",
        model="claude-opus-4-5",
        auth_ref=str(uuid.uuid4()),
    )


class TestRequireLauncherEligibleProfile:
    """Unit tests for ``require_launcher_eligible_profile``."""

    def test_bridge_mode_does_not_raise_for_anthropic_subscription(self) -> None:
        """Bridge mode (launcher_name=None) must not reject an anthropic_subscription profile.

        ``None`` is the convention for "no launcher / generic bridge mode".
        The fix for the bug: this previously raised ProfileEligibilityError.
        """
        profile = _sub_profile()
        require_launcher_eligible_profile(profile, None)  # must not raise

    def test_claude_launcher_does_not_raise_for_subscription(self) -> None:
        """Claude Code launcher must be allowed for anthropic_subscription profiles."""
        profile = _sub_profile()
        require_launcher_eligible_profile(profile, "claude")  # must not raise

    @pytest.mark.parametrize("launcher", ["codex", "gemini", "kilo"])
    def test_non_claude_launcher_raises_for_subscription(self, launcher: str) -> None:
        """Non-Claude launchers must be rejected for anthropic_subscription profiles."""
        profile = _sub_profile()
        with pytest.raises(ProfileEligibilityError):
            require_launcher_eligible_profile(profile, launcher)

    @pytest.mark.parametrize("launcher", ["codex", "gemini", "kilo"])
    def test_non_claude_launcher_error_mentions_launcher_name(self, launcher: str) -> None:
        """The error message must name the specific launcher that is incompatible."""
        profile = _sub_profile()
        with pytest.raises(ProfileEligibilityError, match=launcher):
            require_launcher_eligible_profile(profile, launcher)

    def test_non_subscription_profiles_still_pass_in_bridge_mode(self) -> None:
        """Guard must remain transparent for ordinary (non-subscription) profiles."""
        profile = _regular_profile()
        require_launcher_eligible_profile(profile, None)  # must not raise

    def test_non_subscription_profiles_pass_for_any_launcher(self) -> None:
        """Non-subscription profiles must not be blocked by any launcher name."""
        profile = _regular_profile()
        for launcher in [None, "claude", "codex", "gemini", "kilo"]:
            require_launcher_eligible_profile(profile, launcher)  # must not raise


class TestFilterLauncherEligibleProfiles:
    """Unit tests for ``filter_launcher_eligible_profiles``."""

    def test_filter_includes_subscription_in_bridge_mode(self) -> None:
        """Subscription profiles must be included when launcher_name is None (bridge mode)."""
        sub = _sub_profile()
        result = filter_launcher_eligible_profiles([sub], None)
        assert result == [sub]

    def test_filter_includes_subscription_for_claude_launcher(self) -> None:
        """Subscription profiles must be included for the Claude Code launcher."""
        sub = _sub_profile()
        result = filter_launcher_eligible_profiles([sub], "claude")
        assert result == [sub]

    def test_filter_excludes_subscription_homogeneous(self) -> None:
        """Subscription profiles must be excluded for non-Claude launchers."""
        sub = _sub_profile()
        result = filter_launcher_eligible_profiles([sub], "codex")
        assert result == []

    def test_filter_excludes_subscription_mixed_list(self) -> None:
        """Only subscription profiles are removed; non-subscription profiles are kept."""
        sub = _sub_profile()
        regular = _regular_profile()
        result = filter_launcher_eligible_profiles([sub, regular], "codex")
        assert result == [regular]

    def test_filter_preserves_order(self) -> None:
        """Filter must preserve the original order of eligible profiles."""
        a = _regular_profile("alpha")
        b = _regular_profile("beta")
        sub = _sub_profile()
        result = filter_launcher_eligible_profiles([a, sub, b], "codex")
        assert result == [a, b]


class TestProfileSchemaAcceptsSubscriptionProvider:
    """Profile schema must accept anthropic_subscription as a valid provider type."""

    def test_profile_accepts_anthropic_subscription_provider(self) -> None:
        """Profile construction must succeed with provider='anthropic_subscription'."""
        profile = _sub_profile()
        assert profile.provider == "anthropic_subscription"
