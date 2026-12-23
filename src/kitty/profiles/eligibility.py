"""Launcher-specific profile eligibility rules.

Governs which profiles are compatible with which launcher (or bridge mode).
Lives in ``kitty.profiles`` so the CLI can apply the gate before any launcher
or bridge code runs.
"""

from __future__ import annotations

from collections.abc import Sequence

from kitty.profiles.schema import Profile

__all__ = [
    "ProfileEligibilityError",
    "filter_launcher_eligible_profiles",
    "require_launcher_eligible_profile",
]

_SUBSCRIPTION_PROVIDER = "anthropic_subscription"
_CLAUDE_LAUNCHER = "claude"


class ProfileEligibilityError(ValueError):
    """Signal that a profile is incompatible with the selected launcher."""


def require_launcher_eligible_profile(profile: Profile, launcher_name: str | None) -> None:
    """Reject a profile incompatible with the selected launcher.

    ``anthropic_subscription`` profiles are allowed for the Claude Code
    launcher (``"claude"``) and for bridge mode (``None``).  Any other
    launcher cannot construct an Anthropic subscription request.

    Args:
        profile: The profile selected for launch or bridge mode.
        launcher_name: Launcher adapter name, or ``None`` for bridge mode.

    Raises:
        ProfileEligibilityError: When a subscription profile is used with a
            launcher that cannot handle it.
    """
    # Bridge mode (None) and Claude Code ("claude") are both valid relay paths
    # for anthropic_subscription. Other launchers cannot form the request.
    if profile.provider == _SUBSCRIPTION_PROVIDER and launcher_name not in (_CLAUDE_LAUNCHER, None):
        raise ProfileEligibilityError(
            f"Profile {profile.name!r} uses an Anthropic Claude.ai subscription "
            f"and is not compatible with the {launcher_name!r} launcher"
        )


def filter_launcher_eligible_profiles(profiles: Sequence[Profile], launcher_name: str | None) -> list[Profile]:
    """Return the subset of profiles eligible for the selected launcher.

    Args:
        profiles: Ordered profile list (e.g. members of a balancing profile).
        launcher_name: Launcher adapter name, or ``None`` for bridge mode.

    Returns:
        Ordered eligible profiles. Subscription profiles are excluded when the
        launcher is neither Claude Code nor bridge mode.
    """
    # Bridge mode and Claude Code both support subscription profiles.
    if launcher_name in (_CLAUDE_LAUNCHER, None):
        return list(profiles)
    return [p for p in profiles if p.provider != _SUBSCRIPTION_PROVIDER]
