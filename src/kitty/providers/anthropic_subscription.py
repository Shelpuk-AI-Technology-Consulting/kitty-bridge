"""Anthropic subscription provider adapter — native Messages API passthrough.

For users with a Claude.ai Pro/Max subscription who have an Anthropic API key
issued by their subscription plan.  Uses ``use_native_messages = True`` so the
bridge forwards the Messages API body unchanged instead of rebuilding it from a
Chat Completions intermediate.
"""

from __future__ import annotations

from kitty.providers.anthropic import AnthropicAdapter

__all__ = ["AnthropicSubscriptionAdapter"]


class AnthropicSubscriptionAdapter(AnthropicAdapter):
    """Anthropic subscription relay adapter.

    Extends :class:`~kitty.providers.anthropic.AnthropicAdapter` to declare
    native-messages passthrough.  When Claude Code sends a native Anthropic
    Messages API request to the local bridge, this adapter strips internal
    bridge metadata and forwards the body unchanged, using the stored API key
    for ``x-api-key`` authentication upstream.

    For non-native bodies (e.g. Chat Completions format from a non-Anthropic
    client), the parent class translation is used as a fallback.
    """

    @property
    def provider_type(self) -> str:
        """Return the subscription provider identifier.

        Returns:
            The ``"anthropic_subscription"`` type string.
        """
        return "anthropic_subscription"

    @property
    def use_native_messages(self) -> bool:
        """Declare that this provider accepts Anthropic Messages API bodies directly.

        Returns:
            Always ``True`` — the bridge skips CC→Messages translation on the
            ``/v1/messages`` path.
        """
        return True

    def translate_to_upstream(self, cc_request: dict) -> dict:
        """Forward a native Messages body after stripping internal keys.

        When the bridge has set ``_native_messages_request``, the body was
        already formed as an Anthropic Messages API request by Claude Code.
        Only bridge-injected internal keys are stripped; the body is otherwise
        forwarded as received.

        When ``_native_messages_request`` is not set (non-native path), the
        parent's Chat Completions → Messages translation is used.

        Args:
            cc_request: The request payload, with the ``_native_messages_request``
                flag set when the bridge received a native Messages API body.

        Returns:
            The upstream-ready Anthropic Messages body.
        """
        if cc_request.get("_native_messages_request"):
            # Strip top-level internal metadata keys.
            result = {k: v for k, v in cc_request.items() if k not in self._INTERNAL_KEYS}
            # Strip per-message internal keys injected by the bridge.
            if "messages" in result:
                result["messages"] = self._strip_internal_message_keys(result["messages"])
            return result
        return super().translate_to_upstream(cc_request)
