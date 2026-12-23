"""Tests for AnthropicSubscriptionAdapter behavior.

Covers adapter properties (AC-9, AC-10, AC-15), native-messages translation
(AC-11), key preservation on translation (AC-11 preservation), fallback
translation (AC-12), and registry wiring (AC-13).
"""

from __future__ import annotations

from kitty.providers.anthropic_subscription import AnthropicSubscriptionAdapter
from kitty.providers.registry import get_provider


class TestAdapterProperties:
    """Unit tests for AnthropicSubscriptionAdapter property values."""

    def setup_method(self) -> None:
        """Create a fresh adapter instance for each test."""
        self.adapter = AnthropicSubscriptionAdapter()

    def test_adapter_use_native_messages(self) -> None:
        """use_native_messages must be True so the bridge uses native passthrough."""
        assert self.adapter.use_native_messages is True

    def test_adapter_requires_oauth_is_false(self) -> None:
        """requires_oauth must be False — uses a regular API key, not OAuth."""
        assert self.adapter.requires_oauth is False

    def test_adapter_upstream_wire_is_messages_api(self) -> None:
        """upstream_wire_is_messages_api must be True (inherited from AnthropicAdapter)."""
        assert self.adapter.upstream_wire_is_messages_api is True

    def test_adapter_provider_type(self) -> None:
        """provider_type must return the stable identifier string."""
        assert self.adapter.provider_type == "anthropic_subscription"


class TestTranslateToUpstreamNativePath:
    """Unit tests for translate_to_upstream with _native_messages_request=True."""

    def setup_method(self) -> None:
        """Create a fresh adapter instance for each test."""
        self.adapter = AnthropicSubscriptionAdapter()

    def _native_request(self, **extra: object) -> dict:
        """Build a minimal native request with the _native_messages_request flag."""
        return {
            "_native_messages_request": True,
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **extra,
        }

    def test_translate_native_strips_internal_top_level_keys(self) -> None:
        """Internal top-level keys must be removed from the upstream body."""
        request = self._native_request(_resolved_key="key-abc", _thinking_enabled=True)
        result = self.adapter.translate_to_upstream(request)
        assert "_resolved_key" not in result
        assert "_thinking_enabled" not in result
        assert "_native_messages_request" not in result

    def test_translate_native_preserves_non_internal_top_level_keys(self) -> None:
        """Non-internal top-level keys must be passed through unchanged."""
        request = self._native_request(tools=[{"type": "function", "name": "my_tool"}])
        result = self.adapter.translate_to_upstream(request)
        assert result["model"] == "claude-sonnet-4-6"
        assert result["max_tokens"] == 1024
        assert result["tools"] == [{"type": "function", "name": "my_tool"}]

    def test_translate_native_strips_internal_message_keys(self) -> None:
        """Per-message internal keys must be stripped from every message."""
        request = self._native_request()
        request["messages"] = [
            {"role": "user", "content": "hello", "_cache_control": {"type": "ephemeral"}},
            {"role": "assistant", "content": "hi", "_thinking_blocks": [{"type": "thinking"}]},
        ]
        result = self.adapter.translate_to_upstream(request)
        for msg in result["messages"]:
            assert "_cache_control" not in msg
            assert "_thinking_blocks" not in msg

    def test_translate_native_preserves_non_internal_message_keys(self) -> None:
        """Non-internal message keys must survive the strip."""
        request = self._native_request()
        request["messages"] = [{"role": "user", "content": "hello", "_cache_control": "x"}]
        result = self.adapter.translate_to_upstream(request)
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == "hello"


class TestTranslateToUpstreamFallbackPath:
    """Unit tests for translate_to_upstream without _native_messages_request."""

    def setup_method(self) -> None:
        """Create a fresh adapter instance for each test."""
        self.adapter = AnthropicSubscriptionAdapter()

    def test_translate_fallback_without_native_flag_uses_cc_translation(self) -> None:
        """Without _native_messages_request, falls back to Anthropic CC→Messages translation."""
        request = {
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 100,
        }
        result = self.adapter.translate_to_upstream(request)
        # AnthropicAdapter.translate_to_upstream builds an Anthropic Messages body
        assert "messages" in result
        assert result["model"] == "claude-sonnet-4-6"
        # Messages format uses content blocks or strings, not CC format
        assert isinstance(result["messages"], list)


class TestRegistry:
    """Unit tests for provider registry wiring."""

    def test_registry_returns_subscription_adapter(self) -> None:
        """get_provider('anthropic_subscription') must return an AnthropicSubscriptionAdapter."""
        provider = get_provider("anthropic_subscription")
        assert isinstance(provider, AnthropicSubscriptionAdapter)
