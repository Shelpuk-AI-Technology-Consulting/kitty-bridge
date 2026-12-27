"""Token usage on the Messages wire reaches ``models_served`` (issue #316).

When the upstream speaks Anthropic Messages, the ``/v1/messages`` handler
forwards its bytes unchanged — natively for ``custom_anthropic`` and the other
``use_native_messages`` adapters, and by KBR-227's forwarding for the
Messages-routed translated adapters. That branch used to record each turn with
``_log_usage(None)``: the completion counted, but ``input_tokens`` and
``output_tokens`` stayed ``0`` because nobody read the ``usage`` blocks riding
on the forwarded ``message_start`` and ``message_delta`` events. The
non-streaming native reply had the same gap from the other side: its
Anthropic-named ``usage`` block went to ``_log_usage``, which reads only the
OpenAI names, so it too recorded zeros.

The fix reads the forwarded lines for their usage counters the way the
subscription relay already does — purely local accounting, the bytes the
client receives are unchanged — and maps the non-streaming block through
``_anthropic_usage_for_attribution``.

Every route test drives a real in-process
:class:`~kitty.bridge.server.BridgeServer` against an ``aioresponses``
upstream, because the defect lives in the handler, not in any adapter hook.
The line reader is also tested on its own, since a mocked upstream delivers
the body in one chunk and cannot exercise chunk boundaries.
"""

from __future__ import annotations

import json

import aiohttp
import pytest
from aioresponses import aioresponses

from kitty.bridge.server import _SSE_MAX_LINE_BYTES, BridgeServer, _AnthropicSseUsageReader
from kitty.launchers.base import LauncherAdapter, SpawnConfig
from kitty.providers.anthropic import AnthropicAdapter
from kitty.providers.base import ProviderAdapter
from kitty.providers.custom_anthropic import CustomAnthropicAdapter
from kitty.providers.minimax_token import MiniMaxTokenAnthropicAdapter
from kitty.providers.opencode import OpenCodeGoAdapter
from kitty.providers.zai_anthropic import ZaiAnthropicAdapter
from kitty.types import BridgeProtocol

#: The input count the upstream reports on ``message_start``.
_INPUT_TOKENS = 1234

#: The cumulative output count the upstream reports on ``message_delta``.
_OUTPUT_TOKENS = 56


class _StubLauncher(LauncherAdapter):
    """Minimal launcher that selects the Messages API bridge protocol."""

    @property
    def name(self) -> str:
        """Return the launcher name.

        Returns:
            A fixed placeholder.
        """
        return "stub"

    @property
    def binary_name(self) -> str:
        """Return the launcher binary name.

        Returns:
            A fixed placeholder.
        """
        return "stub"

    @property
    def bridge_protocol(self) -> BridgeProtocol:
        """Return the protocol the bridge serves.

        Returns:
            :attr:`BridgeProtocol.MESSAGES_API`, so ``/v1/messages`` is served.
        """
        return BridgeProtocol.MESSAGES_API

    def build_spawn_config(self, profile, bridge_port: int, resolved_key: str) -> SpawnConfig:
        """Return an empty spawn configuration.

        Args:
            profile: Unused.
            bridge_port: Unused.
            resolved_key: Unused.

        Returns:
            A spawn configuration that changes nothing.
        """
        return SpawnConfig(env_overrides={}, env_clear=[], cli_args=[])


def _events(*, with_usage: bool = True) -> list[dict]:
    """Return a short Anthropic Messages stream that answers with text.

    Args:
        with_usage: Whether ``message_start`` and ``message_delta`` carry usage blocks.

    Returns:
        The stream's event payloads, in order.
    """
    start_message: dict = {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "upstream-model",
        "content": [],
    }
    delta: dict = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
    if with_usage:
        start_message["usage"] = {"input_tokens": _INPUT_TOKENS, "output_tokens": 1}
        delta["usage"] = {"output_tokens": _OUTPUT_TOKENS}
    return [
        {"type": "message_start", "message": start_message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
        {"type": "content_block_stop", "index": 0},
        delta,
        {"type": "message_stop"},
    ]


def _render_sse(events: list[dict]) -> str:
    """Render Anthropic event payloads as an SSE body.

    Args:
        events: Event payloads, each carrying its ``type``.

    Returns:
        The ``event:``/``data:`` SSE text.
    """
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


async def _post(
    provider: ProviderAdapter, model: str, *, stream: bool, upstream_body: str, content_type: str
) -> tuple[BridgeServer, int, str]:
    """POST one request through a real bridge and return what the client received.

    Args:
        provider: The adapter the bridge serves with.
        model: The model the agent asks for.
        stream: Whether the client asks for a streamed reply.
        upstream_body: The body the mocked upstream returns.
        content_type: The upstream body's content type.

    Returns:
        The server (for its counters), the HTTP status and the client's body text.
    """
    server = BridgeServer(_StubLauncher(), provider, "sk-test", host="127.0.0.1", port=0)
    upstream_url = server._build_upstream_url({"model": model})
    request = {
        "model": model,
        "max_tokens": 1024,
        "stream": stream,
        "messages": [{"role": "user", "content": "say hi"}],
    }
    with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
        mocked.post(upstream_url, status=200, body=upstream_body, content_type=content_type)
        await server.start_async()
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.post(f"http://127.0.0.1:{server.port}/v1/messages", json=request) as resp,
            ):
                return server, resp.status, await resp.text()
        finally:
            await server.stop_async()


def _only_record(server: BridgeServer) -> dict:
    """Return the single ``models_served`` record a one-turn session produced.

    Args:
        server: The bridge after its one request.

    Returns:
        That model's attribution record.
    """
    served = server._session_stats()["models_served"]
    assert len(served) == 1, served
    return next(iter(served.values()))


#: Adapters whose ``/v1/messages`` streams take the forwarding branch: the
#: native-passthrough ones (the one the issue names, and Z.AI's) and the
#: Messages-routed translated ones.
_MESSAGES_WIRE_ADAPTERS = [
    pytest.param(CustomAnthropicAdapter, "claude-sonnet-4-6", id="custom_anthropic-native"),
    pytest.param(AnthropicAdapter, "claude-opus-4-6", id="anthropic-forwarded"),
    pytest.param(MiniMaxTokenAnthropicAdapter, "MiniMax-M3", id="minimax_token-forwarded"),
    pytest.param(ZaiAnthropicAdapter, "glm-5.2", id="zai_anthropic-native"),
    pytest.param(OpenCodeGoAdapter, "minimax-m2.7", id="opencode_go-messages-model"),
]


class TestStreamedMessagesUsage:
    """A forwarded stream's usage blocks are counted against the serving model."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("provider_factory", "model"), _MESSAGES_WIRE_ADAPTERS)
    async def test_a_streamed_turn_records_its_input_and_output_tokens(self, provider_factory, model):
        """Both counters reach ``models_served`` and the turn counts once.

        Args:
            provider_factory: Builds an adapter whose streams take the forwarding branch.
            model: A model that adapter serves on its Messages route.
        """
        server, status, _ = await _post(
            provider_factory(), model, stream=True, upstream_body=_render_sse(_events()),
            content_type="text/event-stream",
        )

        record = _only_record(server)
        assert status == 200
        assert record["completions"] == 1
        assert record["input_tokens"] == _INPUT_TOKENS
        assert record["output_tokens"] == _OUTPUT_TOKENS

    @pytest.mark.asyncio
    async def test_a_body_ending_without_a_newline_still_records_its_output_tokens(self):
        """The handler flushes the reader, so an unterminated final ``message_delta`` counts."""
        # End the body on ``message_delta``, the line carrying the output count.
        body = _render_sse(_events()[:-1]).rstrip("\n")

        server, status, _ = await _post(
            CustomAnthropicAdapter(), "claude-sonnet-4-6", stream=True, upstream_body=body,
            content_type="text/event-stream",
        )

        assert status == 200
        assert _only_record(server)["output_tokens"] == _OUTPUT_TOKENS

    @pytest.mark.asyncio
    async def test_reading_the_usage_leaves_the_forwarded_bytes_unchanged(self):
        """The accounting is local: the client still receives the upstream body byte for byte."""
        upstream_sse = _render_sse(_events())

        _, status, body = await _post(
            CustomAnthropicAdapter(), "claude-sonnet-4-6", stream=True, upstream_body=upstream_sse,
            content_type="text/event-stream",
        )

        assert status == 200
        assert body == upstream_sse

    @pytest.mark.asyncio
    async def test_a_stream_without_usage_blocks_still_counts_the_completion(self):
        """An upstream that reports no usage still served a turn; its tokens stay unknown as ``0``."""
        server, status, _ = await _post(
            CustomAnthropicAdapter(), "claude-sonnet-4-6", stream=True,
            upstream_body=_render_sse(_events(with_usage=False)), content_type="text/event-stream",
        )

        record = _only_record(server)
        assert status == 200
        assert record["completions"] == 1
        assert record["input_tokens"] == 0
        assert record["output_tokens"] == 0


class TestNonStreamingNativeUsage:
    """A native non-streaming reply's Anthropic-named usage block is mapped, not dropped."""

    @pytest.mark.asyncio
    async def test_a_native_reply_records_its_input_and_output_tokens(self):
        """``input_tokens``/``output_tokens`` are read under their Anthropic names."""
        reply = {
            "id": "msg_upstream",
            "type": "message",
            "role": "assistant",
            "model": "upstream-model",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
        }

        server, status, _ = await _post(
            CustomAnthropicAdapter(), "claude-sonnet-4-6", stream=False, upstream_body=json.dumps(reply),
            content_type="application/json",
        )

        record = _only_record(server)
        assert status == 200
        assert record["completions"] == 1
        assert record["input_tokens"] == _INPUT_TOKENS
        assert record["output_tokens"] == _OUTPUT_TOKENS


class TestAnthropicSseUsageReader:
    """The line reader accumulates usage across arbitrary chunk boundaries."""

    def test_events_split_mid_line_are_read_once_complete(self):
        """A ``message_start`` cut inside its JSON is read when the rest of the line arrives."""
        body = _render_sse(_events()).encode()
        reader = _AnthropicSseUsageReader()

        for offset in range(0, len(body), 7):
            reader.feed(body[offset : offset + 7])

        assert reader.seen is True
        assert reader.usage == {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS}

    def test_a_stream_without_usage_is_not_seen(self):
        """No usage block means nothing to record: ``seen`` stays false and the dict empty."""
        reader = _AnthropicSseUsageReader()

        reader.feed(_render_sse(_events(with_usage=False)).encode())

        assert reader.seen is False
        assert reader.usage == {}

    def test_an_over_cap_line_is_dropped_and_reading_resumes_at_the_next_line(self):
        """A newline-less run past the cap is discarded, and the following events are still read."""
        reader = _AnthropicSseUsageReader()

        reader.feed(b"data: " + b"x" * _SSE_MAX_LINE_BYTES)
        reader.feed(b"\n" + _render_sse(_events()).encode())

        assert reader.usage == {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS}

    def test_complete_lines_in_one_over_cap_block_are_still_read(self):
        """A single block past the cap keeps the usage on its newline-terminated lines.

        ``PreambleHold`` hands back its whole buffer at once when it reaches its
        own 10 MiB cap, so ``message_start`` can arrive inside an over-cap block.
        """
        reader = _AnthropicSseUsageReader()

        reader.feed(_render_sse(_events()).encode() + b"data: " + b"x" * _SSE_MAX_LINE_BYTES)

        assert reader.usage == {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS}

    def test_a_deeply_nested_line_is_ignored_not_raised(self):
        """JSON nested past the recursion limit is skipped and later events are still read."""
        reader = _AnthropicSseUsageReader()

        reader.feed(b"data: " + b"[" * 200_000 + b"\n")
        reader.feed(_render_sse(_events()).encode())

        assert reader.usage == {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS}

    def test_flush_reads_a_final_line_left_unterminated(self):
        """A body that ends without a trailing newline still yields its last usage block."""
        # End the body on ``message_delta``, the line carrying the output count.
        body = _render_sse(_events()[:-1]).encode().rstrip(b"\n")
        reader = _AnthropicSseUsageReader()

        reader.feed(body)
        assert "completion_tokens" not in reader.usage
        reader.flush()

        assert reader.usage == {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS}
