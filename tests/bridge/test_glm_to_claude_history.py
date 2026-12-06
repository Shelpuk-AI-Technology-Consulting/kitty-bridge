"""Bridge-level tests: GLM-only history blocks reaching a Claude pool member.

Observed on 2026-11-27 in Claude Code sessions that moved from GLM to Claude:
Z.AI's Anthropic-compatible endpoint left ``mcp_tool_use`` and
``mcp_tool_result`` blocks (its ``web_reader`` tool) in an assistant turn, and
every later request to Anthropic answered ``400 messages.N.content.M: Input tag
'mcp_tool_use' found using 'type' does not match any of the expected tags``.

A balancing pool over ``zai_coding`` and a Claude member can produce the same
failure without the user switching anything. The subscription relay and
``custom_anthropic`` answer it by declaring the MCP beta for such a history
(``SYSTEM_DESIGN.md`` section 16, *Replayed MCP blocks*). The ``anthropic`` (API
key) route rebuilds the history and drops the blocks.

**What is real and what is faked.** The bridge, its selection, relay, failover
and health logic are real. Both upstreams are faked: the block shapes and the
accepted-tag list are copied from the observed session logs. The fake Claude
checks block types only, and accepts the two MCP types when the request names an
``mcp-client-*`` beta, as the live API did on 2026-11-27. The logs show the
blocks as Claude Code saved them, not Z.AI's wire bytes, so the reply framing
(each block whole in its ``content_block_start``) is an assumption.

**What these tests cannot show.** An endpoint that refuses the block types
themselves, as MiniMax did live, is not helped by any header.

**Layer.** Collects as ``l1`` alongside every other loopback test in this
directory.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

import aiohttp
import pytest
from aioresponses import CallbackResult, aioresponses
from multidict import CIMultiDict

from kitty.bridge import server as server_module
from kitty.bridge.server import BridgeServer
from kitty.profiles.schema import Profile
from kitty.providers.anthropic import AnthropicAdapter
from kitty.providers.anthropic_subscription import AnthropicSubscriptionAdapter
from kitty.providers.custom_anthropic import CustomAnthropicAdapter
from kitty.providers.zai_anthropic import ZaiAnthropicAdapter

#: A bridge that loops between members must fail here, not hang the run.
pytestmark = pytest.mark.timeout(120)

#: Z.AI's Anthropic-compatible endpoint, used by the ``zai_coding`` provider.
_GLM_URL = "https://api.z.ai/api/anthropic/v1/messages"

#: Anthropic's endpoint, used by both ``anthropic`` and ``anthropic_subscription``.
_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"

#: A Claude-compatible endpoint reached through ``custom_anthropic``.
_CUSTOM_URL = "https://claude.example.com/v1/messages"

#: The block types listed as accepted in the observed Anthropic rejection.
_CLAUDE_ACCEPTED_TYPES = (
    "advisor_tool_result",
    "bash_code_execution_tool_result",
    "code_execution_tool_result",
    "connector_text",
    "container_upload",
    "document",
    "image",
    "mid_conv_system",
    "redacted_thinking",
    "search_result",
    "server_tool_use",
    "text",
    "text_editor_code_execution_tool_result",
    "thinking",
    "tool_result",
    "tool_search_tool_result",
    "tool_use",
    "web_fetch_tool_result",
    "web_search_tool_result",
)

#: The assistant turn GLM produced after using its web reader.
_GLM_BLOCKS = [
    {"type": "text", "text": "Reading the page."},
    {
        "type": "mcp_tool_use",
        "id": "call_0123456789abcdef01234567",
        "name": "webReader",
        "server_name": "web_reader",
        "input": {"url": "https://example.com"},
    },
    {
        "type": "mcp_tool_result",
        "tool_use_id": "call_0123456789abcdef01234567",
        "content": [{"type": "text", "text": "Page text"}],
        "is_error": False,
    },
    {"type": "text", "text": "Done."},
]

#: The block types the live API accepted once an MCP beta was declared.
_CLAUDE_MCP_TYPES = ("mcp_tool_use", "mcp_tool_result")

#: The beta the relay declares for a history holding MCP blocks.
_MCP_BETA = "mcp-client-2025-11-20"

#: Anthropic's refusal of a thinking block another provider signed.
_SIGNATURE_REJECTION = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "messages.1.content.0: Invalid `signature` in `thinking` block",
    },
}

#: The assistant turn the fake Claude answers with.
_CLAUDE_BLOCKS = [{"type": "text", "text": "Served by Claude."}]


def _sse(blocks: list[dict], model: str) -> bytes:
    """Encode one assistant turn as an Anthropic Messages event stream.

    Args:
        blocks: The turn's content blocks.
        model: The model name to report.

    Returns:
        The SSE bytes.
    """
    events: list[dict] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_stream",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        }
    ]
    for index, block in enumerate(blocks):
        # Text arrives in a delta; every other block is whole in its start event.
        is_text = block["type"] == "text"
        start = {"type": "text", "text": ""} if is_text else block
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        if is_text:
            delta = {"type": "text_delta", "text": block["text"]}
            events.append({"type": "content_block_delta", "index": index, "delta": delta})
        events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}})
    events.append({"type": "message_stop"})
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def _reply(blocks: list[dict], model: str, *, stream: bool) -> CallbackResult:
    """Build a successful upstream reply in the shape the request asked for.

    Args:
        blocks: The turn's content blocks.
        model: The model name to report.
        stream: Whether the request asked for a stream.

    Returns:
        The scripted response.
    """
    if stream:
        return CallbackResult(status=200, body=_sse(blocks, model), content_type="text/event-stream")
    message = {
        "id": "msg_json",
        "type": "message",
        "role": "assistant",
        "content": blocks,
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return CallbackResult(status=200, body=json.dumps(message))


def _sent_body(kwargs: dict) -> dict:
    """Read the JSON body the bridge posted, however it posted it.

    Args:
        kwargs: The upstream request's keyword arguments.

    Returns:
        The parsed body.
    """
    # The relay posts raw bytes; every other route posts a dict.
    if kwargs.get("json") is not None:
        return kwargs["json"]
    return json.loads(kwargs["data"])


def _beta_lines(headers: object) -> list[str]:
    """List the ``anthropic-beta`` header values the bridge posted.

    Args:
        headers: The posted headers, as the bridge passed them.

    Returns:
        One value per header line, whatever the name's casing.
    """
    return [value for name, value in dict(headers or {}).items() if name.lower() == "anthropic-beta"]


def _unknown_block(body: dict, accepted: tuple[str, ...]) -> tuple[int, int, str] | None:
    """Find the first content block whose type Claude would refuse.

    Args:
        body: The request body.
        accepted: The block types this request may carry.

    Returns:
        ``(message index, block index, type)``, or ``None`` when all are accepted.
    """
    for message_index, message in enumerate(body["messages"]):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if block["type"] not in accepted:
                return message_index, block_index, block["type"]
    return None


@dataclass
class _Upstreams:
    """What each fake upstream received and how Claude answered.

    Attributes:
        glm: Bodies posted to GLM.
        claude: Bodies posted to Claude.
        claude_statuses: The status Claude gave each of those bodies.
        glm_betas: The beta header lines of each GLM request.
        claude_betas: The beta header lines of each Claude request.
        claude_failures: Replies Claude gives first, as ``(status, body)``.
        glm_status: A non-200 status makes GLM fail with it.
    """

    glm: list = field(default_factory=list)
    claude: list = field(default_factory=list)
    claude_statuses: list = field(default_factory=list)
    glm_betas: list = field(default_factory=list)
    claude_betas: list = field(default_factory=list)
    claude_failures: list = field(default_factory=list)
    glm_status: int = 200

    def mock(self, mocked: aioresponses, claude_url: str) -> None:
        """Register both fake upstreams.

        Args:
            mocked: The active ``aioresponses`` mock.
            claude_url: The Claude member's endpoint.
        """

        def glm(url, **kwargs):
            """Answer as GLM, having used its web reader.

            Args:
                url: The matched URL.
                **kwargs: The request's keyword arguments.

            Returns:
                The scripted response.
            """
            body = _sent_body(kwargs)
            self.glm.append(body)
            self.glm_betas.append(_beta_lines(kwargs.get("headers")))
            if self.glm_status != 200:
                error = {"type": "error", "error": {"type": "authentication_error", "message": "no"}}
                return CallbackResult(status=self.glm_status, body=json.dumps(error))
            return _reply(_GLM_BLOCKS, "glm-5.4", stream=bool(body.get("stream")))

        def claude(url, **kwargs):
            """Answer as Claude, refusing unknown block types.

            Args:
                url: The matched URL.
                **kwargs: The request's keyword arguments.

            Returns:
                The scripted response.
            """
            body = _sent_body(kwargs)
            self.claude.append(body)
            betas = _beta_lines(kwargs.get("headers"))
            self.claude_betas.append(betas)
            if self.claude_failures:
                status, failure = self.claude_failures.pop(0)
                self.claude_statuses.append(status)
                return CallbackResult(status=status, body=json.dumps(failure))
            accepted = _CLAUDE_ACCEPTED_TYPES
            if any(value.strip().startswith("mcp-client-") for line in betas for value in line.split(",")):
                accepted += _CLAUDE_MCP_TYPES
            unknown = _unknown_block(body, accepted)
            if unknown is None:
                self.claude_statuses.append(200)
                return _reply(_CLAUDE_BLOCKS, "claude-sonnet-4-6", stream=bool(body.get("stream")))
            self.claude_statuses.append(400)
            message_index, block_index, kind = unknown
            tags = ", ".join(f"'{tag}'" for tag in _CLAUDE_ACCEPTED_TYPES)
            error = {
                "type": "invalid_request_error",
                "message": (
                    f"messages.{message_index}.content.{block_index}: Input tag '{kind}' found using "
                    f"'type' does not match any of the expected tags: {tags}"
                ),
            }
            return CallbackResult(status=400, body=json.dumps({"type": "error", "error": error}))

        mocked.post(_GLM_URL, callback=glm, repeat=True)
        mocked.post(claude_url, callback=claude, repeat=True)


def _member(adapter: object, provider: str, model: str, config: dict | None = None) -> tuple:
    """Build one balancing member.

    Args:
        adapter: The provider adapter.
        provider: The profile's provider name.
        model: The profile's model.
        config: Optional provider configuration.

    Returns:
        A ``(provider, key, profile)`` balancing tuple.
    """
    profile = Profile(
        name=provider,
        provider=provider,
        model=model,
        auth_ref=str(uuid.uuid4()),
        provider_config=config or {},
    )
    key = "" if provider == "anthropic_subscription" else "member-key"
    return (adapter, key, profile)


#: Every way a Claude model can sit in a pool, with the endpoint it posts to.
_CLAUDE_MEMBERS = {
    "anthropic_subscription": (
        lambda: _member(AnthropicSubscriptionAdapter(), "anthropic_subscription", "claude-sonnet-4-6"),
        _ANTHROPIC_URL,
    ),
    "anthropic": (
        lambda: _member(AnthropicAdapter(), "anthropic", "claude-sonnet-4-6"),
        _ANTHROPIC_URL,
    ),
    "custom_anthropic": (
        lambda: _member(
            CustomAnthropicAdapter(),
            "custom_anthropic",
            "claude-sonnet-4-6",
            {"base_url": "https://claude.example.com"},
        ),
        _CUSTOM_URL,
    ),
}


#: Index of the GLM member in every pool.
_GLM = 0

#: Index of the Claude member in every pool.
_CLAUDE = 1


def _pool(claude_kind: str) -> BridgeServer:
    """Build a Claude-launched server over GLM and one Claude member.

    Args:
        claude_kind: A key of :data:`_CLAUDE_MEMBERS`.

    Returns:
        A server on an ephemeral port, not yet started.
    """
    backends = [
        _member(ZaiAnthropicAdapter(), "zai_coding", "glm-5.4"),
        _CLAUDE_MEMBERS[claude_kind][0](),
    ]
    return BridgeServer(
        adapter=None,
        provider=backends[0][0],
        resolved_key="",
        backends=backends,
        allow_subscription_relay=True,
    )


@pytest.fixture()
def arrival(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Choose which member the next request lands on.

    A walk that cannot see the wanted member takes the first one it can see.

    Args:
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        A dict whose ``"member"`` entry the test sets before each request.
    """
    wanted = {"member": _GLM}
    monkeypatch.setattr(
        server_module.random,
        "choices",
        lambda tier, weights=None, k=1: [wanted["member"] if wanted["member"] in tier else tier[0]],
    )
    return wanted


def _blocks_from(raw: bytes, *, stream: bool) -> list[dict]:
    """Rebuild the assistant content a client would keep from a bridge reply.

    Args:
        raw: The reply bytes.
        stream: Whether the reply is an event stream.

    Returns:
        The content blocks, in order.
    """
    if not stream:
        return json.loads(raw)["content"]
    blocks: dict[int, dict] = {}
    for line in raw.decode().splitlines():
        if not line.startswith("data:"):
            continue
        event = json.loads(line[5:])
        if event["type"] == "content_block_start":
            blocks[event["index"]] = dict(event["content_block"])
        elif event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta":
            blocks[event["index"]]["text"] += event["delta"]["text"]
    return [blocks[index] for index in sorted(blocks)]


async def _turn(port: int, messages: list[dict], *, stream: bool) -> tuple[int, bytes]:
    """Post one Claude Code turn to the bridge.

    Args:
        port: The bridge port.
        messages: The conversation so far.
        stream: Whether to ask for a stream.

    Returns:
        The client-visible status and body.
    """
    body = {"model": "claude-sonnet-4-6", "max_tokens": 64, "stream": stream, "messages": messages}
    async with (
        aiohttp.ClientSession() as session,
        session.post(
            f"http://127.0.0.1:{port}/v1/messages",
            json=body,
            headers={"Authorization": "Bearer cc-oauth-token"},
        ) as resp,
    ):
        return resp.status, await resp.read()


async def _glm_turn_then_follow_up(port: int, arrival: dict, *, stream: bool) -> list[dict]:
    """Run a GLM turn and return the history Claude Code would send next.

    Args:
        port: The bridge port.
        arrival: The member chooser.
        stream: Whether to ask for a stream.

    Returns:
        The messages of the second request, built from the first reply.
    """
    arrival["member"] = _GLM
    messages: list[dict] = [{"role": "user", "content": "Read https://example.com"}]
    status, raw = await _turn(port, messages, stream=stream)
    assert status == 200, raw
    return [
        *messages,
        {"role": "assistant", "content": _blocks_from(raw, stream=stream)},
        {"role": "user", "content": "Continue"},
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_glm_tool_blocks_reach_the_client(arrival: dict, stream: bool) -> None:
    """The bridge hands GLM's server-tool blocks to Claude Code unchanged."""
    server = _pool("anthropic_subscription")
    upstreams = _Upstreams()
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _ANTHROPIC_URL)
            history = await _glm_turn_then_follow_up(port, arrival, stream=stream)
    finally:
        await server.stop_async()

    assert history[1]["content"] == _GLM_BLOCKS


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("claude_kind", list(_CLAUDE_MEMBERS))
async def test_claude_member_serves_the_turn_after_glm(arrival: dict, claude_kind: str, stream: bool) -> None:
    """The turn after a GLM web read is accepted and answered by the Claude member."""
    server = _pool(claude_kind)
    claude_url = _CLAUDE_MEMBERS[claude_kind][1]
    upstreams = _Upstreams()
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, claude_url)
            history = await _glm_turn_then_follow_up(port, arrival, stream=stream)
            arrival["member"] = _CLAUDE
            status, raw = await _turn(port, history, stream=stream)
    finally:
        await server.stop_async()

    parked = [h["last_failure_kind"] for h in server._backend_health if not h["healthy"]]
    seen = f"client={status} claude={upstreams.claude_statuses} glm_posts={len(upstreams.glm)} parked={parked}"
    assert upstreams.claude_statuses == [200], seen
    assert status == 200, seen
    assert _blocks_from(raw, stream=stream) == _CLAUDE_BLOCKS, seen
    assert parked == [], seen
    # Dropping the whole GLM turn would satisfy the type check, so its text must survive.
    accepted = json.dumps(upstreams.claude[-1]["messages"])
    assert "Reading the page." in accepted
    assert "Done." in accepted


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("claude_kind", list(_CLAUDE_MEMBERS))
async def test_session_continues_when_only_claude_is_available(arrival: dict, claude_kind: str, stream: bool) -> None:
    """With GLM cooling down, a history holding its blocks is still served."""
    server = _pool(claude_kind)
    claude_url = _CLAUDE_MEMBERS[claude_kind][1]
    upstreams = _Upstreams()
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, claude_url)
            history = await _glm_turn_then_follow_up(port, arrival, stream=stream)
            server._mark_backend_unhealthy(_GLM, failure_kind="rate_limit")
            arrival["member"] = _CLAUDE
            status, raw = await _turn(port, history, stream=stream)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.claude_statuses == [200]
    assert _blocks_from(raw, stream=stream) == _CLAUDE_BLOCKS
    assert len(upstreams.glm) == 1


def _history(blocks: list[dict]) -> list[dict]:
    """Build a conversation whose assistant turn holds the given blocks.

    Args:
        blocks: The assistant turn's content.

    Returns:
        The messages of a follow-up request.
    """
    return [
        {"role": "user", "content": "Read https://example.com"},
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": "Continue"},
    ]


async def _relay_alone(raw: bytes, inbound: list[tuple[str, str]]) -> tuple[int, list]:
    """Post one request to a single-profile subscription bridge.

    Args:
        raw: The request bytes.
        inbound: The client's ``anthropic-beta`` header lines, as name and value.

    Returns:
        The client status and one ``(posted bytes, beta lines)`` pair per upstream post.
    """
    server = BridgeServer(
        adapter=None,
        provider=AnthropicSubscriptionAdapter(),
        resolved_key="",
        allow_subscription_relay=True,
    )
    posts: list = []

    def claude(url, **kwargs):
        """Record the post and answer.

        Args:
            url: The matched URL.
            **kwargs: The request's keyword arguments.

        Returns:
            The scripted response.
        """
        posts.append((kwargs.get("data"), _beta_lines(kwargs.get("headers"))))
        return _reply(_CLAUDE_BLOCKS, "claude-sonnet-4-6", stream=False)

    headers = CIMultiDict([("Authorization", "Bearer cc-oauth-token"), ("Content-Type", "application/json")])
    for name, value in inbound:
        headers.add(name, value)
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            mocked.post(_ANTHROPIC_URL, callback=claude, repeat=True)
            async with (
                aiohttp.ClientSession() as session,
                session.post(f"http://127.0.0.1:{port}/v1/messages", data=raw, headers=headers) as resp,
            ):
                status = resp.status
    finally:
        await server.stop_async()
    return status, posts


def _request_bytes(messages: object) -> bytes:
    """Serialize a request with spacing a re-serialization would not reproduce.

    Args:
        messages: The ``messages`` value, well formed or not.

    Returns:
        The request bytes.
    """
    return b'{ "model" : "claude-sonnet-4-6",  "max_tokens" : 8, "messages" : ' + json.dumps(messages).encode() + b" }"


#: The web reader's call and its result, as GLM left them.
_MCP_USE, _MCP_RESULT = _GLM_BLOCKS[1], _GLM_BLOCKS[2]


@pytest.mark.parametrize(
    ("inbound", "expected"),
    [
        pytest.param([("anthropic-beta", "a,b")], f"a,b,{_MCP_BETA}", id="appended"),
        pytest.param([], _MCP_BETA, id="created"),
        pytest.param([("anthropic-beta", "")], _MCP_BETA, id="empty"),
        pytest.param([("anthropic-beta", "a"), ("anthropic-beta", "b")], f"a,b,{_MCP_BETA}", id="two-lines"),
        pytest.param([("anthropic-beta", "a,mcp-client-2025-04-04")], "a,mcp-client-2025-04-04", id="client-opted-in"),
        pytest.param(
            [("anthropic-beta", "mcp-client-2025-04-04"), ("anthropic-beta", "b")],
            "mcp-client-2025-04-04,b",
            id="client-opted-in-on-an-earlier-line",
        ),
        pytest.param([("anthropic-beta", "a, mcp-client-2026-09-15")], "a, mcp-client-2026-09-15", id="spaced"),
    ],
)
async def test_relay_declares_the_mcp_beta_for_mcp_history(inbound: list, expected: str) -> None:
    """A history holding MCP blocks posts one beta header naming an MCP client, with the body untouched."""
    raw = _request_bytes(_history(_GLM_BLOCKS))

    status, posts = await _relay_alone(raw, inbound)

    assert status == 200
    assert posts == [(raw, [expected])]


def test_declaring_the_beta_leaves_one_header_whatever_the_casing() -> None:
    """Differently cased header names collapse into one header holding every inbound line.

    Checked on the helper because aiohttp's client drops a line when two names
    differ only in case, so no test request can carry both.
    """
    relayed = {"anthropic-beta": "a", "Anthropic-Beta": "b", "x-app": "cli"}

    declared = server_module._declare_mcp_replay_beta(relayed, ["a", "b"])

    assert declared == {"x-app": "cli", "anthropic-beta": f"a,b,{_MCP_BETA}"}
    assert relayed == {"anthropic-beta": "a", "Anthropic-Beta": "b", "x-app": "cli"}, "the input must survive"


@pytest.mark.parametrize("block", [_MCP_USE, _MCP_RESULT], ids=["use-only", "result-only"])
async def test_either_mcp_block_type_is_enough(block: dict) -> None:
    """One block of either type declares the beta."""
    _status, posts = await _relay_alone(_request_bytes(_history([block])), [("anthropic-beta", "a")])

    assert posts[0][1] == [f"a,{_MCP_BETA}"]


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(_history([{"type": "text", "text": "Hi"}]), id="text"),
        pytest.param(_history([{"type": "tool_use", "id": "t", "name": "n", "input": {}}]), id="tool_use"),
        pytest.param(
            _history([{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}]),
            id="server_tool_use",
        ),
        pytest.param([{"role": "user", "content": "mcp_tool_use"}], id="string-content"),
        pytest.param("mcp_tool_use", id="messages-not-a-list"),
        pytest.param(None, id="messages-null"),
        pytest.param(["mcp_tool_use"], id="message-not-an-object"),
        pytest.param([{"role": "assistant", "content": ["mcp_tool_use"]}], id="block-not-an-object"),
        pytest.param([{"role": "assistant", "content": [{"type": ["mcp_tool_use"]}]}], id="type-not-a-string"),
        pytest.param([{"role": "assistant", "content": {"type": "mcp_tool_use"}}], id="content-not-a-list"),
    ],
)
async def test_other_requests_keep_their_beta_header(messages: object) -> None:
    """Without an MCP block the header is relayed as sent, and a malformed body is still relayed."""
    raw = _request_bytes(messages)

    status, posts = await _relay_alone(raw, [("anthropic-beta", "a")])

    assert status == 200
    assert posts == [(raw, ["a"])]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_last_resort_crossing_declares_the_beta(arrival: dict, stream: bool) -> None:
    """The crossing from an exhausted translated walk declares the beta too."""
    server = _pool("anthropic_subscription")
    upstreams = _Upstreams(glm_status=401)
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _ANTHROPIC_URL)
            arrival["member"] = _GLM
            status, raw = await _turn(port, _history(_GLM_BLOCKS), stream=stream)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.glm, "the walk must have tried GLM first"
    assert upstreams.claude_betas == [[_MCP_BETA]]
    assert upstreams.glm_betas == [[]] * len(upstreams.glm)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_signature_retry_keeps_the_beta(arrival: dict, stream: bool) -> None:
    """The retry after a refused thinking block still declares the beta."""
    server = _pool("anthropic_subscription")
    upstreams = _Upstreams(claude_failures=[(400, _SIGNATURE_REJECTION)])
    thinking = {"type": "thinking", "thinking": "from glm", "signature": "3b7b0000"}
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _ANTHROPIC_URL)
            arrival["member"] = _CLAUDE
            status, raw = await _turn(port, _history([thinking, *_GLM_BLOCKS]), stream=stream)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.claude_statuses == [400, 200]
    assert upstreams.claude_betas == [[_MCP_BETA], [_MCP_BETA]]


async def test_fall_over_to_a_translated_member_adds_no_beta(arrival: dict) -> None:
    """A translated member builds its own headers and receives no MCP beta."""
    server = _pool("anthropic_subscription")
    failure = {"type": "error", "error": {"type": "invalid_request_error", "message": "something else"}}
    upstreams = _Upstreams(claude_failures=[(400, failure)])
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _ANTHROPIC_URL)
            arrival["member"] = _CLAUDE
            status, raw = await _turn(port, _history(_GLM_BLOCKS), stream=False)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.glm_betas == [[]]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        pytest.param(_GLM_BLOCKS, [_MCP_BETA], id="mcp"),
        pytest.param([_MCP_USE], [_MCP_BETA], id="use-only"),
        pytest.param([_MCP_RESULT], [_MCP_BETA], id="result-only"),
        pytest.param([{"type": "text", "text": "Hi"}], [], id="plain"),
    ],
)
async def test_custom_anthropic_declares_the_beta_only_for_mcp_history(
    blocks: list, expected: list, stream: bool
) -> None:
    """A custom Claude endpoint receives the beta exactly when the history needs it, with the history unedited."""
    adapter, key, profile = _CLAUDE_MEMBERS["custom_anthropic"][0]()
    server = BridgeServer(
        adapter=None,
        provider=adapter,
        resolved_key=key,
        model=profile.model,
        provider_config=profile.provider_config,
    )
    upstreams = _Upstreams()
    history = _history(blocks)
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _CUSTOM_URL)
            status, raw = await _turn(port, history, stream=stream)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.claude_betas == [expected]
    assert upstreams.claude[0]["messages"] == history


async def test_glm_member_receives_no_beta(arrival: dict) -> None:
    """The provider that wrote the blocks is sent its own headers, unchanged."""
    server = _pool("custom_anthropic")
    upstreams = _Upstreams()
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _CUSTOM_URL)
            arrival["member"] = _GLM
            status, raw = await _turn(port, _history(_GLM_BLOCKS), stream=False)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.glm_betas == [[]]
    assert upstreams.claude == []


async def test_switching_to_custom_anthropic_declares_the_beta(arrival: dict) -> None:
    """A request that starts on GLM and moves to the custom member rebuilds its headers for it."""
    server = _pool("custom_anthropic")
    upstreams = _Upstreams(glm_status=401)
    port = await server.start_async()
    try:
        with aioresponses(passthrough=["http://127.0.0.1"]) as mocked:
            upstreams.mock(mocked, _CUSTOM_URL)
            arrival["member"] = _GLM
            status, raw = await _turn(port, _history(_GLM_BLOCKS), stream=False)
    finally:
        await server.stop_async()

    assert status == 200, raw[:300]
    assert upstreams.glm_betas, "GLM must have been tried first"
    assert upstreams.glm_betas == [[]] * len(upstreams.glm_betas)
    assert upstreams.claude_betas == [[_MCP_BETA]]
