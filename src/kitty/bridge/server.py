"""Bridge HTTP server — protocol-aware proxy between coding agents and upstream providers."""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import faulthandler
import hashlib
import json
import logging
import os
import random
import re
import ssl
import sys
import time
import traceback
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, NoReturn, TextIO, TypedDict, cast

import aiohttp
from aiohttp import web

from kitty.bridge.engine import TranslationEngine
from kitty.bridge.gemini.translator import GeminiTranslator
from kitty.bridge.messages.events import (
    format_content_block_delta_event,
    format_content_block_start_event,
    format_content_block_stop_event,
    format_message_delta_event,
    format_message_start_event,
    format_message_stop_event,
)
from kitty.bridge.messages.events import (
    format_error_event as messages_format_error,
)
from kitty.bridge.messages.translator import (
    MessagesTranslator,
    build_user_content_message,
    carry_tool_choice_and_metadata,
)
from kitty.bridge.preamble_hold import MAX_HELD_BYTES, PreambleHold
from kitty.bridge.responses.events import (
    format_error_event as responses_format_error,
)
from kitty.bridge.responses.translator import (
    InvalidResponsesRequest,
    ResponsesTranslator,
    normalize_responses_request,
)
from kitty.bridge.tool_audit import AUDIT_MARKER, ToolUseAuditor, collect_tool_schemas, report_tool_use
from kitty.cloudflare import is_cloudflare_block
from kitty.egress import EgressConfig, should_bypass
from kitty.providers.anthropic import NON_LIST_CONTENT_WARNING, AnthropicCCStreamConverter
from kitty.providers.base import (
    ProviderAdapter,
    ProviderError,
    UnsupportedModelError,
    WireShape,
    parse_retry_after_seconds,
)
from kitty.providers.opencode import OpenCodeGoResponsesCCStreamConverter

if TYPE_CHECKING:
    # Type-only imports. The layering contract in pyproject.toml forbids
    # kitty.bridge from importing kitty.launchers or kitty.profiles at runtime;
    # `from __future__ import annotations` keeps these annotations as strings,
    # so the server stays decoupled while remaining fully typed.
    from kitty.launchers.base import LauncherAdapter
    from kitty.profiles.schema import Profile
from kitty.providers.model_context import (
    get_balancing_min_context_tokens,
    get_model_context_tokens,
    tokens_to_chars,
)
from kitty.types import BridgeProtocol

__all__ = ["BridgeServer"]

logger = logging.getLogger(__name__)

# ── Crash handler state ────────────────────────────────────────────────────

_crash_handlers_installed = False


def _setup_crash_handlers(log_path: Path, *, state_path: str | None = None) -> None:
    # pragma: no mutate block
    """Install process-level crash handlers that write to *log_path*.

    Three layers, from most to least severe:

    1. **faulthandler** — dumps a Python traceback on ``SIGSEGV``,
       ``SIGABRT``, ``SIGBUS``, ``SIGFPE``.  The only way to get
       evidence of a C-level crash.

    2. **sys.excepthook** — catches unhandled Python exceptions that
       escape the event loop.  Logs at CRITICAL with full traceback,
       flushes log handlers, then calls ``sys.exit(1)``.

    3. **atexit** — canary entry that confirms the process reached
       the Python cleanup path (distinguishes a clean shutdown from
       a hard kill or lock-up).

    Args:
        log_path: Path to the crash log file.
        state_path: Optional bridge state file path.  If provided, an atexit
            handler is registered to remove the state file during crash cleanup,
            preventing stale PID files from persisting after a crash.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _crash_handlers_installed  # noqa: PLW0603
    if _crash_handlers_installed:
        return
    _crash_handlers_installed = True

    crash_logger = logging.getLogger("kitty.bridge")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # faulthandler: C-level crash tracebacks
    try:
        log_fd = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
        faulthandler.enable(file=log_fd, all_threads=True)
    except OSError:
        crash_logger.warning("Could not open log file for faulthandler: %s", log_path)

    # sys.excepthook: unhandled Python exceptions
    def _crash_excepthook(
        exc_type: type[BaseException], exc_value: BaseException, exc_tb: TracebackType | None
    ) -> NoReturn:
        crash_logger.critical(
            "Unhandled exception — process will exit. %s: %s\n%s",
            exc_type.__name__,
            exc_value,
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )
        logging.shutdown()
        sys.exit(1)

    sys.excepthook = _crash_excepthook

    # atexit: cleanup-path canary
    def _atexit_canary() -> None:
        crash_logger.info("Bridge process exiting.")

    atexit.register(_atexit_canary)

    # F50: Remove state file during crash cleanup so stale PID doesn't persist.
    # sys.exit(1) in the excepthook triggers atexit handlers, so this runs
    # during crash cleanup as well as normal shutdown.
    if state_path is not None:

        def _atexit_remove_state() -> None:
            try:
                from kitty.bridge.state import remove_state

                remove_state(state_path)
            except Exception:
                pass  # Best-effort — don't crash during crash cleanup

        atexit.register(_atexit_remove_state)


# ── Native passthrough format fallback ────────────────────────────────────


class InvalidMessagesRequest(ValueError):
    # pragma: no mutate block
    """Raised when an Anthropic-Messages request carries a shape the dialect does not permit.

    Carried out of :func:`_normalize_messages_request` so
    :meth:`BridgeServer._handle_messages` can answer with the endpoint's 400
    envelope.  Without a distinct type the handler's catch-all renders every
    one of these as a 500, which ``.system_design/TEST_SUITE.md`` §6.2.1
    forbids: the bridge must never return a server error for a client's
    malformed body.  Mirrors the ``InvalidResponsesRequest`` pattern at
    ``src/kitty/bridge/responses/translator.py``.
    """


class InvalidChatCompletionsRequest(ValueError):
    # pragma: no mutate block
    """Raised when a Chat-Completions request carries a shape the dialect does not permit.

    Same rationale as :class:`InvalidMessagesRequest`, for the
    ``/v1/chat/completions`` route.
    """


class InvalidGeminiRequest(ValueError):
    # pragma: no mutate block
    """Raised when a Gemini ``generateContent`` request carries a shape the dialect does not permit.

    Same rationale as :class:`InvalidMessagesRequest`, for the two Gemini
    routes (``/v1beta/...:generateContent`` and
    ``/v1beta/...:streamGenerateContent``).
    """


def _normalize_messages_request(body: object) -> dict:
    # pragma: no mutate block
    """Validate an Anthropic-Messages body shape at the trust boundary.

    The translator (and several helpers under
    :mod:`kitty.bridge.messages.translator`) iterate ``body["messages"]``
    and call ``.get(...)`` on each member. A string ``"messages"`` (or any
    non-list value) reaches those loops and the per-character ``.get``
    raises ``AttributeError`` -- a 500 the handler's catch-all renders.

    The same pattern applies to ``tools``: the translator iterates each
    tool and calls ``t["name"]``; a list (instead of dict) crashes with
    ``TypeError``. This guard mirrors :func:`kitty.bridge.responses.translator.normalize_responses_request`
    and runs **before** any translation, so the same body validates for both
    upstream bodies the bridge may build from it (§3.2.3).

    Args:
        body: The decoded inbound request body. Typed ``object`` because this
            is a trust boundary: the caller has decoded arbitrary JSON, and
            annotating ``dict`` would make the guard look unreachable to a
            type checker.

    Returns:
        The body, unchanged, so callers can pass the result straight to the
        translator.

    Raises:
        InvalidMessagesRequest: ``body`` is not a JSON object, or ``messages``
            is present and is not a list of objects, or ``tools`` is present
            and is not a list of objects.
    """
    if not isinstance(body, dict):
        raise InvalidMessagesRequest(f"Request body must be a JSON object, got {type(body).__name__}")
    # Both fields are required by the Anthropic Messages API contract; the
    # translator subscripts ``messages_request["model"]`` unguarded, so a
    # missing ``model`` would KeyError inside the handler's catch-all (500).
    if "model" not in body:
        raise InvalidMessagesRequest("'model' is required")
    if "messages" not in body:
        raise InvalidMessagesRequest("'messages' is required")
    if "messages" in body:
        messages = body["messages"]
        if not isinstance(messages, list):
            raise InvalidMessagesRequest(f"'messages' must be an array, got {type(messages).__name__}")
        for index, element in enumerate(messages):
            if not isinstance(element, dict):
                raise InvalidMessagesRequest(
                    f"'messages[{index}]' must be an object, got {type(element).__name__}"
                )
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list):
            raise InvalidMessagesRequest(f"'tools' must be an array, got {type(tools).__name__}")
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise InvalidMessagesRequest(
                    f"'tools[{index}]' must be an object, got {type(tool).__name__}"
                )
            # The translator subscripts ``t["name"]`` unguarded; a tool
            # object without ``name`` would KeyError inside the handler's
            # catch-all (500).
            if not isinstance(tool.get("name"), str) or not tool.get("name"):
                raise InvalidMessagesRequest(f"'tools[{index}].name' must be a non-empty string")
    return body


def _normalize_chat_completions_request(body: object) -> dict:
    # pragma: no mutate block
    """Validate a Chat-Completions body shape at the trust boundary.

    The CC compaction path iterates ``body["messages"]`` unguarded; a string
    here crashes inside ``_apply_compaction``. The guard runs before any
    bridge-side work that reads ``messages``.

    ``tools`` is deliberately **not** validated: the CC route passes tool
    definitions through to the upstream without iterating them (measured —
    non-array and non-object tool bodies answer 200 today), and the CC
    tool contract nests ``name`` under ``function``
    (``{"type": "function", "function": {"name": ...}}``), so a flat
    ``tool["name"]`` check of the kind ``_normalize_messages_request``
    performs would 400 every legitimate CC tool body. There is no measured
    CC tools 500 for a guard to prevent.

    Args:
        body: The decoded inbound request body. Typed ``object`` because
            arbitrary JSON.

    Returns:
        The body, unchanged.

    Raises:
        InvalidChatCompletionsRequest: ``body`` is not a JSON object, or
            ``messages`` is present and is not a list of objects.
    """
    if not isinstance(body, dict):
        raise InvalidChatCompletionsRequest(
            f"Request body must be a JSON object, got {type(body).__name__}"
        )
    if "messages" in body:
        messages = body["messages"]
        if not isinstance(messages, list):
            raise InvalidChatCompletionsRequest(
                f"'messages' must be an array, got {type(messages).__name__}"
            )
        for index, element in enumerate(messages):
            if not isinstance(element, dict):
                raise InvalidChatCompletionsRequest(
                    f"'messages[{index}]' must be an object, got {type(element).__name__}"
                )
    return body


def _normalize_gemini_request(body: object) -> dict:
    # pragma: no mutate block
    """Validate a Gemini ``generateContent`` body shape at the trust boundary.

    The Gemini translator iterates ``body["contents"]`` and calls
    ``.get(...)`` on each member; a string here iterates characters and the
    ``.get`` raises. The guard runs before the translator sees the body.

    KBR-288 widens the validation to every required-chain member on the
    Gemini request path (§12.3 of SYSTEM_DESIGN.md):

    * ``contents`` → ``parts`` → per-part ``text`` / ``functionCall`` /
      ``functionResponse`` shape and required-when-present name.
    * ``tools`` → per-tool ``functionDeclarations`` → per-declaration
      shape and required ``name``.

    The five shapes that were still 500-producing on ``main`` (the role
    unhashable lookup; non-string ``text`` in all three text branches;
    present-null and non-list ``functionDeclarations``; non-string text
    inside the tolerated ``systemInstruction`` envelope) are closed here
    or in ``GeminiTranslator._extract_text`` for the tolerated-envelope
    leaf. Optional top-level envelopes (``tools``, ``systemInstruction``,
    ``generationConfig``, ``toolConfig``) keep their tolerated disposition
    — a wrong-typed envelope is treated as absent, not 400.

    Args:
        body: The decoded inbound request body. Typed ``object`` because
            arbitrary JSON.

    Returns:
        The body, unchanged.

    Raises:
        InvalidGeminiRequest: ``body`` is not a JSON object, or
            ``contents`` / ``parts`` / per-part / per-tool /
            per-declaration shapes are wrong; or a present value on the
            required chain has a documented type that is violated. The
            message names the offending path (``contents[0].parts[1]``,
            ``tools[2].functionDeclarations[0].name``).
    """
    if not isinstance(body, dict):
        raise InvalidGeminiRequest(f"Request body must be a JSON object, got {type(body).__name__}")
    if "contents" in body:
        contents = body["contents"]
        if not isinstance(contents, list):
            raise InvalidGeminiRequest(f"'contents' must be an array, got {type(contents).__name__}")
        for index, element in enumerate(contents):
            if not isinstance(element, dict):
                raise InvalidGeminiRequest(
                    f"'contents[{index}]' must be an object, got {type(element).__name__}"
                )
            _validate_gemini_content(element, index)
    _validate_gemini_tools(body)
    return body


def _validate_gemini_content(content: dict, index: int) -> None:
    # pragma: no mutate block
    """Validate the required-chain members of one Gemini Content object.

    Helper for :func:`_normalize_gemini_request`. ``role`` is optional
    with a documented default of ``"user"``; when present it must be a
    string (KBR-288 — a non-string role is a malformed Content per the
    §12.3 required-shape policy). A present ``parts`` must be a list
    whose members are objects; a missing key is tolerated (the
    translator treats it as an empty parts list — no turn is
    manufactured), and a present non-list value or non-dict member is
    rejected (KBR-288).

    Args:
        content: The Gemini ``Content`` object (``contents[index]``);
            must already be a dict because ``_normalize_gemini_request``
            validated that.
        index: The position of *content* in the inbound ``contents``
            list, used only to name the offending path on error.

    Raises:
        InvalidGeminiRequest: ``content["role"]`` is present and not a
            string; or ``content["parts"]`` is present and not a list;
            or a member of ``content["parts"]`` is not a dict.
    """
    pfx = f"contents[{index}]"
    if "role" in content and not isinstance(content["role"], str):
        raise InvalidGeminiRequest(
            f"'{pfx}.role' must be a string, got {type(content['role']).__name__}"
        )
    if "parts" in content:
        parts = content["parts"]
        if not isinstance(parts, list):
            raise InvalidGeminiRequest(
                f"'{pfx}.parts' must be an array, got {type(parts).__name__}"
            )
        for part_index, part in enumerate(parts):
            if not isinstance(part, dict):
                raise InvalidGeminiRequest(
                    f"'{pfx}.parts[{part_index}]' must be an object, got {type(part).__name__}"
                )
            _validate_gemini_part(part, pfx, part_index)


def _validate_gemini_part(part: dict, content_pfx: str, part_index: int) -> None:
    # pragma: no mutate block
    """Validate a Gemini Part's required-when-present members.

    Helper for :func:`_validate_gemini_content`. ``text`` is a documented
    ``type: string`` member; a present-but-non-string value crashed the
    translator's join before KBR-288. ``functionCall`` and
    ``functionResponse`` are required-when-present: a non-dict or a dict
    without a string ``name`` was silently skipped before KBR-288, and
    the §12.3 required-shape policy tightens the silent skip to a 400.

    Args:
        part: The Gemini ``Part`` object (``contents[index].parts[index]``);
            must already be a dict because ``_validate_gemini_content``
            validated that.
        content_pfx: The path prefix naming *part* in error messages
            (e.g. ``"contents[0]"``).
        part_index: The position of *part* in the ``parts`` list, used
            only to name the offending path on error.

    Raises:
        InvalidGeminiRequest: ``part["text"]`` is present and not a
            string; or ``part["functionCall"]`` is present and not a
            dict, or a dict without a string ``name``; or
            ``part["functionResponse"]`` is present and not a dict, or a
            dict without a string ``name``.
    """
    pfx = f"{content_pfx}.parts[{part_index}]"
    if "text" in part and not isinstance(part["text"], str):
        raise InvalidGeminiRequest(
            f"'{pfx}.text' must be a string, got {type(part['text']).__name__}"
        )
    fc = part.get("functionCall")
    if "functionCall" in part:
        if not isinstance(fc, dict):
            raise InvalidGeminiRequest(
                f"'{pfx}.functionCall' must be an object, got {type(fc).__name__}"
            )
        if not isinstance(fc.get("name"), str):
            raise InvalidGeminiRequest(f"'{pfx}.functionCall.name' must be a string")
    fr = part.get("functionResponse")
    if "functionResponse" in part:
        if not isinstance(fr, dict):
            raise InvalidGeminiRequest(
                f"'{pfx}.functionResponse' must be an object, got {type(fr).__name__}"
            )
        if not isinstance(fr.get("name"), str):
            raise InvalidGeminiRequest(f"'{pfx}.functionResponse.name' must be a string")


def _validate_gemini_tools(body: dict) -> None:
    # pragma: no mutate block
    """Validate ``tools`` and its required-chain members.

    Helper for :func:`_normalize_gemini_request`. The ``tools`` envelope
    itself is optional (§12.3 tolerated: non-list means absent — the
    translator already returns ``[]`` for non-list). Inside a list, every
    Tool must be a dict, every declared ``functionDeclarations`` must be
    a list (the ``tool.get("functionDeclarations", [])`` default does not
    fire when the key is present-null, and ``for fd in None`` was a real
    fuzzer finding KBR-288 closed), and every declaration must be a
    dict with a string ``name`` (translator's silent-skip tightened per
    §12.3 — a silent drop inside a required chain is an I1 fidelity hit).

    Args:
        body: The validated Gemini request body (a dict); only
            ``body["tools"]`` is consulted.

    Raises:
        InvalidGeminiRequest: ``body["tools"]`` is a list and one of
            its members is not a dict; or a member's ``functionDeclarations``
            is present and not a list; or a declaration is not a dict,
            or a dict without a string ``name``.
    """
    if "tools" not in body:
        return
    tools = body["tools"]
    if not isinstance(tools, list):
        return  # tolerated: optional envelope, non-list = absent
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise InvalidGeminiRequest(
                f"'tools[{index}]' must be an object, got {type(tool).__name__}"
            )
        if "functionDeclarations" not in tool:
            continue
        fds = tool["functionDeclarations"]
        if not isinstance(fds, list):
            raise InvalidGeminiRequest(
                f"'tools[{index}].functionDeclarations' must be an array, got {type(fds).__name__}"
            )
        for fd_index, fd in enumerate(fds):
            if not isinstance(fd, dict):
                raise InvalidGeminiRequest(
                    f"'tools[{index}].functionDeclarations[{fd_index}]' must be an object, got {type(fd).__name__}"
                )
            if not isinstance(fd.get("name"), str):
                raise InvalidGeminiRequest(
                    f"'tools[{index}].functionDeclarations[{fd_index}].name' must be a string"
                )


def _has_tool_use_blocks(body: dict) -> bool:
    # pragma: no mutate block
    """Return True if any message in *body* uses Anthropic-format ``tool_use`` content blocks.

    When a native-passthrough provider forwards an Anthropic Messages body,
    Chat-Completions-only upstreams may reject ``tool_use`` blocks with
    ``400 "unknown variant 'tool_use'"``.  This helper lets the bridge
    detect such bodies before or after the upstream rejects them.
    """
    for msg in body.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return True
    return False


def _assistant_native_tool_use_ids(msg: dict) -> list[str]:
    # pragma: no mutate block
    """Return ``tool_use`` ids from an Anthropic-native assistant message.

    In native passthrough, an assistant turn's tool calls live as
    ``{"type": "tool_use", "id": ...}`` blocks inside the ``content`` list
    (not a Chat-Completions ``tool_calls`` field). This extracts every such
    id so grouping and pairing validation can treat the turn atomically.

    Args:
        msg: A single conversation message.

    Returns:
        The list of ``tool_use`` ids on the message (empty for non-assistant
        or non-list content).
    """
    if msg.get("role") != "assistant":
        return []
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    ids: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            tid = block.get("id")
            if tid:
                ids.append(tid)
    return ids


def _user_native_tool_result_ids(msg: dict) -> list[str]:
    # pragma: no mutate block
    """Return ``tool_use_id`` values from ``tool_result`` blocks on a native user message.

    In native passthrough, tool results are ``{"type": "tool_result",
    "tool_use_id": ...}`` blocks on the ``user`` message that follows the
    assistant turn (not a separate ``role == "tool"`` message).

    Args:
        msg: A single conversation message.

    Returns:
        The list of ``tool_use_id`` values on the message (empty for
        non-user or non-list content).
    """
    if msg.get("role") != "user":
        return []
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    ids: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            tid = block.get("tool_use_id")
            if tid:
                ids.append(tid)
    return ids


def _user_has_tool_result(msg: dict) -> bool:
    # pragma: no mutate block
    """Return True if a native user message carries at least one ``tool_result`` block."""
    return bool(_user_native_tool_result_ids(msg))


def _drop_orphan_response_outputs(items: list) -> tuple[list, list]:
    # pragma: no mutate block
    """Split a Responses ``input`` array into kept items and orphan outputs.

    The Responses-shape pairing rule, mirroring
    :meth:`BridgeServer._validate_tool_call_pairing`'s Chat-Completions half: a
    ``function_call_output`` survives only when a **preceding**
    ``function_call`` declared its ``call_id`` — an output before its call is
    an orphan, and a missing or falsy ``call_id`` is undeclared. Everything
    else passes through in order.

    Args:
        items: The Responses ``input`` items.

    Returns:
        A ``(kept, dropped_ids)`` pair; ``kept`` preserves the input order.
    """
    seen_call_ids: set = set()
    kept: list = []
    dropped_ids: list = []
    for item in items:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id")
            if call_id:
                seen_call_ids.add(call_id)
            kept.append(item)
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if call_id and call_id in seen_call_ids:
                kept.append(item)
            else:
                dropped_ids.append(call_id)
        else:
            kept.append(item)
    return kept, dropped_ids


def _is_tool_use_format_error(status: int, body: object) -> bool:
    # pragma: no mutate block
    """Return True if the upstream error indicates a tool_use format mismatch.

    Detects these patterns across multiple provider error formats:
    - ``"unknown variant 'tool_use', expected 'text'"`` (serde deserialization)
    - ``"tool call result does not follow tool call"`` (Anthropic validation)
    - ``code 2013`` with ``"tool call result"`` (older MiniMax wording)
    - ``"tool result's tool id(...) not found"`` / ``"tool result not found"``
      (current MiniMax wording, code 2013) — emitted when a ``tool_result``
      block references a ``tool_use_id`` whose ``tool_use`` was dropped,
      e.g. by compaction on a native-passthrough provider.

    The MiniMax match keys on the phrase ``"tool result"`` plus
    ``"not found"`` rather than the bare numeric ``2013``: a 4-digit
    substring can appear in unrelated error bodies (timestamps, token
    counts, model names), so matching the phrase avoids false positives
    while still covering every provider variant of this failure mode.

    Only matches 400-level status codes (client errors).
    """
    if status < 400 or status >= 500:
        return False

    searchable = str(body).lower()
    return (
        ("tool call result" in searchable and "does not follow tool call" in searchable)
        or ("unknown variant" in searchable and "tool_use" in searchable)
        or ("tool result" in searchable and "not found" in searchable)
    )


# Token pairs that identify a thinking round-trip rejection.  Both tokens of a
# pair must be present, which keeps the bare words "thinking" and "missing"
# from matching unrelated 4xx bodies.
_THINKING_ROUNDTRIP_PATTERNS: tuple[tuple[str, ...], ...] = (
    # DeepSeek, both dialects: "The `content[].thinking` / `reasoning_content`
    # in the thinking mode must be passed back to the API."
    ("thinking mode", "must be passed back"),
    # Kimi's wording for the same contract: "thinking is enabled but
    # reasoning_content is missing in assistant tool call message".  The second
    # token carries "in assistant" because gateways echo the offending request
    # inside the error body, where a bare "reasoning_content" plus a bare
    # "missing" ("missing required parameter") would collide.
    ("reasoning_content", "is missing in assistant"),
)

# The empty carrier that satisfies a thinking round-trip contract on the
# Anthropic-shaped wire.  Copied per use so callers cannot alias it.
_THINKING_CARRIER_BLOCK = {"type": "thinking", "thinking": ""}


def _is_thinking_roundtrip_error(status: int, body: object) -> bool:
    # pragma: no mutate block
    """Return True if the upstream rejected the transcript's thinking round-trip.

    Providers whose thinking mode is stateful across tool calls (DeepSeek,
    Kimi) require every assistant turn of a replayed transcript to carry the
    reasoning the model produced — a ``thinking`` content block on an
    Anthropic-shaped endpoint, a ``reasoning_content`` field on a Chat
    Completions one.  A transcript whose assistant turns were authored by a
    provider that emits neither cannot satisfy that contract, which is what a
    mid-conversation failover across provider families produces.

    This is a rejection of the request the bridge built, not evidence that the
    backend is unwell, so the caller repairs and retries the same backend
    rather than failing over.  See
    :func:`_repair_thinking_roundtrip`.

    Only 4xx statuses match: the same wording arriving with a 5xx is a backend
    fault and is already covered by the retryable-status path.

    Args:
        status: The upstream HTTP status code.
        body: The upstream error body, as text or as a parsed dict.

    Returns:
        True when the body states that thinking-mode reasoning must be passed
        back, False otherwise.
    """
    if status < 400 or status >= 500:
        return False
    if body is None:
        return False

    searchable = str(body).lower()
    return any(all(token in searchable for token in tokens) for tokens in _THINKING_ROUNDTRIP_PATTERNS)


def _with_thinking_carrier(msg: dict, *, native: bool) -> dict | None:
    # pragma: no mutate block
    """Return a copy of an assistant message carrying the thinking carrier.

    Adds the empty carrier the target's thinking mode requires: a leading
    ``{"type": "thinking", "thinking": ""}`` content block on the Anthropic
    wire, a ``reasoning_content`` field on the Chat Completions wire.  The
    block goes first because the Messages API requires reasoning to precede
    text in an assistant turn.

    Returns ``None`` — meaning "already satisfied, nothing to do" — for a
    message that carries a thinking block or a ``reasoning_content`` already,
    and for one whose ``content`` is neither a list nor a string, which is not
    a shape the carrier can be attached to.  That is what makes the repair
    converge: the caller retries only on a change, so a message reported as
    changed on every pass would retry forever.

    On the Chat Completions side the test is ``is None`` rather than the
    ``not in`` used by :meth:`ProviderAdapter._inject_empty_reasoning_content`.
    The two are deliberately different: that helper runs proactively during
    serialization, while this one runs after it and must treat an explicit
    ``None`` as still needing repair, yet leave an already-written ``""``
    alone.  Do not unify them — convergence depends on this asymmetry.

    Args:
        msg: The assistant message to inspect. Never modified.
        native: True when the enclosing body is an Anthropic Messages body,
            False when it is a Chat Completions body.

    Returns:
        A new message dict with the carrier added, or None when the message
        already satisfies the contract or cannot carry one.
    """
    if not native:
        if msg.get("reasoning_content") is not None:
            return None
        return {**msg, "reasoning_content": ""}

    content = msg.get("content")
    if isinstance(content, list):
        if any(isinstance(block, dict) and block.get("type") == "thinking" for block in content):
            return None
        return {**msg, "content": [dict(_THINKING_CARRIER_BLOCK), *content]}

    if isinstance(content, str):
        # A string-content turn needs the block form to carry thinking; the
        # text survives as an explicit text block.
        blocks: list[dict] = [dict(_THINKING_CARRIER_BLOCK)]
        if content:
            blocks.append({"type": "text", "text": content})
        return {**msg, "content": blocks}

    return None


# Token pairs that identify Anthropic rejecting a thinking block's signature: a block
# with none ("thinking.signature: Field required") or one that no longer verifies,
# including the prefix check's "bound to a different conversation" (KBR-238).  Both
# tokens must be present so a bare "signature" in an unrelated 400 does not match.
_THINKING_SIGNATURE_PATTERNS: tuple[tuple[str, ...], ...] = (
    (".thinking.signature", "field required"),
    ("invalid `signature`", "`thinking` block"),
)


def _is_thinking_signature_error(status: int, body: object) -> bool:
    # pragma: no mutate block
    """Return True if Anthropic rejected a thinking block's signature in the transcript.

    api.anthropic.com verifies every ``thinking`` block it is sent back: a block
    without a signature, with an altered one, or — under the prefix check — after
    an edited earlier message is refused with a 400.  Kitty produces all three:
    the translator drops signatures, P5e and the issue-#32 carrier inject unsigned
    blocks, and compaction edits the signed prefix.  Like
    :func:`_is_thinking_roundtrip_error`, this is a rejection of the request the
    bridge built, so the caller strips thinking and retries the same backend
    instead of failing over (see :func:`_strip_thinking_blocks`).

    The patterns are the texts the API returned when probed live on 2026-09-13.
    Only 4xx statuses match: the same words with a 5xx are a backend fault.

    Args:
        status: The upstream HTTP status code.
        body: The upstream error body, as text or as a parsed dict.

    Returns:
        True when the body reports a missing or invalid thinking signature.
    """
    if status < 400 or status >= 500 or body is None:
        return False
    searchable = str(body).lower()
    return any(all(token in searchable for token in tokens) for tokens in _THINKING_SIGNATURE_PATTERNS)


# The block Anthropic names first when it rejects a thinking signature, e.g.
# "messages.3.content.0: Invalid `signature` ...": only the message index is used.
_THINKING_REJECTION_PATH = re.compile(r"messages\.(\d+)\.content\.\d+")

# Strips one request may make against one serialized body: two targeted, then everything.
_MAX_THINKING_STRIPS = 3


def _strip_thinking_blocks(body: dict, *, through_message: int | None = None) -> bool:
    # pragma: no mutate block
    """Remove ``thinking`` and ``redacted_thinking`` blocks that Anthropic will not verify.

    With ``through_message`` unset every such block goes: the recovery
    Anthropic's docs name for a signature rejection.  With it set, only the blocks
    in ``messages[0..through_message]`` go, plus any ``thinking`` block that has no
    signature at all wherever it sits.  That keeps the reasoning the model produced
    after kitty's last history edit: removing thinking from the *front* of the
    history leaves later blocks valid, which a live probe on ``claude-fable-5-1``
    confirmed on 2026-09-13, whereas re-sending the broken block fails the whole
    request.  An unsigned block is invalid by construction, so it is removed in
    one pass instead of costing one rejected round-trip per turn.

    A turn left with nothing keeps ``content: []``, which the API accepts: dropping
    it would merge two user turns and edit the history further.  Message indices
    therefore never shift, so a later rejection's path still names the same turn.

    Copy-on-write, for the reason :func:`_repair_thinking_roundtrip` gives:
    ``translate_to_upstream`` shares ``messages`` with ``cc_request``, so editing a
    message in place would reach the request the next attempt re-serializes.

    Args:
        body: The outgoing Anthropic Messages body. Its ``messages`` key is
            rebound when anything changes; the original list and messages are untouched.
        through_message: The index of the last message whose thinking is removed,
            or ``None`` to remove every thinking block.

    Returns:
        True if at least one block was removed.  The caller retries only then.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False

    stripped = messages.copy()
    changed = False
    for index, msg in enumerate(messages):
        # Only assistant turns ever carry these blocks, so no role test is needed.
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        in_range = through_message is None or index <= through_message
        kept = [block for block in msg["content"] if not _is_unverifiable_thinking(block, in_range=in_range)]
        if len(kept) != len(msg["content"]):
            stripped[index] = {**msg, "content": kept}
            changed = True
    if changed:
        body["messages"] = stripped
    return changed


def _strip_thinking_not_issued(body: dict, issued: set[str]) -> bool:
    # pragma: no mutate block
    """Remove reasoning Anthropic did not issue through this bridge, keeping what it did.

    A mixed pool's history holds blocks other members signed, which Anthropic
    refuses, next to blocks it signed itself. Removing only the former keeps the
    model's fresh reasoning on later turns, the reason :func:`_strip_thinking_blocks`
    is targeted (``TEST_SUITE.md`` M17). A block signed in an earlier bridge is
    indistinguishable from a foreign one and goes too, and so does every
    ``redacted_thinking`` block, which carries no signature to recognise.
    Copy-on-write, with message indices preserved, for the reasons that function gives.

    Args:
        body: The outgoing Messages body. Its ``messages`` key is rebound when
            anything changes; the original list and messages are untouched.
        issued: Signatures Anthropic returned through this bridge.

    Returns:
        True if at least one block was removed.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    stripped = messages.copy()
    changed = False
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        kept = [
            block
            for block in msg["content"]
            if not (
                isinstance(block, dict)
                and block.get("type") in ("thinking", "redacted_thinking")
                and not (isinstance(block.get("signature"), str) and block["signature"] in issued)
            )
        ]
        if len(kept) != len(msg["content"]):
            stripped[index] = {**msg, "content": kept}
            changed = True
    if changed:
        body["messages"] = stripped
    return changed


def _anthropic_sse_signature(line: bytes) -> str | None:
    # pragma: no mutate block
    """Read the thinking signature one relayed SSE line carries, if any.

    Args:
        line: One raw SSE line from the upstream stream.

    Returns:
        The signature of a ``signature_delta`` event, otherwise ``None``.
    """
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return None
    try:
        event = json.loads(stripped[5:])
    except ValueError:
        return None
    delta = event.get("delta") if isinstance(event, dict) else None
    if isinstance(delta, dict) and delta.get("type") == "signature_delta":
        signature = delta.get("signature")
        return signature if isinstance(signature, str) and signature else None
    return None


def _is_unverifiable_thinking(block: object, *, in_range: bool) -> bool:
    # pragma: no mutate block
    """Return whether a content block is thinking the strip must remove.

    Args:
        block: One content block of a message.
        in_range: Whether the block's message lies within the range being stripped.

    Returns:
        True for any thinking or redacted-thinking block in range, and for a
        ``thinking`` block without a signature anywhere.
    """
    if not isinstance(block, dict) or block.get("type") not in ("thinking", "redacted_thinking"):
        return False
    return in_range or (block.get("type") == "thinking" and not block.get("signature"))


def _recover_rejected_thinking(body: dict, error_body: object, strips_done: int) -> bool:
    # pragma: no mutate block
    """Strip the thinking a signature rejection names, escalating to every block on the last try.

    The first two strips are targeted at the message the rejection names (see
    :func:`_strip_thinking_blocks`); the third removes everything, so a history
    with several broken turns still converges, and nothing further is attempted.
    A rejection whose body names no path, or a targeted strip that finds nothing
    to remove, falls back to removing everything at once.

    Args:
        body: The outgoing Anthropic Messages body, edited as :func:`_strip_thinking_blocks` describes.
        error_body: The upstream rejection, as text or a parsed dict.
        strips_done: Strips already made against this same body.

    Returns:
        True when blocks were removed and the caller should retry the same backend.
    """
    if strips_done >= _MAX_THINKING_STRIPS:
        return False
    match = _THINKING_REJECTION_PATH.search(str(error_body))
    if (
        match is not None
        and strips_done < _MAX_THINKING_STRIPS - 1
        and _strip_thinking_blocks(body, through_message=int(match.group(1)))
    ):
        return True
    return _strip_thinking_blocks(body)


# The upstream's own parser naming the block as the variant it refused. ``\W*`` spans the
# quoting, which differs by dialect and JSON escaping; a block listed after "expected one
# of" is one the upstream accepts, so it must not match.
_REDACTED_THINKING_UNSUPPORTED = re.compile(r"unknown variant\W*redacted_thinking\b")


def _is_redacted_thinking_unsupported_error(status: int, body: object) -> bool:
    # pragma: no mutate block
    """Return True if the upstream refused a request for carrying ``redacted_thinking``.

    Some Anthropic-compatible endpoints implement ``thinking`` but not
    ``redacted_thinking``, and their parser refuses the whole request. See
    ``SYSTEM_DESIGN.md`` section 18. Only 4xx statuses match: the same words
    with a 5xx are a backend fault.

    Args:
        status: The upstream HTTP status code.
        body: The upstream error body, as text or as a parsed dict.

    Returns:
        True when the body names ``redacted_thinking`` as the rejected variant.
    """
    if status < 400 or status >= 500 or body is None:
        return False
    return _REDACTED_THINKING_UNSUPPORTED.search(str(body).lower()) is not None


def _strip_redacted_thinking_blocks(body: dict) -> bool:
    # pragma: no mutate block
    """Remove every ``redacted_thinking`` block from an outgoing Anthropic Messages body.

    Unlike :func:`_strip_thinking_blocks` this keeps ``thinking``: the upstreams
    this serves accept it, and some require it back. A turn left with nothing
    keeps ``content: []`` so message indices never shift, and the edit is
    copy-on-write for the reason :func:`_repair_thinking_roundtrip` gives.

    Args:
        body: The outgoing body. Its ``messages`` key is rebound when anything
            changes; the original list and messages are untouched.

    Returns:
        True if at least one block was removed. The caller retries only then.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False

    stripped = messages.copy()
    changed = False
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        kept = [
            block
            for block in msg["content"]
            if not (isinstance(block, dict) and block.get("type") == "redacted_thinking")
        ]
        if len(kept) != len(msg["content"]):
            stripped[index] = {**msg, "content": kept}
            changed = True
    if changed:
        body["messages"] = stripped
    return changed


def _route_model(cc_request: dict) -> str:
    # pragma: no mutate block
    """Return the model every routing decision for this request must read.

    One question — "which model is this request for?" — kept in one place. On
    the bridge's side the upstream **path**, the auth **scheme**, the
    thinking-repair carrier's dialect and whether a Messages stream is forwarded
    (:meth:`BridgeServer._serves_messages_wire`) all read it; on the adapter's side
    ``translate_to_upstream`` reads the same key directly, because
    ``kitty.providers`` cannot import from ``kitty.bridge``. Keeping those two
    halves on one string is what this function is for.

    It must be ``cc_request["model"]`` and not
    :attr:`BridgeServer._active_model`, because only the former has been through
    :meth:`BridgeServer._normalize_model` — the profile-model override followed
    by the adapter's ``normalize_model_name``. Reading the raw profile model
    instead sent an Anthropic Messages body to a Chat Completions path under
    Bearer auth whenever a profile carried a provider prefix, and resolved the
    adapter's default route for every model when a backend had no profile model
    at all (KBR-127; the body half was KBR-7).

    Args:
        cc_request: The request, already normalized by
            :meth:`BridgeServer._normalize_model` for the selected backend.

    Returns:
        The normalized model name, or ``""`` when the request carries none
        usable — the fallback ``_active_model or ""`` produced for the same
        input, so a malformed request still takes the default route and
        collects the provider's error rather than a 500 from the bridge.
    """
    # Not `.get("model", "")`: nothing validates the field, so `null` and
    # non-strings reach here and the getter's default covers neither.
    model = cc_request.get("model")
    return model if isinstance(model, str) else ""


def _repair_thinking_roundtrip(body: dict, *, wire_shape: WireShape) -> bool:
    # pragma: no mutate block
    """Give every assistant turn the thinking carrier its target requires.

    Repairs the transcript so a backend enforcing a thinking round-trip
    contract accepts a history authored by a different provider.  An **empty**
    carrier is used: the reasoning of the previous provider's turns is not
    available and inventing one would put words in the model's mouth, whereas
    an empty carrier satisfies the contract without adding content the model
    never produced.

    Operates on the **serialized upstream body**, never on ``cc_request``.
    That placement is what makes the repair per-backend: a later failover
    re-serializes ``cc_request`` from scratch, so the carrier does not travel
    to a sibling backend that never asked for it (and would reject a
    fabricated, signature-less ``thinking`` block).  It also lets the repair
    see carriers the provider adapter injected during serialization — Kimi,
    Z.AI and custom-OpenAI already add ``reasoning_content`` in
    :meth:`translate_to_upstream` — so it reports "no change" instead of
    retrying a byte-identical request.

    The dialect is passed in rather than inferred, because
    ``{"role": "assistant", "content": "..."}`` is valid in multiple dialects
    and guessing would silently write the wrong carrier for one of them.  It
    must come from :meth:`ProviderAdapter.upstream_wire_shape_for_model`,
    asked with the model the body was serialized for — not from the bare
    property, which on a model-routing adapter answers only for the default
    route (KBR-7), and not from ``_native_messages_request`` — see
    :meth:`BridgeServer._upstream_body_for`.

    KBR-137 widened the dialect from a boolean to :class:`WireShape`.  Only
    the two dialects that already define a carrier are rewritten here:
    :attr:`WireShape.MESSAGES` (an Anthropic ``thinking`` content block) and
    :attr:`WireShape.CHAT_COMPLETIONS` (a ``reasoning_content`` field).  The
    other two return ``False`` without touching the body — the carrier
    semantics on an OpenAI Responses body (``reasoning`` items) or a
    Converse body is a different operation this function does not implement,
    and a caller must not add such a backend to
    ``_thinking_repair_backends`` for want of a carrier it cannot write.

    Changed messages are **copied**, not edited in place, and ``messages`` is
    replaced with a new list.  ``translate_to_upstream`` returns a shallow copy
    whose ``messages`` list is ``cc_request``'s own, so editing a message would
    reach back into the request that the next attempt re-serializes.

    Per-message rewriting lives in :func:`_with_thinking_carrier`.

    Args:
        body: The outgoing upstream body.  Its ``messages`` key is rebound when
            anything changes; the original list and its messages are untouched.
        wire_shape: The dialect ``body`` is written in —
            :attr:`WireShape.MESSAGES` for an Anthropic Messages body,
            :attr:`WireShape.CHAT_COMPLETIONS` for a Chat Completions body.
            Any other value leaves ``body`` unchanged.

    Returns:
        True if at least one assistant message was changed.  The caller must
        only retry when this is True — a False means the transcript already
        satisfies the contract and the rejection has another cause.
    """
    # The two dialects this function can write a carrier for.  Responses and
    # Converse bodies return False below — the honest answer, since no carrier
    # shape is defined for them.
    if wire_shape is WireShape.MESSAGES:
        native = True
    elif wire_shape is WireShape.CHAT_COMPLETIONS:
        native = False
    else:
        return False

    messages = body.get("messages")
    if not isinstance(messages, list):
        return False

    repaired = messages.copy()
    changed = False
    for index, msg in enumerate(messages):
        # The contract binds assistant turns only.
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        carrier = _with_thinking_carrier(msg, native=native)
        if carrier is not None:
            repaired[index] = carrier
            changed = True

    if changed:
        body["messages"] = repaired
    return changed


def _normalize_cc_stop(cc_request: dict) -> None:
    # pragma: no mutate block
    """Rewrite a string ``stop`` into the single-item list form, in place.

    OpenAI's ``StopConfiguration`` declares ``stop`` as ``oneOf`` a string or an
    array of one to four strings, which makes ``"END"`` and ``["END"]`` **the
    same request**.  Every wire kitty writes downstream takes only the array
    form: Anthropic declares ``Array<string>``, Converse a list, Ollama an
    array.  Normalising here means those three never have to ask.

    **Call this at the ingress, before the body forks.** The same field-form
    question was answered late and partially once before, in the Responses
    ``input`` family, and the second path then shipped the user's text as a list
    of its own letters (KBR-144); ``normalize_responses_request`` exists for
    that reason and this is its Chat Completions twin.  Three copies of the wrap
    at the three rebuild seams would be the same drift that lost
    ``stop_sequences`` in the first place -- see KBR-178.

    An **empty** string is deliberately left alone: wrapping it yields ``[""]``,
    which Bedrock rejects (``NonEmptyString``) and which could never match
    anything.  It is falsy, so the seams omit it -- the same rule as ``[]``.

    Args:
        cc_request: A Chat Completions request dict, mutated in place.

    Returns:
        None. The dict is modified in place, matching ``_normalize_model``.
    """
    # Guarded on truth, not type alone: an empty string must stay a falsy value
    # the seams drop, rather than become a stop sequence that cannot match.
    stop = cc_request.get("stop")
    if isinstance(stop, str) and stop:
        cc_request["stop"] = [stop]


def _convert_native_to_cc_format(body: dict) -> dict:
    # pragma: no mutate block
    """Convert an Anthropic Messages body to Chat Completions format.

    Handles:
    - ``system`` → ``{"role": "system", "content": "..."}``
    - ``content`` blocks → plain strings / null
    - ``tool_use`` → ``tool_calls``
    - ``tool_result`` → ``{"role": "tool", ...}``
    - ``image`` blocks → CC ``image_url`` parts, ``document`` blocks → the
      internal ``_documents`` key (KBR-222), through the translator's shared
      user-content builder
    - Anthropic ``tools`` → CC-format tools
    - Preserves model, stream, max_tokens, temperature, top_p
    - ``stop_sequences`` → ``stop``, and ``top_k`` → the internal ``_top_k``
    - ``tool_choice`` and ``metadata``, through the translator's own helper

    This is a subset of what ``MessagesTranslator.translate_request`` does.
    A standalone function is used here so the fallback path has no dependency
    on translator state (tool call buffers, thinking warnings, etc.).
    """
    messages: list[dict] = []
    # KBR-222: document blocks collected across the conversation, published on
    # ``_documents`` below so the Anthropic adapters restore them on the retry.
    documents: list[dict] = []

    # System prompt → system message.  The original value rides the internal
    # `_anthropic_system` key verbatim (KBR-228 part B), exactly as in
    # MessagesTranslator.translate_request — this is the second Messages → CC
    # converter, and the Anthropic adapters restore it on the retry.
    carried_system = body.get("system")
    system = body.get("system")
    if system:
        if isinstance(system, list):
            parts = []
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
            system_text = "\n".join(parts)
        else:
            system_text = str(system)
        if system_text:
            messages.append({"role": "system", "content": system_text})

    # Messages
    for msg in body.get("messages") or []:
        role = msg.get("role", "")
        content = msg.get("content")

        if role == "assistant" and isinstance(content, list):
            text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]
            tool_use_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            # KBR-228 part B: the signed originals ride the message verbatim,
            # as in MessagesTranslator.translate_request.
            carried_blocks = [
                dict(b)
                for b in content
                if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")
            ]

            # KBR-296: among the joined text blocks, the LAST marked one's
            # breakpoint is carried — the latest breakpoint is the effective
            # cache write, and Claude Code marks one breakpoint per text run
            # today, so this is a no-op for the common case and a strict
            # superset for the rare multi-marked case. The rebuild expresses
            # one text block; a first-wins or any-breakpoint reading would
            # cache a shorter prefix than the agent asked for.
            text_cc = next(
                (
                    b["cache_control"]
                    for b in reversed(text_blocks)
                    if isinstance(b, dict) and b.get("cache_control") is not None
                ),
                None,
            )

            if tool_use_blocks:
                text = "\n".join(b.get("text", "") for b in text_blocks) if text_blocks else None
                cc_msg: dict = {"role": "assistant", "content": text or None}
                cc_msg["tool_calls"] = [
                    {
                        "id": tu.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tu.get("name", ""),
                            "arguments": json.dumps(tu.get("input", {}), ensure_ascii=False),
                        },
                    }
                    for tu in tool_use_blocks
                ]
                # KBR-296: per-tool_use breakpoints ride an index-keyed
                # message-level carriage; ``_translate_assistant_msg`` reads
                # them back onto the rebuilt ``tool_use`` blocks.
                tool_call_cache_controls = {
                    idx: tu["cache_control"]
                    for idx, tu in enumerate(tool_use_blocks)
                    if isinstance(tu, dict) and tu.get("cache_control") is not None
                }
                if tool_call_cache_controls:
                    cc_msg["_tool_call_cache_controls"] = tool_call_cache_controls
                # KBR-296: the joined text block's breakpoint rides the
                # message-level ``_cache_control`` carriage — attached only
                # when text survives the rebuild (a non-empty join).
                if text and text_cc is not None:
                    cc_msg["_cache_control"] = text_cc
                if carried_blocks:
                    cc_msg["_thinking_blocks"] = carried_blocks
                messages.append(cc_msg)
                continue

            # Text-only content — flatten to string
            text = "\n".join(b.get("text", "") for b in text_blocks)
            text_only = {**msg, "content": text or None}
            if text and text_cc is not None:
                text_only["_cache_control"] = text_cc
            if carried_blocks:
                text_only["_thinking_blocks"] = carried_blocks
            messages.append(text_only)
            continue

        if role == "user" and isinstance(content, list):
            tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            others = [b for b in content if not (isinstance(b, dict) and b.get("type") == "tool_result")]

            # KBR-222: the retry owes hop 1's non-text mappings -- KBR-178's
            # lesson, a mapping hop 1 learns and the fallback misses is lost
            # again on this exact path. The shared builder emits text and
            # images and collects documents; placement keeps the fallback's
            # text-first order. KBR-296: the M9 path opts into the part-level
            # ``cache_control`` carriage; hop 1 keeps the default (its drops
            # stay M16-claimed until the KBR-258/KBR-263 product halves).
            if others:
                messages.append(build_user_content_message(others, documents, carry_cache_control=True))

            for tr in tool_results:
                result_content = tr.get("content", "")
                # KBR-296: list-form content is forwarded verbatim, as
                # MessagesTranslator does — flattening it to a string here
                # is what defeated hop 1's KBR-198/KBR-199 nested
                # preservation, losing any breakpoint on an inner block.
                # Chat Completions accepts a content array on a tool
                # message, and ``AnthropicAdapter._tool_result_block``
                # passes it through verbatim on the rebuild.
                tool_msg: dict = {
                    "role": "tool",
                    "tool_call_id": tr.get("tool_use_id", ""),
                    "content": result_content if isinstance(result_content, (str, list)) else str(result_content or ""),
                }
                # KBR-296: the tool_result block's own breakpoint rides the
                # internal ``_cache_control`` key; ``_tool_result_block``
                # restores it onto the rebuilt block.
                if tr.get("cache_control") is not None:
                    tool_msg["_cache_control"] = tr["cache_control"]
                messages.append(tool_msg)

            # A turn with no blocks at all keeps the pre-KBR-222 verbatim
            # passthrough: M17's stripping leaves ``content: []`` behind and
            # counts on message indices not moving.
            if not others and not tool_results:
                messages.append(msg)
            continue

        # String content or any other role — pass through
        if isinstance(content, str):
            messages.append(msg)
        elif isinstance(content, list):
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            messages.append({**msg, "content": "\n".join(texts) if texts else ""})
        else:
            messages.append(msg)

    result: dict = {
        "model": body.get("model", ""),
        "messages": messages,
        "stream": body.get("stream", False),
    }

    # KBR-222: the retry's documents ride the same internal key hop 1 uses.
    if documents:
        result["_documents"] = documents

    # KBR-228 part B: the verbatim system carriage, mirroring the translator.
    if carried_system:
        result["_anthropic_system"] = carried_system

    if "max_tokens" in body:
        result["max_tokens"] = body["max_tokens"]

    # KBR-296: the agent's top-level automatic-caching form rides on the
    # internal ``_cache_control`` key, restored by ``AnthropicAdapter
    # .translate_to_upstream`` onto the rebuilt Anthropic body. The same
    # value already reached the upstream on attempt 0 (native passthrough
    # ships the raw body verbatim), so the retry cannot newly 400 —
    # attempt-0 parity, no gating.
    if body.get("cache_control") is not None:
        result["_cache_control"] = body["cache_control"]

    if "tools" in body:
        result["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in body["tools"]
        ]
        # KBR-296: per-tool ``cache_control`` breakpoints ride on the internal
        # ``_tool_cache_controls`` dict, **name-keyed** to align with the
        # register's P30 vocabulary (``conversation.tools[<name>].cache_control``)
        # and to survive any future normalisation that reorders tools. The
        # adapter's ``_translate_tools`` looks up by ``func.get("name")``.
        tool_cache_controls: dict[str, dict] = {}
        for t in body["tools"]:
            if isinstance(t, dict) and t.get("cache_control") is not None:
                tool_cache_controls[t.get("name", "")] = t["cache_control"]
        if tool_cache_controls:
            result["_tool_cache_controls"] = tool_cache_controls

    for key in ("temperature", "top_p"):
        if key in body:
            result[key] = body[key]

    # KBR-178: this converter is a second Messages -> CC hop, so it owes the
    # same two mappings as MessagesTranslator.translate_request.  Without them
    # the tool_use retry re-drops the stop sequences the first hop carried --
    # on exactly the Anthropic-family adapters that fix exists to serve.
    stop_sequences = body.get("stop_sequences")
    if stop_sequences:
        result["stop"] = stop_sequences

    if body.get("top_k") is not None:
        result["_top_k"] = body["top_k"]

    # KBR-214: the same helper as hop 1, deliberately -- a second copy of the
    # value table is the drift that lost KBR-178's field on this retry path.
    carry_tool_choice_and_metadata(body, result)

    return result


# Debug log file for tracing bridge requests/responses
_DEBUG_LOG_DIR = Path.home() / ".cache" / "kitty"
_DEBUG_LOG_PATH = _DEBUG_LOG_DIR / "bridge.log"

_MAX_RETRIES = 3
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

# Provider error codes that indicate a permanent failure for this request.
# Even when returned with a 5xx status, these should not be retried.
_NON_RETRYABLE_ERROR_CODES = frozenset(
    {
        "1211",  # Z.AI: Unknown Model
        "1261",  # Z.AI: Prompt exceeds max length (context too large)
        "2013",  # Minimax: Context window too large OR tool-call validation
        # failure (e.g. "tool call result does not follow tool call").
        # The 2013 code has two distinct root causes:
        #   1. Client-side broken pairing — the request body has a
        #      tool_result whose tool_use_id has no matching tool_use.
        #      The bridge now repairs this proactively: see
        #      _apply_compaction -> _validate_tool_call_pairing.
        #   2. Upstream streaming corruption — the upstream sent an
        #      empty SSE body for a tool result, leaving a partial
        #      tool message in the conversation. This is much rarer;
        #      when it happens, the user must /clear to reset state.
        # Both indicate the request will not succeed against the
        # same backend with the same conversation state; in a
        # balancing profile the bridge still fails over to the next
        # backend, in a single-backend profile the user must /clear.
    }
)
_AUTH_FAILURE_STATUSES = {401}  # 403 handled as Cloudflare
_AUTH_COOLDOWN = 900  # 15 min — long enough to skip bad key, short enough to retry
# 24 h — a plan/entitlement 403 ("this model requires a subscription") will
# not succeed for the same profile until the user upgrades, so it is parked
# for the session instead of cycling every 15 minutes and wasting failover.
_ENTITLEMENT_COOLDOWN = 86400
_BACKOFF_BASE = 1.0
_EMPTY_RETRY_DELAYS = [5.0, 15.0]  # delays between retries for empty responses (non-balancing)
# F30: These delays are coupled to max_attempts calculations in the stream
# handlers via `max_attempts = _original_max_attempts + len(_EMPTY_FINAL_DELAYS)`.
# Adding entries here automatically adds retry attempts; removing entries
# reduces them.  Do NOT hardcode `+ 2` anywhere — always use len().
_EMPTY_FINAL_DELAYS = [20.0, 40.0]  # final delays before emitting empty-response fallback
# Terminal errors of the native passthrough's preamble hold (KBR-155, TEST_SUITE.md §11 Q14(b)
# D3/D4). Downstream only, so they name the product (Q9); an error rather than fallback text,
# so the bridge never puts words in the model's mouth on a path that drives no translator.
_NATIVE_EMPTY_REPLY_MESSAGE = (
    "Kitty Bridge received an empty reply from the upstream provider on every attempt. Retry the request."
)
# The post-emission empty verdict's terminal error, shared by the preamble hold's
# guarded-dead arm and the translated branch's empty-response check (KBR-236). Downstream
# only, so it names the product (Q9). It reports an empty response arriving after content,
# not a retry: since KBR-183 (timeouts) and KBR-236 (the translated empty-response retry)
# no route can put a second attempt on an open client stream, so the previous "the retry
# came back empty" wording described a mechanism that no longer exists.
_EMPTY_RESPONSE_AFTER_EMISSION_MESSAGE = (
    "Kitty Bridge received an empty response from the upstream provider after content had "
    "already been sent. Retry the request."
)
# KBR-241: the error variant's kitty wording, for attempts whose error payload was too
# malformed to deliver. Names the product (Q9) and reports what happened — an upstream
# error, not an empty reply — so the exhaustion reason marker never lies.
_NATIVE_UPSTREAM_ERROR_MESSAGE = (
    "Kitty Bridge received an error from the upstream provider before any content, on every "
    "attempt, but the provider's error payload could not be delivered. Retry the request."
)
# D3: stop reasons that truncate a reply, so no retry can improve one that arrives before content.
_NATIVE_TRUNCATING_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


def _d3_truncation_error_body(stop_reason: str) -> dict:
    # pragma: no mutate block
    """Build the D3 ``400`` body for a reply that truncated before any content.

    Q14 D3: the body is an ``invalid_request_error`` carrying a ``reason`` marker, so the
    agent sees a request-shaped failure it will not retry and operators can tell it from
    any other ``400``. Shared by the native streaming branch (``_stream_messages`` on the
    Messages-wire passthrough), the non-streaming Messages delivery (KBR-235), and the
    translated streaming branch (``_stream_messages`` on the Chat Completions-wire upstream,
    KBR-99 S12 — streaming D3) so the wording cannot drift across protocols.

    Args:
        stop_reason: The upstream stop reason that truncated the reply.

    Returns:
        The Messages API error body to return with status 400.
    """
    return {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": (
                "Kitty Bridge received a reply from the upstream provider that "
                f"stopped ({stop_reason}) before producing any content."
            ),
            "reason": f"{stop_reason}_before_content",
        },
    }


_MAX_LOGGED_HELD_BYTES = 2000  # bound on a discarded native reply's head in the DEBUG log

# Error codes and patterns that indicate rate limiting or quota exhaustion.
# These trigger the circuit breaker even on non-retryable HTTP statuses (e.g. 400).
_RATE_LIMIT_CODES = {"1310"}
_RATE_LIMIT_PATTERNS = ("limit exhaust", "rate limit", "quota exceeded", "usage limit", "exhausted")

# Substrings (lower-cased) that indicate a 403 is a plan / entitlement error
# ("your plan does not include this model") rather than a credential error.
# Used by :func:`is_entitlement_error` to distinguish the two: a credential
# 401/403 is retried after 15 minutes, but a plan-entitlement 403 will not
# succeed for the same profile until the user upgrades — so it gets a 24 h
# cooldown and is treated as a distinct failure kind.
_ENTITLEMENT_PATTERNS: tuple[str, ...] = (
    "requires a subscription",
    "upgrade for access",
    "upgrade your plan",
    "plan does not include",
    "not available on your plan",
    "not available with your",
    "plan required",
    "subscription required",
)
_CLIENT_MAX_SIZE = 16 * 1024 * 1024  # 16 MiB
_STREAM_READ_TIMEOUT = 120  # seconds — upstream must respond with first byte within this
_SINGLE_BACKEND_COOLDOWN_CAP = 30  # seconds — cap cooldown for single-backend profiles
_CLOUDFLARE_FIRST_HIT_COOLDOWN = 15  # seconds — short cooldown for first Cloudflare block
_ALL_UNHEALTHY_FAST_FAIL_THRESHOLD = 60  # seconds — fast-fail if soonest retry exceeds this
# KBR-243: when every backend is cooling down, an arrival is held instead of
# 503ing while the soonest recovery fits strictly inside this window.
_RECOVERY_HOLD_WINDOW = 300  # seconds — the ticket's "within the next 300 seconds"
# De-synchronises concurrent held sessions so a herd does not converge on the
# one just-recovered backend in a single instant.
_RECOVERY_HOLD_JITTER_SECONDS = 2.0


def _recovery_hold_jitter() -> float:
    # pragma: no mutate block
    """Return a random de-synchronisation delay for a recovery hold, in seconds."""
    return random.uniform(0.0, _RECOVERY_HOLD_JITTER_SECONDS)
# A blip on the wire between kitty and the provider is not a provider outage.
# Before this window existed, the first connection reset cost the backend a full
# cooldown, and the failover spread the damage to its siblings until every
# provider sat in quarantine and healthy upstreams answered 503 (issue #38).
# Inside the window the same backend is simply retried, so a few seconds of bad
# Wi-Fi or a dropped keep-alive costs a short pause instead of five minutes.
_TRANSPORT_GRACE_PERIOD = 30.0  # seconds of connection trouble tolerated per request
_TRANSPORT_GRACE_DELAYS = (2.0, 4.0, 8.0, 16.0)  # backoff between grace retries; sums to the window
_SSE_MAX_LINE_BYTES = 10 * 1024 * 1024  # 10 MiB — guards against unbounded line_buffer growth
_MAX_HEADER_VALUE_CHARS = 256  # cap on X-Kitty-* values — names are config-supplied, so unbounded


# Human-readable cause headlines for the all-unhealthy 503, keyed by the
# failure kinds recorded in the backend health records.  Phrased as verb
# phrases so they compose as "All N backends <headline>.".
_CAUSE_HEADLINES: dict[str, str] = {
    "rate_limit": "rate-limited by the upstream provider (429)",
    "transport": "unreachable (connection errors) — check network/proxy",
    "auth": "rejecting the credentials (401/403)",
    "cloudflare": "blocked by the provider firewall (403)",
    "entitlement": "requires a plan/subscription upgrade",
    "oversized": "rejected as too large for the provider context window",
    "hard": "returning provider errors",
    "stream": "returning provider errors",
}


class AllBackendsUnhealthyError(Exception):
    # pragma: no mutate block
    """Raised when all backends are unhealthy and the soonest retry exceeds the fast-fail threshold.

    Attributes:
        backends: Per-backend status dicts (name, reason, remaining_cooldown).
        retry_after: Soonest cooldown expiry, in seconds.
        recoverable: True when ``retry_after`` is a real cooldown expiry the
            arrival recovery hold may sleep on (KBR-243). Only the
            no-stream-capable raise sets False: its 300 is fabricated, not a
            recovery time, so waiting would stall a request no backend can
            ever serve.
    """

    def __init__(self, backends: list[dict], retry_after: int, *, recoverable: bool = True) -> None:
        self.backends = backends
        self.retry_after = retry_after
        # False when retry_after is not a recovery time at all (the "no
        # stream-capable backend" raise fabricates a 300); the recovery hold
        # must never sleep on one.
        self.recoverable = recoverable
        super().__init__(f"All {len(backends)} backends unhealthy; retry_after={retry_after}s")


_MAX_REQUEST_CHARS = 4_000_000  # ~1.2M estimated tokens; requests larger than this are rejected
_COMPACTION_CHAR_THRESHOLD = int(_MAX_REQUEST_CHARS * 0.7)  # Trigger compaction at 70% of max size
_COMPACTION_TAIL_COUNT = 20  # Minimum number of recent messages to preserve
_COMPACTION_GUARANTEED_MESSAGES_MAX = int(_MAX_REQUEST_CHARS * 0.9)  # Guaranteed budget for compacted messages
_TOOL_RESULT_TRUNCATION_LIMIT = 50_000  # Max chars for a tool result before truncation


def _tool_result_content_size(content: object) -> int:
    """Measure a tool-result payload in the chars the truncation sites count.

    String content is its own length; list-form content (CC ``role: "tool"``
    parts, structured ``tool_result`` blocks, Responses list ``output``) is
    measured by its serialized JSON length — what actually ships on the wire,
    so image/document payloads inside the list count too (KBR-223). A payload
    ``json.dumps`` cannot serialize returns ``-1``, mirroring F33's
    ``_safe_size``: the truncation sites treat it as unmeasurable and leave it
    alone rather than guess at a size.

    Args:
        content: A tool-result ``content`` / ``output`` value.

    Returns:
        The payload's char size, or ``-1`` when it is not serializable.
    """
    if isinstance(content, str):
        return len(content)
    if not isinstance(content, list):
        return -1
    try:
        return len(json.dumps(content, ensure_ascii=False))
    except (TypeError, ValueError):
        return -1

# Soft threshold (~180K tokens) above which a high-reasoning / long-context
# request is likely to truncate or be rejected by upstreams like MiniMax-M3 /
# z.ai GLM-5.2. Crossing it emits a WARNING; on-failure recovery uses it as a
# heuristic that the request is oversized (it does NOT gate the retry itself).
_OVERSIZED_INPUT_THRESHOLD = 600_000


def _header_value(value: str) -> str:
    # pragma: no mutate block
    """Return a header-safe rendering of a profile or model name.

    aiohttp rejects CR, LF and NUL in header values as header injection, and
    model ids are validated only for non-emptiness — so an unsanitised name
    could fail *every* response on a backend, with the attribution header as
    the sole cause.  Non-ASCII bytes do not raise but reach the consumer as
    mojibake (RFC 9110 frames header values as ISO-8859-1), so they are folded
    rather than passed through.

    Args:
        value: The raw name to place in a header.

    Returns:
        The name with control characters dropped, non-ASCII characters
        replaced by ``?``, and length capped.
    """
    folded = value.encode("ascii", "replace").decode("ascii")
    return "".join(ch for ch in folded if ch.isprintable())[:_MAX_HEADER_VALUE_CHARS]


def _anthropic_usage_for_attribution(usage: object) -> dict:
    # pragma: no mutate block
    """Map an Anthropic usage block onto the attribution counters.

    ``_log_usage`` reads OpenAI-style ``prompt_tokens``/``completion_tokens``;
    Anthropic names the same counters ``input_tokens``/``output_tokens``, so
    the raw block would silently record zeros.

    Args:
        usage: The upstream ``usage`` block from a relay reply.

    Returns:
        The same counters under the keys ``_log_usage`` reads.
    """
    if not isinstance(usage, dict):
        return {}
    return {
        "prompt_tokens": _token_count(usage.get("input_tokens")),
        "completion_tokens": _token_count(usage.get("output_tokens")),
    }


def _anthropic_sse_usage(line: bytes, usage: dict) -> bool:
    # pragma: no mutate block
    """Read one SSE line's usage counters into ``usage``.

    Reads ``message_start`` for input tokens and ``message_delta`` for the
    cumulative output count; any other line is ignored. Purely local
    accounting — the forwarded bytes are untouched.

    Args:
        line: One raw SSE line from the upstream stream.
        usage: The dict to record counters into.

    Returns:
        True when the line carried any usage information.
    """
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return False
    try:
        event = json.loads(stripped[5:])
    except (ValueError, RecursionError):
        # Untrusted upstream bytes: a deeply nested line must not escape as an
        # error and end a healthy stream (the hazard ``PreambleHold`` guards).
        return False
    if not isinstance(event, dict):
        return False
    event_type = event.get("type")
    if event_type == "message_start":
        block = (event.get("message") or {}).get("usage")
        if isinstance(block, dict) and "input_tokens" in block:
            usage["prompt_tokens"] = _token_count(block.get("input_tokens"))
            return True
    elif event_type == "message_delta":
        block = event.get("usage")
        if isinstance(block, dict) and "output_tokens" in block:
            usage["completion_tokens"] = _token_count(block.get("output_tokens"))
            return True
    return False


class _AnthropicSseUsageReader:
    # pragma: no mutate block
    """Accumulate usage counters from an Anthropic SSE stream fed in raw chunks.

    The forwarding branches write upstream bytes to the client unchanged; this
    reader sees the same bytes afterwards and keeps only the counters
    ``_anthropic_sse_usage`` finds on complete lines, so chunk boundaries that
    cut a line in two are harmless (issue #316). Complete lines are read
    first, whatever the size of the chunk that carried them; only a
    newline-less remainder past ``_SSE_MAX_LINE_BYTES`` is dropped, and reading
    resumes at the next line boundary: only local attribution degrades, never
    the forwarded stream.

    Attributes:
        usage: The counters read so far, under the keys ``_log_usage`` reads.
        seen: True once any line carried a usage block.
    """

    def __init__(self) -> None:
        """Start with an empty buffer and nothing recorded."""
        self._buffer = b""
        self.usage: dict = {}
        self.seen = False

    def feed(self, data: bytes) -> None:
        """Read the complete lines ``data`` finishes for their usage counters.

        Args:
            data: The next raw bytes of the stream, exactly as forwarded.
        """
        self._buffer += data
        # Drain before capping: one oversized block (a ``PreambleHold`` release
        # at its own 10 MiB cap) still carries complete lines worth reading.
        while b"\n" in self._buffer:
            line, _, self._buffer = self._buffer.partition(b"\n")
            if _anthropic_sse_usage(line, self.usage):
                self.seen = True
        if len(self._buffer) > _SSE_MAX_LINE_BYTES:
            logger.warning("Messages SSE line exceeded the cap; dropping the buffered line for usage accounting")
            self._buffer = b""

    def flush(self) -> None:
        """Read a final line the stream ended without terminating.

        Call once when the upstream body has ended. A front-end that closes
        right after its last ``data:`` line, with no trailing newline, would
        otherwise leave that line's counters unread.
        """
        line, self._buffer = self._buffer, b""
        if line and _anthropic_sse_usage(line, self.usage):
            self.seen = True


def _token_count(value: object) -> int:
    # pragma: no mutate block
    """Return an upstream token count as an int, treating anything else as zero.

    Usage blocks come from third-party providers, so a missing or malformed
    counter must degrade the attribution record rather than fail the request
    that produced it.

    Args:
        value: The raw value read from an upstream ``usage`` block.

    Returns:
        The value when it is an integer, otherwise ``0``.
    """
    return value if isinstance(value, int) else 0


class ClientDisconnectedError(Exception):
    # pragma: no mutate block
    """Raised when writing to the *client* connection fails.

    aiohttp reports a dead client with the same ``ConnectionResetError``
    family it uses for a dead upstream — a client that closes its terminal
    mid-stream surfaces as ``ClientConnectionResetError("Cannot write to
    closing transport")``.  Attributing that to the backend quarantined
    healthy providers for the full cooldown, and the failover then wrote to
    the same dead client and quarantined the next one too, so live clients
    got ``503 All backends unhealthy`` for five minutes (issue #38).  This
    distinct type keeps the two sides of the proxy apart.
    """


class TransportGrace:
    # pragma: no mutate block
    """Per-request budget for riding out upstream connection trouble.

    Tracks how long the current request has been fighting connection errors on
    the way to the provider. While the budget lasts the caller retries the
    **same** backend without touching its health; once it is spent the caller
    falls back to the normal mark-unhealthy-and-fail-over path.

    The window is per request, not per backend: a request that has already
    spent 30 seconds on retries has taken long enough, whichever upstream it
    was talking to.
    """

    def __init__(self, budget: float | None = None) -> None:
        """Initialise an unstarted grace period.

        Args:
            budget: Seconds of connection trouble to tolerate. ``None`` means
                :data:`_TRANSPORT_GRACE_PERIOD`, read at first use like
                :data:`_TRANSPORT_GRACE_DELAYS` so both knobs resolve at the
                same moment. The clock starts at the first :meth:`next_delay`
                call, not at construction.
        """
        self._budget = budget
        self._started_at: float | None = None
        self._retries = 0

    @property
    def retries(self) -> int:
        """Number of grace retries already spent on this request."""
        return self._retries

    def next_delay(self) -> float | None:
        """Consume one grace retry and return how long to wait before it.

        Returns:
            Seconds to sleep before retrying the same backend, or ``None`` when
            the grace period is exhausted and the caller should mark the
            backend unhealthy and fail over.
        """
        # Bounded by count as well as by the clock, so a run of instant
        # failures cannot spend the whole retry budget before the window
        # closes and leave nothing for the failover that follows it.
        if self._retries >= len(_TRANSPORT_GRACE_DELAYS):
            return None
        now = time.monotonic()
        if self._started_at is None:
            self._started_at = now
        budget = _TRANSPORT_GRACE_PERIOD if self._budget is None else self._budget
        remaining = budget - (now - self._started_at)
        if remaining <= 0:
            return None
        # Never sleep past the end of the window: the last retry lands on time.
        delay = min(_TRANSPORT_GRACE_DELAYS[self._retries], remaining)
        self._retries += 1
        return delay


async def _write_client(stream: web.StreamResponse, data: bytes) -> None:
    # pragma: no mutate block
    """Write bytes to the client, tagging a client-side failure as such.

    Args:
        stream: The prepared SSE response to the agent.
        data: The encoded bytes to send.

    Raises:
        ClientDisconnectedError: When the client connection is gone.
    """
    try:
        await stream.write(data)
    except (ConnectionResetError, BrokenPipeError, OSError) as exc:
        raise ClientDisconnectedError(str(exc) or type(exc).__name__) from exc


def _stops_for_blocks_the_client_saw(buffered_events: list[str]) -> list[str]:
    # pragma: no mutate block
    """Pick the ``content_block_stop`` events a client needs from an unsent finish buffer.

    A finish chunk's events are held back until the stream ends. If the stream
    fails first, the blocks the client already saw open still need closing,
    but a block opened *inside* the buffer was never started on the wire, so
    its stop must not be sent either.

    Args:
        buffered_events: The formatted SSE events of the unsent finish chunk.

    Returns:
        The stop events for blocks opened before the buffer, in buffer order.
    """

    def _index(event: str) -> int:
        """Return the content block index an SSE event carries.

        Args:
            event: One formatted ``content_block_*`` SSE event.

        Returns:
            The event's ``index`` field.
        """
        return int(json.loads(event.split("data: ", 1)[1])["index"])

    started_unsent = {_index(e) for e in buffered_events if e.startswith("event: content_block_start\n")}
    return [
        e for e in buffered_events if e.startswith("event: content_block_stop\n") and _index(e) not in started_unsent
    ]


def _usable_upstream_error_payload(hold: PreambleHold) -> dict | None:
    # pragma: no mutate block
    """Return the hold's recorded error payload when its ``error`` value is a dict.

    Recognition on the hold admits any JSON object an error event carries, but
    only this shape is deliverable to the client (D2 as amended by KBR-241);
    everything else keeps the bridge's own fallback bodies.

    Args:
        hold: The preamble hold whose attempt ended unreleased.

    Returns:
        The recorded payload, or ``None`` when it is absent or unusable.
    """
    payload = hold.error_event
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        return payload
    return None


def _is_retryable_exception(exc: Exception) -> bool:
    # pragma: no mutate block
    """Return True for transient network exceptions that should be retried."""
    # A gone client is not an upstream fault: retrying has nobody to serve.
    if isinstance(exc, ClientDisconnectedError):
        return False
    if isinstance(exc, (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError, aiohttp.ClientConnectionError)):
        return True
    # An upstream body that stops short of its declared length is a dropped
    # connection wearing a different exception class.
    if isinstance(exc, aiohttp.ClientPayloadError):
        return True
    if isinstance(exc, OSError):
        return exc.errno in {32, 104, 110, 111, 113}
    return False


def _is_transport_error(exc: Exception) -> bool:
    # pragma: no mutate block
    """Return True for connection-reset / transport errors (not timeouts)."""
    # Guard the substring check below: the wrapped client-side message can
    # read like an upstream reset, and only the type says where it came from.
    if isinstance(exc, ClientDisconnectedError):
        return False
    # aiohttp files its timeouts under ClientConnectionError
    # (ServerTimeoutError -> ServerConnectionError -> ClientConnectionError), so
    # without this the check below would contradict its own docstring and hand a
    # 120s sock_read timeout the connection-blip grace on top of the wait.
    if isinstance(exc, asyncio.TimeoutError):
        return False
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, aiohttp.ClientConnectionError)):
        return True
    # A truncated upstream body is a dropped connection, not a bad response.
    if isinstance(exc, aiohttp.ClientPayloadError):
        return True
    if isinstance(exc, OSError):
        return exc.errno in {32, 104}  # EPIPE, ECONNRESET
    # ProviderError with "connection failed" from custom-transport providers
    exc_msg = str(exc).lower()
    return bool("connection failed" in exc_msg or "connection reset" in exc_msg)


def is_entitlement_error(status: int, body: object) -> bool:
    # pragma: no mutate block
    """Return True if an HTTP 403 body indicates a plan / entitlement error.

    The bridge treats a credential 401/403 as ``auth`` (a 15 min cooldown,
    retried under the assumption the key may be refreshed). A plan /
    entitlement 403 ("this model requires a subscription", "not available
    on your plan") is different: the request will not succeed for the
    same profile until the user upgrades, so it deserves a distinct
    failure kind and a long cooldown. This helper detects those bodies
    by case-insensitive substring match.

    Args:
        status: The upstream HTTP status code.
        body: The error message body to inspect (only ``str`` is matched).

    Returns:
        True only when ``status`` is 403 and ``body`` is a string that
        contains one of :data:`_ENTITLEMENT_PATTERNS`.
    """
    if status != 403:
        return False
    if not isinstance(body, str):
        return False
    lower = body.lower()
    return any(pat in lower for pat in _ENTITLEMENT_PATTERNS)


def _truncate_for_log(text: str, limit: int = 2000) -> str:
    # pragma: no mutate block
    """Truncate long strings for logs while preserving the total original size."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... ({len(text)} chars total)"


def _log_cloudflare_block(status: int, body: str) -> None:
    # pragma: no mutate block
    """Log a Cloudflare block without exposing HTML at warning/error level."""
    logger.warning("Upstream Cloudflare block %d", status)
    logger.debug("Upstream Cloudflare response body: %s", _truncate_for_log(body))


def _append_sse_chunk(
    line_buffer: bytearray,
    chunk: bytes,
    *,
    max_line_bytes: int = _SSE_MAX_LINE_BYTES,
) -> list[str]:
    # pragma: no mutate block
    """Append a raw upstream chunk to the SSE line buffer and return complete lines.

    Implements F23 (UTF-8 multi-byte survival) and F24 (unbounded buffer guard):

    - Buffers raw ``bytes`` rather than decoding with ``errors="replace"``,
      so multi-byte UTF-8 sequences split across TCP chunks are preserved
      until a complete line boundary (``\\n``) is reached.
    - Caps the line buffer at ``max_line_bytes``.  If exceeded, clears the
      buffer and raises ``ValueError`` so the caller can abort the stream
      with a clean error.

    Args:
        line_buffer: Mutable byte buffer holding partial SSE lines.
        chunk: Raw bytes from the upstream response.
        max_line_bytes: Hard cap on the size of any single line.

    Returns:
        List of complete lines (CR stripped) in arrival order.  The buffer is
        updated in place — partial trailing data is left in ``line_buffer``.

    Raises:
        ValueError: If the buffer grows past ``max_line_bytes`` without a newline.
    """
    line_buffer.extend(chunk)
    lines: list[str] = []

    while True:
        nl_pos = line_buffer.find(b"\n")
        if nl_pos < 0:
            # No complete line yet — check buffer size for F24
            if len(line_buffer) > max_line_bytes:
                # Abort: clear buffer and signal overflow to the caller
                line_buffer.clear()
                raise ValueError(f"SSE line exceeded maximum buffer size of {max_line_bytes} bytes")
            return lines
        raw_line = bytes(line_buffer[:nl_pos])
        del line_buffer[: nl_pos + 1]
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        # Decode at the line boundary — the line is complete so the UTF-8
        # sequence is guaranteed to be intact (F23 fix).
        lines.append(raw_line.decode("utf-8", errors="replace"))

    return lines  # unreachable, kept for type-checkers


def _cc_chunk_carries_content(chunk: dict) -> bool:
    """Decide whether one Chat Completions chunk carries client-visible content.

    The KBR-248 hold releases on the first content-bearing line, so a
    content-less completion stays pre-emission and the empty-response ladder
    can fire. Content is what the client would render. The six shapes the
    predicate counts (KBR-285 widens KBR-248's three-shape set):

    1. non-empty string ``content`` — the ordinary text reply
    2. non-empty list ``content`` — multimodal parts (vLLM / OpenRouter
       image-capable backends)
    3. non-empty ``tool_calls`` list — parallel tool-call deltas
    4. truthy dict legacy ``function_call`` — the deprecated single-dict
       pre-``tool_calls`` shape (OpenAI still documents it)
    5. non-empty string ``refusal`` — the moderation path's refusal-only
       completion (content null, refusal text)
    6. non-empty string ``reasoning_content`` — thinking text

    A role-only chunk, an empty ``content`` string (D6: a blank text reply is
    still empty), the finish chunk, and ``[DONE]`` carry none.

    Robust to arbitrary parsed upstream JSON: absent or empty ``choices``, an
    absent or non-dict ``delta``, or a non-string/non-list/non-dict value on
    any of the content fields returns ``False`` rather than raise.

    Args:
        chunk: One parsed Chat Completions chunk payload.

    Returns:
        ``True`` when the chunk's first choice delta carries content.
    """
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    if not isinstance(first, dict):
        return False
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return False
    if isinstance(delta.get("content"), str) and delta["content"] != "":
        return True
    if isinstance(delta.get("content"), list) and delta["content"]:
        return True
    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
        return True
    function_call = delta.get("function_call")
    if isinstance(function_call, dict) and function_call:
        return True
    if isinstance(delta.get("refusal"), str) and delta["refusal"] != "":
        return True
    return isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"] != ""


class CompactionFailedError(Exception):
    # pragma: no mutate block
    """Raised when compaction leaves a conversation with no non-system message.

    The request cannot be sent: an upstream provider rejects a conversation
    that carries only a system message. Handlers translate this into a 400 in
    their own protocol dialect (:meth:`BridgeServer._compaction_failed_response`)
    rather than substituting a message, so that nothing the bridge writes ever
    reaches the provider — see KBR-5.

    The trigger is **not** an oversized system prompt, despite what the message
    this exception replaced used to claim. The guaranteed-fit fallback always
    keeps at least one non-system block, so a surviving user turn always
    prevents this. The set is emptied only by
    :meth:`BridgeServer._validate_tool_call_pairing` removing an unpaired tool
    result — a corrupt conversation, typically one where an empty upstream SSE
    response was recorded as a complete tool message.
    """


class UpstreamError(Exception):
    # pragma: no mutate block
    """Raised when the upstream provider returns a non-retryable error or retries are exhausted."""

    def __init__(self, status: int, body: object, *, retry_after: int | None = None) -> None:
        self.status = status
        self.body = body
        # Upstream Retry-After hint in seconds, when the response carried one.
        self.retry_after = retry_after
        super().__init__(f"Upstream error {status}: {body}")


def _surfaced_status(exc: BaseException) -> int | None:
    """Extract the upstream status a translated-walk failure carries, if any.

    Args:
        exc: The failure about to surface (``UpstreamError`` on the plain
            arms, a mapped ``ProviderError`` on the custom arms).

    Returns:
        The upstream status, or ``None`` when the failure carries none.
    """
    return getattr(exc, "status", None) or getattr(exc, "http_status", None)


_SUBSCRIPTION_PROVIDER_TYPE = "anthropic_subscription"

#: Bound on an upstream error body the subscription relay carries. Failure
#: carriers feed logs, envelopes, and exception strings, and an upstream
#: error page (Cloudflare HTML) can be megabytes; classification needs only
#: the head, and structured API errors are far smaller than this.
_SUBSCRIPTION_MAX_ERROR_CHARS = 16_384

#: Relay rejections usually aimed at the request rather than the member, so nobody is parked for
#: them (§16). 404 is absent on purpose: a member's unknown model repeats for its alias traffic,
#: which is what a cooldown is for; ``_crossing_barred`` reads the same status as "do not retry".
_RELAY_REQUEST_SHAPED_STATUSES = frozenset({400, 413, 422})

#: Request-scoped mark that the relay already refused this request, so the translated walk it
#: fell over to does not offer it back through the last-resort crossing (§16).
_RELAY_REFUSED_REQUEST_KEY = "subscription_relay_refused"

#: Inbound headers the subscription relay never forwards. Authority, framing,
#: and hop-by-hop headers describe the localhost hop, not the Anthropic one;
#: aiohttp regenerates them for the upstream connection.
_SUBSCRIPTION_STRIPPED_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "upgrade",
    }
)


#: Content block types Anthropic accepts only when the request declares an MCP beta.
_MCP_BLOCK_TYPES = ("mcp_tool_use", "mcp_tool_result")

#: The beta the bridge declares for them (``SYSTEM_DESIGN.md`` section 16).
_MCP_REPLAY_BETA = "mcp-client-2025-11-20"


def _has_mcp_blocks(body: dict) -> bool:
    # pragma: no mutate block
    """Return whether a Messages body replays an MCP tool call or result.

    The relay reads bodies nothing has validated, so any malformed shape counts
    as holding no such block and is left for the upstream to judge.

    Args:
        body: The parsed inbound Messages body.

    Returns:
        True when a message holds an ``mcp_tool_use`` or ``mcp_tool_result`` block.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") in _MCP_BLOCK_TYPES for block in content
        ):
            return True
    return False


def _declare_mcp_replay_beta(headers: dict[str, str], inbound: list[str]) -> dict[str, str]:
    # pragma: no mutate block
    """Return the upstream headers with an MCP client beta declared.

    Register row M35. Every inbound ``anthropic-beta`` line is joined into one
    header, so none is lost to a one-value-per-name header dict. A client that
    already names an ``mcp-client-*`` value keeps its own choice.

    Args:
        headers: The headers about to be posted.
        inbound: Every ``anthropic-beta`` value to keep, one per header line;
            empty where the provider builds its own headers.

    Returns:
        A copy of *headers* holding exactly one ``anthropic-beta`` header.
    """
    lines = [line for line in inbound if line.strip()]
    if not any(value.strip().startswith("mcp-client-") for line in lines for value in line.split(",")):
        lines.append(_MCP_REPLAY_BETA)
    declared = {name: value for name, value in headers.items() if name.lower() != "anthropic-beta"}
    declared["anthropic-beta"] = ",".join(lines)
    return declared


def _is_subscription_provider(provider: object) -> bool:
    # pragma: no mutate block
    """Return whether a provider is the tokenless Claude Code subscription relay.

    Args:
        provider: The active provider or balancing member to inspect. Its
            ``provider_type`` may be a property or a method.

    Returns:
        True only for the ``anthropic_subscription`` provider type.
    """
    provider_type = getattr(provider, "provider_type", None)
    if callable(provider_type):
        provider_type = provider_type()
    return provider_type == _SUBSCRIPTION_PROVIDER_TYPE


# Per-request backend selection context.  Each request handler calls
# _select_backend(), which writes the chosen provider/key/model/index
# into this context variable.  All downstream code (stream handlers,
# health marking, usage logging) reads from the context var, ensuring
# concurrent requests within the same event loop never accidentally
# use another request's backend.
class _BackendContext(TypedDict, total=False):
    # pragma: no mutate block
    """Per-request record of which balancing backend was selected.

    Concurrent requests each need their own view of the chosen backend, so this
    is carried in a ContextVar rather than on the server. Declaring the shape
    keeps the ``_active_*`` properties typed instead of returning Any.
    """

    provider: ProviderAdapter
    key: str
    model: str | None
    idx: int
    provider_config: dict
    attempt: int


_backend_context: contextvars.ContextVar[_BackendContext] = contextvars.ContextVar("backend_context")
_EMPTY_CTX: _BackendContext = {}  # Sentinel default for .get() — avoids per-access allocation

# KBR-328: True while the current request is Claude Code's startup quota probe.
# Set per request by `_handle_messages`; read by the walk, the relay, and the
# parking sink. A ContextVar for the same reason as `_backend_context`.
_quota_probe: contextvars.ContextVar[bool] = contextvars.ContextVar("quota_probe", default=False)

# The failure kinds a quota probe may still park. Both are deterministic for the
# member: the first real turn would meet the same rejected credential or the same
# missing entitlement, so the probe's evidence is as good as any request's.
# Every other kind (rate_limit, hard, transport, stream, cloudflare) is a moment's
# state that a one-token probe is not worth five minutes of pool capacity for.
_QUOTA_PROBE_PARKABLE_KINDS = frozenset({"auth", "entitlement"})

# Exceptions that mean the bridge's own code broke, not the backend (KBR-328).
# `_provider_error_failure_kind` reports them as "defect", which no site parks:
# a `TypeError` while translating a reply is evidence against Kitty, and parking
# the member it happened on took a healthy backend out of the pool for 300 s.
# A `ProviderError` subclass is never a defect, whatever else it inherits from.
_BRIDGE_DEFECT_TYPES: tuple[type[BaseException], ...] = (
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    NameError,
    AssertionError,
    ZeroDivisionError,
    RecursionError,
)


def _is_quota_probe(body: object) -> bool:
    # pragma: no mutate block
    """Return True when a Messages body is Claude Code's startup quota probe.

    At session start Claude Code sends a non-streaming request with
    ``max_tokens: 1`` and a single user message whose text is ``quota``, to
    read its rate-limit state. In a balancing pool that one request walked
    every member and parked each one that answered 429, leaving the pool
    all-unhealthy before the user typed anything (KBR-328). The shape is
    matched exactly so no real turn is ever mistaken for it.

    Args:
        body: The parsed inbound Messages body.

    Returns:
        True only for the exact probe shape.
    """
    if not isinstance(body, dict) or body.get("stream") is True or body.get("max_tokens") != 1:
        return False
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 1:
        return False
    message = messages[0]
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = message.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        if content[0].get("type") != "text":
            return False
        content = content[0].get("text")
    return isinstance(content, str) and content.strip() == "quota"


class BridgeServer:
    """HTTP bridge that translates between agent protocols and upstream Chat Completions.

    **Ownership of the adapters.**  The bridge owns the adapters handed to it as
    ``provider`` and ``backends``: :meth:`stop_async` closes the HTTP transport
    each one built (KBR-190).  Every caller constructs them immediately before
    the server that receives them, and a caller must not give one adapter to two
    bridges whose lifetimes overlap.
    """

    def __init__(
        self,
        adapter: LauncherAdapter | None,
        provider: ProviderAdapter,
        resolved_key: str,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        model: str | None = None,
        debug: bool | str = False,
        provider_config: dict | None = None,
        backends: list[tuple[ProviderAdapter, str, Profile]] | None = None,
        access_log_path: str | None = None,
        profile_name: str = "default",
        keys_file: str | None = None,
        tls_cert: str | None = None,
        tls_key: str | None = None,
        state_file: str | None = None,
        backend_cooldown: int = 300,
        logging_enabled: bool = False,
        egress: EgressConfig | None = None,
        session_summary_path: str | Path | None = None,
        _usage_log_path: Path | None = None,
        allow_subscription_relay: bool = False,
    ) -> None:
        # TLS validation: both or neither
        # pragma: no mutate block
        if tls_cert and not tls_key:
            raise ValueError("tls_cert provided without tls_key — both are required for TLS")
        if tls_key and not tls_cert:
            raise ValueError("tls_key provided without tls_cert — both are required for TLS")

        self._adapter = adapter
        self._provider = provider
        self._resolved_key = resolved_key
        self._host = host
        self._port = port
        self._model = model
        self._debug = debug
        self._provider_config = provider_config or {}
        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None
        # Egress proxy for public upstreams. None disables proxying.
        self._egress = egress
        self._session: aiohttp.ClientSession | None = None
        # Separate proxied session: aiohttp cannot opt a request out of a
        # session-level proxy, so bypassed destinations need their own.
        self._proxy_session: aiohttp.ClientSession | None = None
        self._thinking_warned = False
        self._log_path: Path | None = None

        # Access logging
        self._access_log_path = access_log_path
        self._access_log_file: TextIO | None = None
        self._profile_name = profile_name
        # The subscription relay exists only for Claude Code launches, which
        # opt in explicitly; every other server refuses subscription pools.
        self._allow_subscription_relay = allow_subscription_relay

        # State file
        self._state_file = state_file

        # API key authentication
        self._keys_entries: dict[str, str | None] = {}  # key -> profile_name or None
        if keys_file:
            from kitty.bridge.keys import parse_keys_file

            entries = parse_keys_file(keys_file)
            self._keys_entries = {e.key: e.profile for e in entries}

        # TLS
        self._tls_cert = tls_cert
        self._tls_key = tls_key

        # Balancing mode: list of (provider, resolved_key, profile) tuples
        self._backends = backends

        self._backend_cooldown = backend_cooldown
        self._family_cooldown: dict[str, dict] = {}

        # Backends that have rejected this session's transcript for a thinking
        # round-trip mismatch (issue #32).  A backend that rejected the
        # transcript once will reject every later turn of it, so the repair is
        # applied before the first attempt instead of being rediscovered at the
        # cost of a round-trip per turn.  Indices, so -1 covers non-balancing
        # mode.  Mutated only by `set.add` with no await in between, which is
        # atomic across the concurrent request tasks sharing this loop.
        self._thinking_repair_backends: set[int] = set()
        # Backends that refused `redacted_thinking`. Same reasoning and same
        # concurrency note as the set above; see SYSTEM_DESIGN.md section 18.
        self._redacted_thinking_strip_backends: set[int] = set()

        # Set once Anthropic refuses a relayed transcript's reasoning. A pool's
        # transcript keeps its foreign-signed blocks, so later relayed requests on
        # this bridge (subagents and /clear included) strip them before relaying
        # instead of paying a rejected round trip each (§16). The signatures
        # Anthropic returned here are what the strip keeps.
        self._relay_strip_thinking = False
        self._relay_issued_signatures: set[str] = set()

        # Backend health tracking (parallel to _backends)
        self._backend_health: list[dict] = []
        if backends:
            self._backend_health = [
                {
                    "healthy": True,
                    "failed_at": None,
                    "cooldown": backend_cooldown,
                    "stream_error_count": 0,
                    "failure_count": 0,
                    "transport_error_count": 0,
                    "cloudflare_error_count": 0,
                    # Kind of the failure that most recently quarantined this
                    # backend (``None`` while healthy) — the all-unhealthy 503
                    # reads it to tell the client *why* every backend is down.
                    "last_failure_kind": None,
                }
                for _ in backends
            ]

        # Reserve-tier membership (parallel to _backends), snapshotted once so
        # selection stays a list lookup on the hot path.
        # bool() rather than a bare read: a fixture or caller passing a profile
        # stand-in without the attribute would otherwise store a truthy object
        # and silently mark every member a reserve, degrading to flat selection.
        self._backend_is_backup: list[bool] = [bool(p.backup) for _provider, _key, p in backends] if backends else []

        # Active backend for current request (set by _select_backend)
        # Backing fields for context-var-aware properties — the properties
        # delegate to _backend_context when set, falling back to these.
        self._provider = provider
        self._key = resolved_key
        self._model = model
        # Use property setter so the backing field is set correctly
        self._active_provider_config = provider_config or {}  # noqa: PLR0206
        self._backend_idx: int = -1

        # Usage logging
        self._logging_enabled = logging_enabled
        self._usage_log_path = _usage_log_path or (_DEBUG_LOG_DIR / "usage.log")

        # Session attribution (issue #26): one accumulator behind three
        # surfaces — GET /stats, the shutdown summary file, and the X-Kitty-*
        # response headers — so no two records of a session can disagree about
        # which backend and which real model served it.
        self._stats_requests = 0
        self._stats_attempts = 0
        self._stats_failovers = 0
        self._stats_retries = 0
        self._stats_all_unhealthy = 0
        # KBR-243 recovery holds started — counted per hold sleep, not per
        # request, so a request held twice reports twice.
        self._stats_recovery_holds = 0
        self._stats_backend_attempts: dict[int, int] = {}
        # Malformed tool_use responses per backend index (issue #33).  Counted
        # rather than only logged because the WARNING reaches a handler only
        # under --debug, and the point of the ask is to distinguish "200 but
        # garbage" from "200 and clean" in an ordinary run.  Counting only —
        # it never influences health, cooldown or routing.
        self._stats_malformed_tool_use: dict[int, int] = {}
        # KBR-228 (ticket comment 4): every M17 thinking strip, per backend.
        # After the KBR-228 restore a strip means the history was edited and
        # valid reasoning was lost, so a compaction-heavy session's reasoning
        # loss must be visible in /stats, not only in a WARNING log line.
        self._stats_thinking_stripped: dict[int, int] = {}
        self._stats_models: dict[str, dict[str, int]] = {}
        self._started_at: str | None = None

        # The summary path is nominated, never guessed. The environment
        # fallback covers bridges that never pass through the CLI parser
        # (service mode, embedded use), which have no flag to carry it.
        _env_summary = os.environ.get("KITTY_SESSION_SUMMARY")
        self._session_summary_path: Path | None = None
        if session_summary_path:
            self._session_summary_path = Path(session_summary_path)
        elif _env_summary:
            self._session_summary_path = Path(_env_summary)

    # ── Context-var-aware properties for backend selection ────────────────
    #
    # _select_backend() writes the chosen provider/key/model/index into both
    # the instance (backing fields) and a module-level contextvars.ContextVar.
    # The properties below read from the ContextVar first; concurrent requests
    # in the same event loop see their own backend even if the instance fields
    # have been overwritten by another request.
    #
    # Setters intentionally update only the backing fields.  _select_backend()
    # calls the setters for backward compatibility, then writes the complete
    # request-local snapshot to _backend_context.set(result).  Do not call these
    # setters directly without also updating the ContextVar.

    @property
    def _active_provider(self) -> ProviderAdapter:
        # pragma: no mutate block
        return _backend_context.get(_EMPTY_CTX).get("provider", self._provider)

    @_active_provider.setter
    def _active_provider(self, value: ProviderAdapter) -> None:
        # pragma: no mutate block
        self._provider = value

    @property
    def _active_key(self) -> str:
        # pragma: no mutate block
        return _backend_context.get(_EMPTY_CTX).get("key", self._key)

    @_active_key.setter
    def _active_key(self, value: str) -> None:
        # pragma: no mutate block
        self._key = value

    @property
    def _active_model(self) -> str | None:
        # pragma: no mutate block
        return _backend_context.get(_EMPTY_CTX).get("model", self._model)

    @_active_model.setter
    def _active_model(self, value: str | None) -> None:
        # pragma: no mutate block
        self._model = value

    @property
    def _current_backend_idx(self) -> int:
        # pragma: no mutate block
        return _backend_context.get(_EMPTY_CTX).get("idx", self._backend_idx)

    @_current_backend_idx.setter
    def _current_backend_idx(self, value: int) -> None:
        # pragma: no mutate block
        self._backend_idx = value

    @property
    def _active_provider_config(self) -> dict:
        # pragma: no mutate block
        return _backend_context.get(_EMPTY_CTX).get("provider_config", self.__dict__.get("_provider_config", {}))

    @_active_provider_config.setter
    def _active_provider_config(self, value: dict) -> None:
        # pragma: no mutate block
        self.__dict__["_provider_config"] = value

    def _get_backend_context(self) -> _BackendContext:
        # pragma: no mutate block
        """Return the current request's backend context from the ContextVar."""
        return _backend_context.get(_EMPTY_CTX)

    def _get_next_backend(
        self,
        *,
        require_streaming: bool = False,
        require_subscription: bool = False,
        allow_subscription: bool = False,
    ) -> tuple[ProviderAdapter, str, str | None, dict, int]:
        # pragma: no mutate block
        """Select a healthy backend at random, weighted by past reliability.

        Backends in cooldown (unhealthy) are skipped. Among the remainder,
        selection prefers the primary tier: backends whose profile has
        ``backup=True`` are held in reserve and only become selectable once no
        primary backend is healthy. Within the chosen tier, probability is
        weighted inversely by lifetime ``failure_count``, so a repeatedly
        failing peer is deprioritised.

        If every backend is unhealthy, either raises
        :class:`AllBackendsUnhealthyError` (when the soonest cooldown expiry is
        far away) or gambles on a near-expiry backend regardless of tier.

        Args:
            require_streaming: Exclude backends whose provider does not
                implement a custom transport ``stream_request()`` override.
            require_subscription: Exclude backends that are not subscription
                relays, for the relay's own attempts: a raw request carries
                Claude Code's identity, so only a relay may post it.
            allow_subscription: Admit subscription relays into a translated
                selection. Defaults to False: subscription members carry no
                stored credential, so a translated dispatch to one answers a
                guaranteed 401 (§16, 2026-10-29 diagnosis). Only the arrival
                pick (:meth:`_select_backend_or_hold`) sets this, so the
                round-robin can land on the member and the raw relay engages.
                The ``require_subscription`` and ``allow_subscription``
                filters are exclusive by intent: exactly one admission rule
                applies per selection.

        Returns:
            ``(provider, resolved_key, model, provider_config, backend_index)``.
            ``backend_index`` is ``-1`` in non-balancing mode.

        Raises:
            AllBackendsUnhealthyError: When no backend is healthy and none is
                close enough to cooldown expiry to be worth attempting.
        """
        if self._backends:
            n = len(self._backends)
            if require_subscription and not any(
                _is_subscription_provider(backend[0]) for backend in self._backends
            ):
                raise AllBackendsUnhealthyError([], 0, recoverable=False)

            # Check which backends are currently healthy (or cooldown expired)
            healthy_indices = []
            for idx in range(n):
                health = self._backend_health[idx]
                provider = self._backends[idx][0]
                if require_streaming and type(provider).stream_request is ProviderAdapter.stream_request:
                    continue
                if require_streaming and not provider.use_custom_transport:
                    continue
                if require_subscription and not _is_subscription_provider(provider):
                    continue
                # §16: a translated selection never lands on a subscription
                # member — its stored key is empty by construction, so the
                # dispatch could only answer a guaranteed 401.
                if not require_subscription and not allow_subscription and _is_subscription_provider(provider):
                    continue
                if health["healthy"]:
                    healthy_indices.append(idx)
                elif health["failed_at"] is not None:
                    elapsed = time.monotonic() - health["failed_at"]
                    if elapsed >= health["cooldown"]:
                        logger.info(
                            "Backend %s cooldown expired (%.0fs), retrying",
                            self._backends[idx][2].name,
                            elapsed,
                        )
                        health["healthy"] = True
                        health["failed_at"] = None
                        health["stream_error_count"] = 0
                        health["last_failure_kind"] = None
                        healthy_indices.append(idx)

            if healthy_indices:
                # Backup members are a reserve tier: they are skipped entirely
                # while any primary is healthy, so a metered API key standing
                # behind subscription plans only draws traffic once every plan
                # is in cooldown. Falls back to the full set when no primary is
                # healthy — which also covers an all-backup pool.
                primary_indices = [i for i in healthy_indices if not self._backend_is_backup[i]]
                tier = primary_indices or healthy_indices
                # Weight selection inversely by failure_count so repeatedly
                # failing backends are deprioritised among healthy peers.
                weights = []
                for i in tier:
                    w = 1.0 / (self._backend_health[i].get("failure_count", 0) + 1)
                    weights.append(w)
                idx = random.choices(tier, weights=weights, k=1)[0]
                backend = self._backends[idx]
                provider, key, profile = backend
                return provider, key, profile.model, profile.provider_config, idx  # type: ignore[union-attr]

            if require_streaming:
                logger.warning("All %d backends unhealthy or non-stream-capable", n)
            else:
                logger.warning("All %d backends unhealthy", n)
            # F28: When require_streaming is True and no backends support streaming,
            # raise AllBackendsUnhealthyError instead of falling back to non-streaming.
            stream_capable_count = sum(
                1
                for idx in range(n)
                if type(self._backends[idx][0]).stream_request is not ProviderAdapter.stream_request
                or self._backends[idx][0].use_custom_transport
            )
            if require_streaming and stream_capable_count == 0:
                backend_status = [
                    {
                        "name": self._backends[idx][2].name,
                        "healthy": False,
                        "remaining_cooldown": 0,
                        # Not a failure: these backends simply cannot stream.
                        "reason": "not_stream_capable",
                    }
                    for idx in range(n)
                ]
                self._stats_all_unhealthy += 1
                # Not a cooldown: no amount of waiting makes a backend
                # stream-capable, so the recovery hold must skip this raise.
                raise AllBackendsUnhealthyError(backend_status, 300, recoverable=False)
            candidates = []
            backend_status = []
            now = time.monotonic()
            for idx in range(n):
                provider = self._backends[idx][0]
                if require_streaming and type(provider).stream_request is ProviderAdapter.stream_request:
                    continue
                if require_streaming and not provider.use_custom_transport:
                    continue
                if require_subscription and not _is_subscription_provider(provider):
                    continue
                if not require_subscription and not allow_subscription and _is_subscription_provider(provider):
                    continue
                health = self._backend_health[idx]
                failed_at = health["failed_at"]
                remaining = 0
                if failed_at is not None:
                    elapsed = now - failed_at
                    remaining = max(0, int(health["cooldown"] - elapsed))
                backend_status.append(
                    {
                        "name": self._backends[idx][2].name,
                        "healthy": False,
                        "remaining_cooldown": remaining,
                        # Why this backend is in cooldown — surfaced in the
                        # all-unhealthy 503 so clients can tell a rate limit
                        # from a network outage.
                        "reason": health.get("last_failure_kind") or "unknown",
                    }
                )
                candidates.append((remaining, idx))
            if candidates:
                retry_after = min(remaining for remaining, _idx in candidates)
                if retry_after > _ALL_UNHEALTHY_FAST_FAIL_THRESHOLD:
                    self._stats_all_unhealthy += 1
                    raise AllBackendsUnhealthyError(backend_status, retry_after)
                near_retry_indices = [
                    idx for remaining, idx in candidates if remaining <= _ALL_UNHEALTHY_FAST_FAIL_THRESHOLD
                ]
                idx = random.choice(near_retry_indices)
                logger.warning(
                    "All backends unhealthy, attempting near-expiry backend %s (retry_after=%ds)",
                    self._backends[idx][2].name,
                    retry_after,
                )
            else:
                if require_subscription:
                    pool = [i for i in range(n) if _is_subscription_provider(self._backends[i][0])]
                    idx = random.choice(pool)
                else:
                    # §16: the gamble is bound by the same visibility as the
                    # passes above — a fully-cooled mixed pool raises rather
                    # than dispatching the member through an API-key path.
                    pool = [
                        i for i in range(n) if allow_subscription or not _is_subscription_provider(self._backends[i][0])
                    ]
                    if not pool:
                        self._stats_all_unhealthy += 1
                        raise AllBackendsUnhealthyError(backend_status, 0, recoverable=False)
                    idx = random.choice(pool)
            backend = self._backends[idx]
            provider, key, profile = backend
            return provider, key, profile.model, profile.provider_config, idx  # type: ignore[union-attr]

        return self._provider, self._resolved_key, self._model, self.__dict__.get("_provider_config") or {}, -1

    @staticmethod
    def _client_gone(request: web.Request) -> bool:
        # pragma: no mutate block
        """Return True when the client connection is closed or closing.

        aiohttp runs with ``handler_cancellation`` off, so a disconnected
        client does not cancel the handler; the connection is polled the same
        way ``_raise_if_client_gone`` does during a native preamble hold.

        Args:
            request: The inbound request whose transport is checked.

        Returns:
            True when the client can no longer read the eventual response.
        """
        return request.transport is None or request.transport.is_closing()

    @staticmethod
    def _debug_url(url: str) -> str:
        # pragma: no mutate block
        """Return the form of ``url`` safe to write to the debug log.

        ``--debug`` attaches a FileHandler on ``~/.cache/kitty/bridge.log``,
        the artifact a user attaches to a bug report, so a credential-bearing
        query value or userinfo component must not reach it verbatim
        (SYSTEM_DESIGN.md §9; KBR-156). Every DEBUG log line carrying a
        composed upstream URL goes through this helper rather than logging
        ``url`` raw — the redaction rule itself is
        :meth:`ProviderAdapter.redact_url_for_display
        <kitty.providers.base.ProviderAdapter.redact_url_for_display>`.

        Args:
            url: The upstream URL about to be logged.

        Returns:
            The redacted URL — userinfo dropped, query values and fragment
            masked, parameter names kept.
        """
        return ProviderAdapter.redact_url_for_display(url)

    #: Substrings that mark a header name as credential-bearing. Matched
    #: case-insensitively against the lowercased name; a name containing any
    #: of these has its value masked in the debug log.
    _CREDENTIAL_NAME_STROKES = ("auth", "key", "token", "cookie", "secret", "signature")

    @staticmethod
    def _debug_headers(headers: Mapping[str, str]) -> dict[str, str]:
        # pragma: no mutate block
        """Return a header mapping safe to write to the debug log.

        Headers cannot take the URL rule (mask every value) without
        destroying the diagnostic — non-credential headers are most of what
        a developer reads in a header dump. The rule is instead: a header
        whose **name**, lowercased, contains any of
        ``_CREDENTIAL_NAME_STROKES`` has its value replaced by the mask;
        every other header passes verbatim (SYSTEM_DESIGN.md §9.2).

        This deliberately diverges from KBR-143's "mask values
        indiscriminately, never by name" principle, which is right for
        query parameters — a guess that is wrong once leaks a key — but
        cannot be applied to headers without redacting the whole dump. The
        divergence is recorded in SYSTEM_DESIGN.md §9.2 so a future reader
        does not "fix" one rule to match the other.

        Args:
            headers: The header mapping about to be logged (for example
                ``dict(request.headers)``).

        Returns:
            A new dict with sensitive values replaced by the mask
            (``****``) and everything else — names and non-sensitive
            values — unchanged.
        """
        return {
            name: ("****" if any(stroke in name.lower() for stroke in BridgeServer._CREDENTIAL_NAME_STROKES) else value)
            for name, value in dict(headers).items()
        }

    async def _select_backend_or_hold(self, request: web.Request) -> AllBackendsUnhealthyError | None:
        # pragma: no mutate block
        """Select a backend, holding the request while recovery is near (KBR-243).

        On arrival with every backend cooling down, an immediate 503 makes the
        agent abandon the turn even though the outage is seconds from ending.
        While the soonest cooldown expiry falls strictly inside
        ``_RECOVERY_HOLD_WINDOW`` of the arrival, the request is held instead:
        sleep to the expiry (plus jitter, clamped to the window), re-select,
        and proceed the moment a backend is available.  The 503 is returned —
        built from the *latest* selection failure — only when no recovery fits
        inside the window, the raise is not a cooldown at all
        (``recoverable=False``), or the client disappears.

        Args:
            request: The inbound request.  The body is drained (best-effort)
                before each hold so the client is not left stalled mid-upload
                (aiohttp caches the read, so later iterations are no-ops), and
                the transport is polled before the first sleep and after each
                wake so no upstream request is fired for a gone reader.

        Returns:
            ``None`` when a backend was selected (directly or after holds), or
            the final :class:`AllBackendsUnhealthyError` to answer the request
            with.
        """
        try:
            # The arrival pick admits the subscription member (§16): the
            # round-robin may land on it, engaging the raw relay on Messages
            # and the routes' own rejections elsewhere.
            self._select_backend(allow_subscription=True)
            return None
        except AllBackendsUnhealthyError as exc:
            pending = exc
        arrival = time.monotonic()
        while pending.recoverable:
            elapsed = time.monotonic() - arrival
            if elapsed + pending.retry_after >= _RECOVERY_HOLD_WINDOW:
                break
            self._stats_recovery_holds += 1
            # The client may be mid-upload of a large body: drain it (cached,
            # so the handler's later parse is unchanged) before going quiet,
            # best-effort — a failed read must not abort the hold.
            try:
                await request.read()
            except Exception:
                logger.debug("Recovery hold could not drain the request body", exc_info=True)
            if self._client_gone(request):
                return pending
            sleep_for = min(
                pending.retry_after + _recovery_hold_jitter(),
                _RECOVERY_HOLD_WINDOW - elapsed,
            )
            logger.warning(
                "All backends cooling down; holding request for %.0fs (recovery hold)",
                sleep_for,
            )
            await asyncio.sleep(sleep_for)
            if self._client_gone(request):
                return pending
            try:
                self._select_backend(allow_subscription=True)
                logger.info(
                    "Backend recovered after %.0fs recovery hold; proceeding",
                    time.monotonic() - arrival,
                )
                return None
            except AllBackendsUnhealthyError as fresh:
                pending = fresh
        return pending

    def _get_backend_family(self, index: int) -> str:
        # pragma: no mutate block
        if not self._backends or index < 0 or index >= len(self._backends):
            return "default"
        provider = self._backends[index][0]
        provider_type = getattr(provider, "provider_type", None)
        if callable(provider_type):
            return str(provider_type())
        if provider_type is not None:
            return str(provider_type)
        return type(provider).__name__

    def _mark_backend_unhealthy(self, index: int, *, cooldown: int | None = None, failure_kind: str = "hard") -> None:
        # pragma: no mutate block
        """Mark a backend as unhealthy and log the event.

        failure_kind: "hard" (default), "stream", "transport", "rate_limit", "cloudflare", or "auth".
        - "hard" resets stream_error_count and transport_error_count.
        - "stream" increments stream_error_count, resets transport_error_count.
        - "transport" increments transport_error_count, resets stream_error_count.
        - "rate_limit" marks the backend unhealthy (429 response).
        - "cloudflare" marks the backend unhealthy (403 Cloudflare block).
        - "auth" sets a session-persistent cooldown (24h) for invalid credentials.

        - "defect" parks nothing: the failure is the bridge's own bug (KBR-328).
          It is logged at WARNING with the traceback, since the message alone
          does not locate the failing line.

        While the request is Claude Code's startup quota probe, only ``auth``
        and ``entitlement`` park (``_QUOTA_PROBE_PARKABLE_KINDS``, KBR-328).

        For backward compatibility, a short cooldown passed without an explicit
        failure_kind is treated as a stream error.
        """
        if not self._backends or index >= len(self._backend_health):
            return
        if failure_kind == "defect":
            logger.warning(
                "Backend %s not marked unhealthy: the failure is a bridge defect, not the backend's",
                self._backends[index][2].name,
                exc_info=True,
            )
            return
        if _quota_probe.get() and failure_kind not in _QUOTA_PROBE_PARKABLE_KINDS:
            logger.info(
                "Backend %s not marked unhealthy after %s error: the request was Claude Code's quota probe",
                self._backends[index][2].name,
                failure_kind,
            )
            return
        health = self._backend_health[index]
        health["healthy"] = False
        health["failed_at"] = time.monotonic()
        health["failure_count"] = health.get("failure_count", 0) + 1
        # Remember *why* so the all-unhealthy 503 can report the cause.
        health["last_failure_kind"] = failure_kind

        if failure_kind == "cloudflare":
            health["cloudflare_error_count"] = health.get("cloudflare_error_count", 0) + 1
            if health["cloudflare_error_count"] == 1:
                health["cooldown"] = _CLOUDFLARE_FIRST_HIT_COOLDOWN
            elif cooldown is not None:
                health["cooldown"] = cooldown
            else:
                health["cooldown"] = self._backend_cooldown
                if len(self._backends) == 1 and health["cooldown"] > _SINGLE_BACKEND_COOLDOWN_CAP:
                    health["cooldown"] = _SINGLE_BACKEND_COOLDOWN_CAP
                family = self._get_backend_family(index)
                family_health = self._family_cooldown.setdefault(
                    family,
                    {"abuse_count": 0, "failed_at": time.monotonic(), "cooldown": self._backend_cooldown},
                )
                family_health["abuse_count"] = family_health.get("abuse_count", 0) + 1
                family_health["failed_at"] = time.monotonic()
        elif failure_kind == "auth":
            health["cooldown"] = _AUTH_COOLDOWN
        elif failure_kind == "entitlement":
            # Plan / model entitlement error (e.g. 403 "requires a subscription"):
            # the request will not succeed for this profile until the user
            # upgrades, so park it for the session rather than cycling.
            health["cooldown"] = _ENTITLEMENT_COOLDOWN
        elif cooldown is not None:
            health["cooldown"] = cooldown
        else:
            health["cooldown"] = self._backend_cooldown
            # Single-backend profiles get a shorter cooldown on hard failures — no failover alternative
            if len(self._backends) == 1 and health["cooldown"] > _SINGLE_BACKEND_COOLDOWN_CAP:
                logger.debug(
                    "Capping single-backend cooldown from %ds to %ds",
                    health["cooldown"],
                    _SINGLE_BACKEND_COOLDOWN_CAP,
                )
                health["cooldown"] = _SINGLE_BACKEND_COOLDOWN_CAP

        if failure_kind == "transport":
            health["transport_error_count"] = health.get("transport_error_count", 0) + 1
            health["stream_error_count"] = 0
        elif failure_kind == "rate_limit":
            # A hinted rate-limit park says "upstream is throttling", not "the
            # stream broke": it must not feed the stream-error escalation
            # ladder, or a member flapping 429s would have its next transient
            # stream failure parked for a doubled cooldown (review round 3).
            health["stream_error_count"] = 0
            health["transport_error_count"] = 0
        elif failure_kind == "stream" or (cooldown is not None and cooldown <= self._backend_cooldown):
            health["stream_error_count"] = health.get("stream_error_count", 0) + 1
            health["transport_error_count"] = 0
        else:
            health["stream_error_count"] = 0
            health["transport_error_count"] = 0

        profile_name = self._backends[index][2].name
        cooldown_val = health["cooldown"]
        logger.info(
            "Backend %s marked unhealthy for %ds after %s error",
            profile_name,
            cooldown_val,
            failure_kind,
        )

    def _any_healthy_backend(
        self,
        *,
        require_streaming: bool = False,
        require_subscription: bool = False,
        allow_subscription: bool = False,
    ) -> bool:
        # pragma: no mutate block
        """Check whether a visible healthy backend remains.

        Args:
            require_streaming: Exclude providers without custom streaming support.
            require_subscription: Consider subscription relays only.
            allow_subscription: Admit subscription relays for an arrival pick.

        Returns:
            True when a backend visible under the same filters as the paired
            :meth:`_select_backend` is healthy or its cooldown has expired.
        """
        if not self._backends:
            return False
        for idx, health in enumerate(self._backend_health):
            provider = self._backends[idx][0]
            if require_streaming and type(provider).stream_request is ProviderAdapter.stream_request:
                continue
            if require_streaming and not provider.use_custom_transport:
                continue
            if require_subscription and not _is_subscription_provider(provider):
                continue
            # Same visibility as the paired selection: a guard that passes on
            # a member the selection will refuse turns the exclusion into an
            # uncaught AllBackendsUnhealthyError (§16).
            if not require_subscription and not allow_subscription and _is_subscription_provider(provider):
                continue
            if health["healthy"]:
                return True
            # Check if cooldown has expired
            if health["failed_at"] is not None:
                elapsed = time.monotonic() - health["failed_at"]
                if elapsed >= health["cooldown"]:
                    return True
        return False

    def _mark_backend_healthy(self, index: int) -> None:
        # pragma: no mutate block
        """Reset a backend to healthy state after a successful request.

        Resets ``healthy``, ``failed_at``, ``stream_error_count``, and
        ``transport_error_count``.  Does **not** reset ``failure_count``
        (cumulative lifetime statistic).
        """
        if not self._backends or index >= len(self._backend_health) or index < 0:
            return
        health = self._backend_health[index]
        health["healthy"] = True
        health["failed_at"] = None
        health["stream_error_count"] = 0
        health["transport_error_count"] = 0
        health["last_failure_kind"] = None
        # F21: decay cloudflare count instead of resetting — prevents thrash loop
        health["cloudflare_error_count"] = max(0, health.get("cloudflare_error_count", 0) - 1)

    def _decide_cloudflare_action(
        self,
        *,
        attempt: int,
        max_attempts: int,
        cf_retried: set[int],
    ) -> str:
        # pragma: no mutate block
        idx = self._current_backend_idx
        if idx not in cf_retried:
            cf_retried.add(idx)
            return "retry_same"
        self._mark_backend_unhealthy(idx, failure_kind="cloudflare")
        if self._any_healthy_backend() and attempt < max_attempts - 1:
            return "failover"
        return "surface"

    def _get_stream_error_cooldown(self, backend_idx: int) -> int:
        # pragma: no mutate block
        """Return cooldown for a transient stream error on the given backend.

        Uses exponential backoff starting at 30s, doubling on repeated failures.
        """
        if not self._backends or backend_idx < 0:
            return 30
        health = self._backend_health[backend_idx]
        # First failure: start at 30s regardless of initial cooldown
        if health["healthy"] or health.get("stream_error_count", 0) == 0:
            return 30
        count = int(health.get("stream_error_count", 0))
        return int(min(30 * (2**count), self._backend_cooldown))

    def _get_transport_error_cooldown(self, backend_idx: int) -> int:
        # pragma: no mutate block
        """Return cooldown for a transport/connection-reset failure.

        Uses the configured backend_cooldown as base and escalates by 50%
        for each consecutive transport failure, capped at 2x the base.
        """
        if not self._backends or backend_idx < 0:
            return self._backend_cooldown
        health = self._backend_health[backend_idx]
        count = health.get("transport_error_count", 0)
        base = self._backend_cooldown
        cooldown = int(base * (1.5**count))
        return min(cooldown, base * 2)

    @staticmethod
    def _is_upstream_stream_error(chunk: dict) -> bool:
        # pragma: no mutate block
        """Return True if a streaming chunk from the upstream contains an error."""
        # Chat Completions error in SSE data
        if chunk.get("error") is not None:
            return True
        # OpenAI-style error wrapper
        if chunk.get("type") == "error":
            return True
        # Some providers nest it in choices
        choices = chunk.get("choices", [])
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta", {})
            if delta.get("type") == "error" or delta.get("error") is not None:
                return True
        return False

    @staticmethod
    def _error_response(data: dict, *, status: int = 400, headers: dict | None = None) -> web.Response:
        # pragma: no mutate block
        hdrs = {"Connection": "close"}
        if headers:
            hdrs.update(headers)
        return web.json_response(data, status=status, headers=hdrs)

    @staticmethod
    def _all_unhealthy_payload(exc: AllBackendsUnhealthyError) -> dict:
        # pragma: no mutate block
        """Compute the protocol-agnostic cause payload for the all-unhealthy 503.

        The message names the soonest retry window and, per backend, the
        failure kind that took it down and when it becomes retryable — so a
        rate limit is distinguishable from a network outage without reading
        the bridge log.

        Args:
            exc: The selection failure carrying per-backend status dicts.
                Legacy callers pass dicts with only ``name``, so every key is
                read with a default.

        Returns:
            A dict with ``message``, ``retry_after`` and a ``backends`` list of
            ``{name, reason, remaining_cooldown}`` entries.
        """
        # Per-backend (name, reason, cooldown) triples; absent keys fall back
        # to unknown so a minimal dict can never raise here.
        entries = [
            (
                backend.get("name") or "backend",
                backend.get("reason") or "unknown",
                backend.get("remaining_cooldown"),
            )
            for backend in exc.backends
        ]

        # Unanimous known causes get a cause-specific headline; a pool of
        # non-stream-capable backends is not a failure at all and says so;
        # anything else keeps the neutral headline with the detail inline.
        reasons = [reason for _name, reason, _cooldown in entries]
        if reasons and all(reason == "not_stream_capable" for reason in reasons):
            headline = (
                f"No stream-capable backend is available ({len(entries)} backends cannot stream)"
            )
        elif reasons and len(set(reasons)) == 1 and reasons[0] in _CAUSE_HEADLINES:
            headline = f"All {len(entries)} backends {_CAUSE_HEADLINES[reasons[0]]}"
        else:
            headline = f"All {len(entries)} backends are currently unavailable"

        def _describe(name: str, reason: str, cooldown: int | None) -> str:
            """Render one backend as ``name (reason[, ready in Ns])``."""
            if cooldown is None:
                return f"{name} ({reason})"
            return f"{name} ({reason}, ready in {cooldown}s)"

        detail = "; ".join(_describe(*entry) for entry in entries)
        message = f"{headline}: {detail}. Retry after {exc.retry_after}s." if detail else (
            f"{headline}. Retry after {exc.retry_after}s."
        )
        return {
            "message": message,
            "retry_after": exc.retry_after,
            "backends": [
                {"name": name, "reason": reason, "remaining_cooldown": cooldown}
                for name, reason, cooldown in entries
            ],
        }

    @staticmethod
    def _all_unhealthy_response(exc: AllBackendsUnhealthyError, *, style: str = "anthropic") -> web.Response:
        # pragma: no mutate block
        """Build the 503 response for an AllBackendsUnhealthyError.

        Includes a ``Retry-After`` header (in seconds) so clients can back off
        instead of retrying immediately.  The envelope is protocol-native — the
        bridge renders per-protocol shapes for all its other errors, so the
        shared cause payload is wrapped in whichever dialect the calling
        endpoint speaks.

        Every type/code/status below is the retryable class of its own
        protocol: Anthropic ``api_error`` (500-class), OpenAI
        ``upstream_error`` (clients retry >=500 by status), Google
        ``UNAVAILABLE``.  Cause-specific types such as ``authentication_error``
        would be non-retryable classes and could make a transient outage look
        fatal, so the cause rides in the message and ``backends`` only.

        Args:
            exc: The selection failure carrying per-backend status dicts.
            style: Error dialect of the calling endpoint — ``"anthropic"``
                (``/v1/messages``), ``"openai_chat"`` (``/v1/chat/completions``),
                ``"openai_responses"`` (``/v1/responses``), or ``"google"``
                (Gemini ``generateContent``).

        Returns:
            The 503 JSON response with ``Retry-After`` and an enriched,
            protocol-native body.
        """
        logger.error(
            "All %d backends unhealthy; returning 503 with Retry-After=%ds",
            len(exc.backends),
            exc.retry_after,
        )
        payload = BridgeServer._all_unhealthy_payload(exc)
        # The anthropic branch mixes a top-level string key with nested dicts, so the
        # union has to be declared up front rather than inferred from the first branch.
        body: dict
        if style == "openai_chat":
            body = {
                "error": {
                    "type": "upstream_error",
                    "message": payload["message"],
                    "retry_after": payload["retry_after"],
                    "backends": payload["backends"],
                }
            }
        elif style == "openai_responses":
            body = {
                "error": {
                    "code": "upstream_error",
                    "message": payload["message"],
                    "retry_after": payload["retry_after"],
                    "backends": payload["backends"],
                }
            }
        elif style == "google":
            body = {
                "error": {
                    "code": 503,
                    "message": payload["message"],
                    "status": "UNAVAILABLE",
                    "backends": payload["backends"],
                }
            }
        else:  # anthropic
            body = {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": payload["message"],
                    "retry_after": payload["retry_after"],
                    "backends": payload["backends"],
                },
            }
        return BridgeServer._error_response(body, status=503, headers={"Retry-After": str(exc.retry_after)})

    def _empty_response_context(self, upstream_error: str | None = None) -> dict:
        # pragma: no mutate block
        """Build diagnostic context for empty-response fallback text.

        When ``upstream_error`` is provided, the actual upstream error message
        is used in the fallback instead of the generic empty-response text.
        """
        ctx: dict = {}
        if upstream_error:
            ctx["upstream_error"] = upstream_error
        if self._backends and 0 <= self._current_backend_idx < len(self._backends):
            provider = self._backends[self._current_backend_idx][0]
            ctx["provider"] = provider.provider_type
            ctx["model"] = self._active_model or ""
            total = 1 + len(_EMPTY_RETRY_DELAYS) + len(_EMPTY_FINAL_DELAYS)
            ctx["attempts"] = total
        return ctx

    @staticmethod
    def _is_empty_cc_response(cc_response: dict) -> bool:
        """Return True if a Chat Completions response has no content, tool calls, or reasoning.

        Used to detect empty upstream responses (HTTP 200 but no meaningful
        output). Two arms by upstream wire shape:

        * **Messages-shaped** (``type == "message"``) — mirrors
          :meth:`PreambleHold._block_start_releases` (Q14 D1). A block whose
          type is not ``text``, ``thinking``, or ``redacted_thinking`` is
          content; a ``text`` block counts when its text is non-empty
          (whitespace included). Thinking blocks do **not** count, so a
          Messages thinking-only reply is judged empty and the ladder
          retries — consistent with the streaming hold, which also does not
          release on a thinking block.

        * **Chat-Completions-shaped** (default arm, KBR-277; widened by KBR-285) — counts
          the same six shapes the streaming predicate
          (:func:`_cc_chunk_carries_content` at ``server.py:1679``) counts, in
          the streaming predicate's clause order: non-empty string ``content``,
          non-empty list ``content`` (multimodal parts), non-empty ``tool_calls``
          list, truthy dict legacy ``function_call``, non-empty string ``refusal``,
          non-empty string ``reasoning_content``. The ``reasoning_content``
          clause is the **literal mirror** of the streaming predicate's last
          clause (``isinstance(..., str) and ... != ""``); the four new clauses
          carry no ``.strip()`` drift and take the streaming-side spelling on both
          sides. The mirror is deliberate so mutation testing side-by-side catches
          any divergence. A reply that carries only ``refusal``, only
          ``function_call``, or only a list of content parts therefore succeeds
          on the first attempt on both routes (KBR-248 + KBR-276 streaming,
          KBR-277 + KBR-285 non-streaming).

        The ``content`` clause keeps ``.strip()`` (whitespace-only content
        is empty) while ``reasoning_content`` uses ``!= ""`` (whitespace-only
        thinking still occupies a thinking block). This asymmetry is
        pre-existing drift, not a recorded decision; ``TEST_SUITE.md`` D6
        covers only the empty-string case. Aligning the two is not KBR-277's
        scope.

        Args:
            cc_response: The upstream response dict, in whatever shape the
                upstream speaks.

        Returns:
            True when the reply carries no content the user would render.
        """
        if cc_response.get("type") == "message":
            # A null `content` is an empty reply, not a crash (KBR-328). A bare
            # string is the model's text; any other non-list shape is empty.
            raw_content = cc_response.get("content")
            if isinstance(raw_content, str):
                return raw_content == ""
            content_blocks = raw_content if isinstance(raw_content, list) else []
            # D1 decides by type, mirroring PreambleHold._block_start_releases: any block
            # whose type is not text/thinking/redacted_thinking is content, however unknown
            # the type, and a text block counts when its text is non-empty (whitespace too).
            return not any(
                isinstance(block, dict)
                and (
                    block.get("type") not in {"text", "thinking", "redacted_thinking"}
                    or (
                        block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                        and block.get("text") != ""
                    )
                )
                for block in content_blocks
            )
        choices = cc_response.get("choices", [])
        if not choices:
            return True
        message = choices[0].get("message", {})
        content = message.get("content")
        tool_calls = message.get("tool_calls", [])
        function_call = message.get("function_call")
        refusal = message.get("refusal")
        reasoning_content = message.get("reasoning_content")
        has_text = isinstance(content, str) and content.strip()
        # KBR-285: the four clauses below mirror _cc_chunk_carries_content's
        # widened set in its clause order (server.py:1665-1679). They take the
        # streaming-side spelling on both sides — only the string-``content``
        # clause above keeps the documented ``.strip()`` drift.
        has_multimodal = isinstance(content, list) and bool(content)
        has_function_call = isinstance(function_call, dict) and bool(function_call)
        has_refusal = isinstance(refusal, str) and refusal != ""
        # KBR-277: literal mirror of _cc_chunk_carries_content's last clause (server.py:1679).
        # Mirror byte-for-byte so mutation testing on the two predicates side-by-side catches
        # any divergence.
        has_reasoning = isinstance(reasoning_content, str) and reasoning_content != ""
        return not (
            has_text
            or has_multimodal
            or tool_calls
            or has_function_call
            or has_refusal
            or has_reasoning
        )

    @staticmethod
    def _is_non_retryable_reply(cc_response: dict) -> bool:
        # pragma: no mutate block
        """Return True when no retry can improve on this reply, so the ladder returns it at once.

        True for a reply that carries content — the ladder's success path — and for a D3
        truncation (KBR-235): a Messages-shaped reply stopped before content by
        ``max_tokens`` or ``model_context_window_exceeded`` is not improved by a retry,
        so the ladder ends and the Messages handler renders the D3 ``400``.

        Args:
            cc_response: The upstream response dict, in whatever shape the upstream speaks.

        Returns:
            True when the empty-response ladder must stop and hand the reply to its caller.
        """
        if not BridgeServer._is_empty_cc_response(cc_response):
            return True
        return (
            cc_response.get("type") == "message" and cc_response.get("stop_reason") in _NATIVE_TRUNCATING_STOP_REASONS
        )

    @staticmethod
    def _messages_truncation_before_content(cc_response: dict) -> str | None:
        # pragma: no mutate block
        """Return the stop reason when a Messages-shaped reply truncated before any content.

        Q14 D3 (``TEST_SUITE.md`` §11): a reply whose stop reason is ``max_tokens`` or
        ``model_context_window_exceeded`` and that carried no content is a truncation no
        retry can improve, so the empty-response ladder ends on that attempt and the
        Messages handler answers with the D3 ``400`` instead of a blank reply.

        Args:
            cc_response: The upstream response dict, in whatever shape the upstream speaks.

        Returns:
            The truncating stop reason, or ``None`` when the reply is not a D3 truncation.
        """
        if cc_response.get("type") != "message":
            return None
        stop_reason: str | None = cc_response.get("stop_reason")
        if stop_reason not in _NATIVE_TRUNCATING_STOP_REASONS:
            return None
        if not BridgeServer._is_empty_cc_response(cc_response):
            return None
        return stop_reason

    @staticmethod
    def _chunk_has_finish_reason(chunk: dict) -> bool:
        # pragma: no mutate block
        """Return True if a streaming chunk contains a finish_reason."""
        choices = chunk.get("choices", [])
        if choices and isinstance(choices[0], dict):
            return choices[0].get("finish_reason") is not None
        return False

    @staticmethod
    def _chunk_finish_reason(chunk: dict) -> str | None:
        # pragma: no mutate block
        """Return the raw Chat Completions ``finish_reason`` of a finish chunk.

        KBR-99 (S12): the translated route's D3 check needs the upstream's own
        spelling at buffering time — the translated stop reason only exists
        inside the buffered event strings, which the gate would have to
        re-parse. ``TranslationEngine.map_finish_reason`` maps ``length`` to
        ``max_tokens`` and passes unknown spellings through unchanged, so the
        check at the gate compares against ``_NATIVE_TRUNCATING_STOP_REASONS``
        exactly as the native route does.

        Args:
            chunk: The upstream Chat Completions chunk.

        Returns:
            The finish reason string, or ``None`` when the chunk carries none.
        """
        choices = chunk.get("choices", [])
        if choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            return reason if isinstance(reason, str) else None
        return None

    def _select_backend(
        self,
        *,
        require_streaming: bool = False,
        require_subscription: bool = False,
        allow_subscription: bool = False,
    ) -> _BackendContext:
        # pragma: no mutate block
        """Select next backend and set active fields for the current request.

        When require_streaming is True, only selects backends whose provider
        overrides stream_request() from the base ProviderAdapter. When
        require_subscription is True, only selects subscription backends: the
        relay's own attempts, whose raw request carries Claude Code's identity. By
        default (``allow_subscription=False``) a translated selection skips
        subscription backends entirely — they carry no stored credential and
        cannot authenticate a translated dispatch (§16); only the arrival
        pick admits them.

        Returns a dict with ``provider``, ``key``, ``model``, and ``idx``
        that can be used for assertion / testing.  Production code should
        read these via the context-var-aware properties
        (``_active_provider``, ``_current_backend_idx``, etc.).
        """
        provider, key, model, provider_config, backend_idx = self._get_next_backend(
            require_streaming=require_streaming,
            require_subscription=require_subscription,
            allow_subscription=allow_subscription,
        )
        self._active_provider = provider
        self._active_key = key
        self._active_model = model
        self._active_provider_config = provider_config
        self._current_backend_idx = backend_idx

        # The attempt ordinal rides on the same ContextVar that already makes
        # selection concurrency-safe: attempt 1 is the request itself, later
        # attempts are its failovers or retries.  aiohttp runs each request in
        # its own task (a fresh context copy), so a keep-alive peer cannot leak
        # a non-zero ordinal into the next request.
        previous = _backend_context.get(_EMPTY_CTX)
        attempt = previous.get("attempt", 0) + 1

        # Isolate this selection for the current request.  Concurrent
        # requests within the same event loop get their own ContextVar
        # value and never see this one, even if the instance fields are
        # overwritten by another request's _select_backend().
        result: _BackendContext = {
            "provider": provider,
            "key": key,
            "model": model,
            "idx": backend_idx,
            "provider_config": provider_config,
            "attempt": attempt,
        }
        _backend_context.set(result)
        self._record_attempt(backend_idx, model, attempt, previous.get("idx"))
        return result

    def _record_attempt(self, backend_idx: int, model: str | None, attempt: int, previous_idx: int | None) -> None:
        # pragma: no mutate block
        """Record one upstream attempt in the session attribution counters.

        A re-selection only counts as a failover when it lands on a *different*
        backend. Several paths re-select after an empty-but-successful response,
        and the weighted draw can return the same member; counting those as
        failovers would inflate the one number this record exists to make
        trustworthy.

        Args:
            backend_idx: Index of the selected backend, or ``-1`` in
                single-backend mode.
            model: The backend's real model — the name the work should be
                attributed to, not the alias the client asked for.
            attempt: The 1-based ordinal of this selection within its request.
            previous_idx: Index selected earlier in the same request, or
                ``None`` when this is the request's first selection.
        """
        self._stats_attempts += 1
        if attempt == 1:
            self._stats_requests += 1
        elif backend_idx != previous_idx:
            self._stats_failovers += 1
        else:
            self._stats_retries += 1
        self._stats_backend_attempts[backend_idx] = self._stats_backend_attempts.get(backend_idx, 0) + 1
        self._model_stats(model)["attempts"] += 1

    def _attribution_headers(self) -> dict[str, str]:
        # pragma: no mutate block
        """Return the ``X-Kitty-*`` headers describing the current request's backend.

        Names the backend selected when the headers are sent. No stream
        switches backend once content reached the client (KBR-183), so on the
        Messages path, which sends headers with the first content, this is the
        backend that produced the response; the other handlers send headers
        before their first attempt, so a pre-emission failover leaves them
        naming a backend that produced nothing. ``/stats`` and the session
        summary — which count every attempt — remain the authoritative record.

        Returns:
            ``X-Kitty-Backend`` and ``X-Kitty-Tier``, plus ``X-Kitty-Model``
            when a model override is configured; or an empty dict when no
            backend was selected for this request (``/healthz``, ``/stats``).
        """
        ctx = _backend_context.get(_EMPTY_CTX)
        if "idx" not in ctx:
            return {}
        idx = ctx["idx"]
        if self._backends and 0 <= idx < len(self._backends):
            name = self._backends[idx][2].name
            tier = "backup" if self._backend_is_backup[idx] else "primary"
        else:
            name = self._profile_name
            tier = "primary"
        headers = {
            "X-Kitty-Backend": _header_value(name),
            "X-Kitty-Tier": tier,
        }
        # No configured model means the client's own model was passed through;
        # an empty header would assert an attribution the bridge cannot make.
        model = ctx.get("model")
        if model:
            headers["X-Kitty-Model"] = _header_value(model)
        return headers

    #: User-facing text for an irreducible conversation (KBR-5).
    #:
    #: Downstream only — it must never be written into an upstream request.
    #: It names the product deliberately: the user needs to know which part of
    #: their stack is speaking, and this string never leaves the machine.
    #: It does **not** blame the system prompt, which the old message did
    #: wrongly; the guaranteed-fit fallback always keeps a non-system block, so
    #: a large system prompt alone cannot cause this.
    _COMPACTION_FAILED_MESSAGE = (
        "Kitty Bridge could not reduce this conversation to something the model can accept: "
        "after compaction no messages were left to send. This usually means the conversation "
        "contains a tool result whose matching tool call was lost. Start a new conversation "
        "(/clear), or switch to a model with a larger context window."
    )

    @staticmethod
    def _compaction_failed_response(*, style: str = "anthropic") -> web.Response:
        # pragma: no mutate block
        """Build the 400 returned when no non-system message survives compaction.

        The envelope is protocol-native, matching :meth:`_all_unhealthy_response`
        rather than :meth:`_check_request_size` (which renders one Anthropic
        shape on every protocol): a Gemini CLI cannot parse an Anthropic error.

        Every body carries ``error.reason == "compaction_failed"``.
        ``_check_request_size`` returns a byte-identical 400 envelope from the
        very next line of each handler, so without this marker a test could not
        tell the two rejections apart — and neither can an operator reading a
        log.

        Args:
            style: Error dialect of the calling endpoint — ``"anthropic"``
                (``/v1/messages``), ``"openai_chat"`` (``/v1/chat/completions``),
                ``"openai_responses"`` (``/v1/responses``), or ``"google"``
                (Gemini ``generateContent``).

        Returns:
            The 400 JSON response in the requested dialect.
        """
        logger.warning("Compaction left no sendable message; returning 400 (%s dialect)", style)
        message = BridgeServer._COMPACTION_FAILED_MESSAGE
        body: dict
        if style == "openai_chat":
            body = {"error": {"message": message, "type": "invalid_request_error", "reason": "compaction_failed"}}
        elif style == "openai_responses":
            body = {"error": {"code": "invalid_request", "message": message, "reason": "compaction_failed"}}
        elif style == "google":
            body = {
                "error": {
                    "code": 400,
                    "message": message,
                    "status": "INVALID_ARGUMENT",
                    "reason": "compaction_failed",
                }
            }
        else:
            body = {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message, "reason": "compaction_failed"},
            }
        return BridgeServer._error_response(body)

    def _model_stats(self, model: str | None) -> dict[str, int]:
        # pragma: no mutate block
        """Return the mutable attribution record for a real model name.

        Args:
            model: The backend's model, or ``None`` when no override is
                configured and the client's own model is passed through — that
                case is recorded under the empty string.

        Returns:
            The record for that model, created zeroed on first use.
        """
        return self._stats_models.setdefault(
            model or "",
            {"attempts": 0, "completions": 0, "input_tokens": 0, "output_tokens": 0},
        )

    def _session_stats(self) -> dict:
        # pragma: no mutate block
        """Build the machine-readable record of what actually served this session.

        This is the single document behind ``GET /stats`` and the shutdown
        summary file, so the two can never disagree. In ``balancing`` mode
        ``failovers == 0`` on a completed session is the explicit refutation of
        a "the provider was unavailable" story; in ``single`` mode it is
        structurally zero and carries no signal, so read ``mode`` first.

        Three caveats a consumer needs: ``attempts`` counts backend
        *selections*, not upstream POSTs — same-backend HTTP retries inside one
        selection are not counted; ``all_backends_unhealthy`` counts every
        raise, including ones a failover loop absorbed without the client
        seeing a 503; and ``requests`` counts requests that *reached a
        backend*, so one rejected because the whole pool was in cooldown raises
        ``all_backends_unhealthy`` without incrementing ``requests``.
        ``recovery_holds`` (KBR-243) counts hold *starts* — sleeps begun while
        waiting out a cooldown — not requests, so one request held twice
        reports twice.

        Returns:
            A JSON-serialisable dict describing the session.
        """
        now = time.monotonic()
        backends: list[dict] = []
        # Balancing pools describe every member, healthy or not, so a consumer
        # can see the backend that was never contacted as well as the one that
        # served everything.
        if self._backends:
            for idx, (provider, _key, profile) in enumerate(self._backends):
                health = self._backend_health[idx]
                remaining = 0
                if not health["healthy"] and health["failed_at"] is not None:
                    remaining = max(0, int(health["cooldown"] - (now - health["failed_at"])))
                backends.append(
                    {
                        "name": profile.name,
                        "provider": provider.provider_type,
                        "model": profile.model,
                        "tier": "backup" if self._backend_is_backup[idx] else "primary",
                        "attempts": self._stats_backend_attempts.get(idx, 0),
                        "healthy": health["healthy"],
                        "remaining_cooldown": remaining,
                        "cooldown_events": health.get("failure_count", 0),
                        "malformed_tool_use": self._stats_malformed_tool_use.get(idx, 0),
                        "thinking_stripped": self._stats_thinking_stripped.get(idx, 0),
                    }
                )
        else:
            # Single-backend mode has no health tracking, but consumers must
            # parse one shape regardless of how the bridge was launched.
            backends.append(
                {
                    "name": self._profile_name,
                    "provider": self._provider.provider_type,
                    "model": self._model,
                    "tier": "primary",
                    "attempts": self._stats_backend_attempts.get(-1, 0),
                    "healthy": True,
                    "remaining_cooldown": 0,
                    "cooldown_events": 0,
                    "malformed_tool_use": self._stats_malformed_tool_use.get(-1, 0),
                    "thinking_stripped": self._stats_thinking_stripped.get(-1, 0),
                }
            )
        return {
            "profile": self._profile_name,
            "mode": "balancing" if self._backends else "single",
            # Two bridges can be pointed at one summary path (the environment
            # variable is inherited by children), so the record has to say
            # which process wrote it.
            "pid": os.getpid(),
            "port": self._port,
            "started_at": self._started_at,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "requests": self._stats_requests,
            "attempts": self._stats_attempts,
            "failovers": self._stats_failovers,
            "retries": self._stats_retries,
            "all_backends_unhealthy": self._stats_all_unhealthy,
            "recovery_holds": self._stats_recovery_holds,
            "malformed_tool_use": sum(self._stats_malformed_tool_use.values()),
            "thinking_stripped": sum(self._stats_thinking_stripped.values()),
            "models_served": {model: dict(record) for model, record in self._stats_models.items()},
            "backends": backends,
        }

    def _record_malformed_tool_use(self) -> None:
        # pragma: no mutate block
        """Count one malformed ``tool_use`` against the serving backend.

        Surfaced by ``GET /stats`` and the shutdown summary so the signal
        survives a run without ``--debug``, where the auditor's WARNING reaches
        no handler. Diagnostics only: never consulted for health or routing.
        """
        idx = self._current_backend_idx
        self._stats_malformed_tool_use[idx] = self._stats_malformed_tool_use.get(idx, 0) + 1

    def _record_thinking_stripped(self) -> None:
        # pragma: no mutate block
        """Count one M17 or M34 thinking strip against the serving backend.

        Surfaced by ``GET /stats`` and the shutdown summary next to
        ``malformed_tool_use`` (KBR-228, ticket comment 4, item 2). Diagnostics
        only: never consulted for health or routing.
        """
        idx = self._current_backend_idx
        self._stats_thinking_stripped[idx] = self._stats_thinking_stripped.get(idx, 0) + 1

    def _recover_unsupported_redacted_thinking(self, status: int, error_body: object, upstream_body: dict) -> bool:
        # pragma: no mutate block
        """Strip ``redacted_thinking`` after this backend refused it, and remember the backend.

        Args:
            status: The upstream HTTP status code.
            error_body: The upstream error body, as text or as a parsed dict.
            upstream_body: The serialized body that was rejected, edited as
                :func:`_strip_redacted_thinking_blocks` describes.

        Returns:
            True when blocks were removed and the caller should retry the same backend.
        """
        if not _is_redacted_thinking_unsupported_error(status, error_body):
            return False
        if not _strip_redacted_thinking_blocks(upstream_body):
            return False
        self._redacted_thinking_strip_backends.add(self._current_backend_idx)
        self._record_thinking_stripped()
        logger.warning(
            "Backend does not support redacted_thinking (status %d) — stripped those blocks and "
            "retrying the same backend; later requests to it will omit them",
            status,
        )
        return True

    def _backend_label(self) -> str:
        # pragma: no mutate block
        """Return a short identifier for the backend currently serving.

        Used to point a diagnostic warning at a specific pool member, which is
        the difference between "something returned garbage" and "this profile
        returned garbage" when a balancing pool is in play.

        Returns:
            The profile name in balancing mode, otherwise the provider type.
        """
        idx = self._current_backend_idx
        if self._backends and 0 <= idx < len(self._backends):
            return str(self._backends[idx][2].name)
        return str(getattr(self._active_provider, "provider_type", type(self._active_provider).__name__))

    def _audit_response_tool_use(self, result: object, schemas: dict[str, dict]) -> None:
        # pragma: no mutate block
        """Report every ``tool_use`` block in a non-streaming Messages response.

        The streaming paths assemble their blocks incrementally; a complete
        response already carries them, so this only has to walk ``content``.

        Args:
            result: The Messages API response body being returned to the client.
            schemas: Declared tool schemas from :func:`collect_tool_schemas`.
        """
        try:
            if not isinstance(result, dict):
                return
            content = result.get("content")
            if not isinstance(content, list):
                return
            backend = self._backend_label()
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    report_tool_use(
                        block.get("name", ""),
                        block.get("input"),
                        schemas,
                        backend=backend,
                        on_anomaly=self._record_malformed_tool_use,
                    )
        except Exception as exc:
            # Diagnostics must never break a response that is otherwise fine.
            logger.debug("%s auditing failed, continuing: %s: %s", AUDIT_MARKER, type(exc).__name__, exc)

    def _log_backend_selection(self) -> None:
        # pragma: no mutate block
        """Log diagnostic info about the currently selected backend."""
        idx = self._current_backend_idx
        provider = self._active_provider
        if self._backends and idx >= 0:
            profile_name = self._backends[idx][2].name
            healthy = self._backend_health[idx]["healthy"]
            logger.debug(
                "Selected backend: profile=%s provider=%s model=%s healthy=%s idx=%d",
                profile_name,
                getattr(provider, "provider_type", type(provider).__name__),
                self._active_model,
                healthy,
                idx,
            )
        else:
            logger.debug(
                "Selected backend: provider=%s model=%s (single-backend)",
                getattr(provider, "provider_type", type(provider).__name__),
                self._active_model,
            )

    @property
    def port(self) -> int:
        # pragma: no mutate block
        return self._port

    @property
    def log_path(self) -> Path | None:
        # pragma: no mutate block
        return self._log_path

    # ── Debug Logging ─────────────────────────────────────────────────────

    def _setup_debug_logging(self) -> Path | None:
        # pragma: no mutate block
        """Configure file-based debug logging if debug mode is enabled. Returns log path or None."""
        if not self._debug:
            return None

        # Resolve effective log path: custom string path or default
        log_path = Path(self._debug) if isinstance(self._debug, str) else _DEBUG_LOG_PATH

        log_path.parent.mkdir(parents=True, exist_ok=True)

        def _attach_debug_file_handler(target: logging.Logger) -> None:
            """Point one debug-log handler at ``target``, deduped on re-entry.

            Args:
                target: The logger to attach the file handler to.
            """
            target.setLevel(logging.DEBUG)
            # Avoid duplicate handlers on repeated calls
            has_debug_handler = any(
                isinstance(h, logging.FileHandler) and getattr(h, "_kitty_bridge_log", False)
                for h in target.handlers
            )
            if not has_debug_handler:
                fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
                fh._kitty_bridge_log = True  # type: ignore[attr-defined]
                fh.setLevel(logging.DEBUG)
                fh.setFormatter(
                    logging.Formatter(
                        "%(asctime)s.%(msecs)03d %(levelname)-5s %(name)s │ %(message)s",
                        datefmt="%H:%M:%S",
                    )
                )
                target.addHandler(fh)

        # The budget-resolution logger is a SIBLING of ``kitty.bridge`` in the
        # logging tree: its records propagate to root, never through the
        # bridge logger's handlers, and with no level of its own they die at
        # root's WARNING default before any handler is consulted. Without its
        # own attachment, both compaction-budget notices were undeliverable
        # via --debug — the KBR-170 shadow notice and, since KBR-151, the
        # default-fallback line.
        _attach_debug_file_handler(logging.getLogger("kitty.bridge"))
        _attach_debug_file_handler(logging.getLogger("kitty.providers.model_context"))

        # Wire process-level crash handlers so any C-level crash (SIGSEGV)
        # or unhandled Python exception writes to the same debug log.
        _setup_crash_handlers(log_path)

        return log_path

    def _log_usage(self, usage: dict | None) -> None:
        # pragma: no mutate block
        """Record a completed upstream call and append a JSONL usage entry.

        Attribution counting happens unconditionally — it is what tells a
        consumer which real model the cost belongs to — while the usage log
        file stays behind the opt-in ``--logging`` flag.

        Fire-and-forget: file failures are logged but never raised.

        Args:
            usage: The upstream ``usage`` block, or ``None`` when the response
                carried none.
        """
        usage = usage or {}

        # Attribute the completion and its tokens to the backend's real model.
        model_record = self._model_stats(self._active_model)
        model_record["completions"] += 1
        model_record["input_tokens"] += _token_count(usage.get("prompt_tokens"))
        model_record["output_tokens"] += _token_count(usage.get("completion_tokens"))

        if not self._logging_enabled:
            return
        try:
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "profile": self._profile_name,
                "provider": self._active_provider.provider_type,
                "model": self._active_model or "",
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            }
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            self._usage_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._usage_log_path.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception as exc:
            logger.debug("Failed to write usage log: %s", exc)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def _should_warn_no_tls(self) -> bool:
        # pragma: no mutate block
        """Return True if binding to non-localhost without TLS."""
        if self._tls_cert and self._tls_key:
            return False
        host = self._host
        return host not in ("127.0.0.1", "localhost", "::1")

    async def start_async(self) -> int:
        # pragma: no mutate block
        """Create the aiohttp app, register routes, start listening. Returns bound port."""
        self._started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._log_path = self._setup_debug_logging()

        # Crash handlers are always installed, even without --debug.
        # When debug is off they write to the default ~/.cache/kitty/bridge.log.
        # When debug is on, _setup_debug_logging already called this with the
        # correct custom path; the idempotency guard makes this second call a no-op.
        _setup_crash_handlers(_DEBUG_LOG_PATH, state_path=self._state_file)

        # Open access log file if configured
        if self._access_log_path:
            log_path = Path(self._access_log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._access_log_file = log_path.open("a", encoding="utf-8")

        # TLS warning. `kitty bridge start` gives up after its 5-second
        # window (KBR-176) and exits, closing this process's output pipe;
        # this print is the documented kill site (KBR-219) — it fires before
        # the state file is written, so a slow-starting bridge died here on
        # its first post-parent write. Swallow the closed-pipe error (EINVAL
        # is how Windows reports it) and move the streams to devnull: an
        # interpreter-exit flush would otherwise raise the same error again.
        if self._should_warn_no_tls():
            import errno
            import sys

            from kitty.io_encoding import relinquish_output_streams

            try:
                print(
                    f"WARNING: Binding to {self._host} without TLS. API keys and responses will be sent in plain text.",
                    file=sys.stderr,
                )
            except OSError as exc:
                if not isinstance(exc, BrokenPipeError) and exc.errno != errno.EINVAL:
                    raise
                relinquish_output_streams()

        # Registration order is outermost-first. Attribution sits *inside* auth
        # (an unauthenticated caller gets no backend details) but *outside* the
        # access log, whose except-clause synthesises the 500 for an unhandled
        # handler error — the "why did this model fail?" case issue #26 is
        # about, which must carry attribution like any other response.
        self._app = web.Application(
            client_max_size=_CLIENT_MAX_SIZE,
            middlewares=[self._auth_middleware, self._attribution_middleware, self._access_log_middleware],
        )
        self._register_routes(self._app)
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()

        # Build SSL context if TLS is configured
        ssl_context = None
        if self._tls_cert and self._tls_key:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.minimum_version = ssl.TLSVersion.TLSv1_2
            ssl_context.load_cert_chain(self._tls_cert, self._tls_key)

        site = web.TCPSite(self._runner, self._host, self._port, ssl_context=ssl_context)
        await site.start()
        for site_obj in self._runner.sites:
            if isinstance(site_obj, web.TCPSite):
                addrs = site_obj._server.sockets  # type: ignore[union-attr]
                if addrs:
                    self._port = addrs[0].getsockname()[1]
                    break
        logger.info("Bridge server started on %s:%d", self._host, self._port)
        logger.info("Debug log: %s", self._log_path)

        # Write state file if configured
        if self._state_file:
            import os

            from kitty.bridge.state import BridgeState, write_state

            state = BridgeState(
                pid=os.getpid(),
                host=self._host,
                port=self._port,
                profile=self._profile_name,
                started_at=self._started_at,
                tls=bool(self._tls_cert and self._tls_key),
            )
            try:
                write_state(self._state_file, state)
            except OSError:
                # F49: If state write fails (disk full, permissions), clean up
                # the running server so it doesn't become an unmanaged process.
                logger.exception("Failed to write state file %s", self._state_file)
                await self.stop_async()
                raise

        return self._port

    def start(self) -> int:
        # pragma: no mutate block
        """Synchronous wrapper around start_async."""
        return asyncio.get_event_loop().run_until_complete(self.start_async())

    async def stop_async(self) -> None:
        # pragma: no mutate block
        """Gracefully stop the server and close every HTTP client session.

        The order is the safety argument, not an accident.  ``_runner.cleanup()``
        runs first so in-flight handlers drain; the bridge's own sessions, log
        file and state file follow; the adapters' transports come **last**, so a
        provider that fails to close cannot cost the bridge its own cleanup or
        leave a state file claiming a live bridge.

        The containment runs both ways.  The adapters close from a ``finally``,
        so a failure in the bridge's own teardown cannot skip them — that would
        leak exactly what KBR-190 exists to fix.  A failed **drain** is the one
        exception: it is deliberately fatal to the adapter close, because an
        undrained handler may still hold a live stream, and closing a transport
        under one is the single shape ``curl_cffi`` is known to have crashed on.
        Leaking a pool beats crashing the process.

        The session summary is written in a ``finally``: a teardown step that
        raises must not cost a gracefully-shut-down bridge its only durable
        record of what served the session.
        """
        try:
            if self._runner is not None:
                await self._runner.cleanup()
                self._runner = None
            # Past the drain, so no handler holds a live stream and a provider's
            # transport is safe to close; the `finally` is what guarantees the
            # adapters still close if the bridge's own teardown below fails.
            try:
                if self._session is not None and not self._session.closed:
                    await self._session.close()
                    self._session = None
                if self._proxy_session is not None and not self._proxy_session.closed:
                    await self._proxy_session.close()
                    self._proxy_session = None
                self._app = None
                if self._access_log_file is not None:
                    self._access_log_file.close()
                    self._access_log_file = None
                # Remove state file
                if self._state_file:
                    from kitty.bridge.state import remove_state

                    remove_state(self._state_file)
            finally:
                await self._close_provider_transports()
        finally:
            self._write_session_summary()
        logger.info("Bridge server stopped")

    async def _close_provider_transports(self) -> None:
        # pragma: no mutate block
        """Close the HTTP transport owned by every adapter this bridge holds.

        Adapters with ``use_custom_transport`` build a client of their own that
        this server's sessions know nothing about, so before KBR-190 a bridge
        started and stopped inside a living process leaked a connection pool per
        cycle.

        Read from the backing fields ``_provider`` and ``_backends``, never the
        ``_active_*`` properties: those resolve through a request-scoped
        ``ContextVar``, and teardown is not a request — reading it would close
        whichever backend the last request happened to select.

        Deduplicated by identity, because balancing mode is constructed with
        ``provider=backends[0][0]`` and the same adapter is then reachable twice.

        A failure is logged and contained rather than propagated: shutdown has no
        caller positioned to act on a provider's teardown error, and one bad
        adapter must not cost the others their close.  Same rule as
        :meth:`_write_session_summary` below.
        """
        seen: set[int] = set()
        for provider in [self._provider, *(backend[0] for backend in self._backends or [])]:
            if id(provider) in seen:
                continue
            seen.add(id(provider))
            try:
                await provider.aclose()
            except Exception as exc:
                logger.warning("Failed to close transport for provider %s: %s", type(provider).__name__, exc)

    def stop(self) -> None:
        # pragma: no mutate block
        """Synchronous wrapper around stop_async."""
        asyncio.get_event_loop().run_until_complete(self.stop_async())

    def _write_session_summary(self) -> None:
        # pragma: no mutate block
        """Write the session attribution document to the nominated path.

        Written last, so the record covers the whole session. This is the
        surface built for CI: the bridge is torn down at job end and a small
        JSON file can be uploaded as an artifact without touching the
        multi-megabyte debug log.

        A failure here is logged and swallowed — observability must never be
        able to fail the thing it observes. The catch is deliberately broad:
        a Windows path with an embedded NUL raises ``ValueError``, not
        ``OSError``, and that must not propagate out of ``stop_async()`` either.
        """
        if self._session_summary_path is None:
            return
        try:
            self._session_summary_path.parent.mkdir(parents=True, exist_ok=True)
            self._session_summary_path.write_text(
                json.dumps(self._session_stats(), indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info("Session summary written to %s", self._session_summary_path)
        except Exception as exc:
            logger.warning("Failed to write session summary to %s: %s", self._session_summary_path, exc)

    # ── Route registration ────────────────────────────────────────────────

    def _register_routes(self, app: web.Application) -> None:
        # pragma: no mutate block
        app.router.add_get("/healthz", self._handle_healthz)
        app.router.add_get("/stats", self._handle_stats)

        # Bridge mode (no adapter): register ALL protocol endpoints
        if self._adapter is None:
            app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
            app.router.add_post("/v1/messages", self._handle_messages)
            app.router.add_post("/v1/responses", self._handle_responses)
            app.router.add_post(
                "/v1beta/models/{model:.*}:generateContent",
                self._handle_gemini,
            )
            app.router.add_post(
                "/v1beta/models/{model:.*}:streamGenerateContent",
                self._handle_gemini,
            )
            app.router.add_get("/v1/models", self._handle_models)
            return

        # Agent launch mode: register only the matching protocol
        protocol = self._adapter.bridge_protocol
        if protocol == BridgeProtocol.RESPONSES_API:
            app.router.add_post("/v1/responses", self._handle_responses)
        elif protocol == BridgeProtocol.MESSAGES_API:
            app.router.add_post("/v1/messages", self._handle_messages)
        elif protocol == BridgeProtocol.GEMINI_API:
            app.router.add_post(
                "/v1beta/models/{model:.*}:generateContent",
                self._handle_gemini,
            )
            app.router.add_post(
                "/v1beta/models/{model:.*}:streamGenerateContent",
                self._handle_gemini,
            )
        elif protocol == BridgeProtocol.CHAT_COMPLETIONS_API:
            app.router.add_post("/v1/chat/completions", self._handle_chat_completions)

    # ── Auth middleware ────────────────────────────────────────────────────

    @web.middleware
    async def _auth_middleware(self, request: web.Request, handler: object) -> web.StreamResponse:
        # If no keys configured, allow all
        # pragma: no mutate block
        if not self._keys_entries:
            return await handler(request)  # type: ignore[misc, no-any-return, operator]

        auth_header = request.headers.get("Authorization", "")
        token = auth_header[7:] if auth_header.startswith("Bearer ") else None

        if not token or token not in self._keys_entries:
            return self._error_response({"error": "Unauthorized"}, status=401)

        # Store key info for access logging
        key_hash = hashlib.sha256(token.encode()).hexdigest()[:8]
        request["_key_id"] = key_hash

        # If key maps to a profile, use that profile name for logging
        mapped_profile = self._keys_entries[token]
        request["_profile_name"] = mapped_profile or self._profile_name
        if mapped_profile is not None:
            request["_mapped_profile"] = mapped_profile

        return await handler(request)  # type: ignore[misc, no-any-return, operator]

    # ── Attribution middleware ────────────────────────────────────────────

    @web.middleware
    async def _attribution_middleware(self, request: web.Request, handler: object) -> web.StreamResponse:
        # pragma: no mutate block
        """Stamp the backend attribution headers onto the outgoing response.

        Streaming handlers prepare their own response and therefore stamp
        themselves at construction time; this covers every non-streaming path
        without touching each handler.

        Args:
            request: The inbound request.
            handler: The next handler in the middleware chain.

        Returns:
            The handler's response, with attribution headers when it has not
            already been sent.
        """
        response: web.StreamResponse = await handler(request)  # type: ignore[misc, operator]
        if not response.prepared:
            response.headers.update(self._attribution_headers())
        return response

    # ── Access log middleware ─────────────────────────────────────────────

    @web.middleware
    async def _access_log_middleware(self, request: web.Request, handler: object) -> web.StreamResponse:
        # pragma: no mutate block
        start = time.monotonic()
        response: web.StreamResponse | None = None
        try:
            response = await handler(request)  # type: ignore[misc, operator]
        except web.HTTPException:
            raise
        except Exception as exc:
            logger.exception("Handler error: %s", exc)
            response = web.json_response({"error": "Internal server error"}, status=500)
        finally:
            if self._access_log_file is not None:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                self._write_access_log(request, response, elapsed_ms)

        return response  # type: ignore[return-value]

    def _write_access_log(self, request: web.Request, response: web.StreamResponse | None, elapsed_ms: int) -> None:
        # pragma: no mutate block
        if self._access_log_file is None:
            return

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        client_ip = request.remote or "-"
        # key_id: will be populated by auth middleware later; for now '-'
        key_id = request.get("_key_id", "-")
        profile = request.get("_profile_name", self._profile_name)
        method = request.method
        path = request.path
        status = response.status if response is not None else 500

        bytes_in = request.content_length if request.content_length else "-"
        bytes_out = (
            response.content_length
            if (response is not None and hasattr(response, "content_length") and response.content_length)
            else "-"
        )

        line = (
            f"{now}\t{client_ip}\t{key_id}\t{profile}\t{method}\t{path}\t"
            f"{status}\t{bytes_in}\t{bytes_out}\t{elapsed_ms}\n"
        )
        self._access_log_file.write(line)
        self._access_log_file.flush()

    # ── Health check ──────────────────────────────────────────────────────

    async def _handle_healthz(self, request: web.Request) -> web.Response:
        # pragma: no mutate block
        if not self._backends:
            return web.json_response({"status": "ok"})
        now = time.monotonic()
        backends = []
        any_healthy = False
        for idx, (_provider, _key, profile) in enumerate(self._backends):
            health = self._backend_health[idx]
            remaining = 0
            if not health["healthy"] and health["failed_at"] is not None:
                remaining = max(0, int(health["cooldown"] - (now - health["failed_at"])))
            if health["healthy"] or remaining == 0:
                any_healthy = True
            backends.append(
                {
                    "name": profile.name,
                    "healthy": health["healthy"],
                    "remaining_cooldown": remaining,
                    "failure_count": health.get("failure_count", 0),
                    "backup": self._backend_is_backup[idx],
                }
            )
        status = "ok" if any_healthy else "degraded"
        http_status = 200 if any_healthy else 503
        return web.json_response({"status": status, "backends": backends}, status=http_status)

    async def _handle_stats(self, request: web.Request) -> web.Response:
        # pragma: no mutate block
        """Serve the live session attribution record.

        Sibling of ``/healthz``: where that reports whether the bridge can
        serve the *next* request, this reports which backend and which real
        model served the ones already made.

        Args:
            request: The inbound aiohttp request (unused).

        Returns:
            A 200 JSON response carrying the session document.
        """
        del request  # The document describes the session, not the caller.
        return web.json_response(self._session_stats())

    async def _handle_models(self, request: web.Request) -> web.Response:
        # pragma: no mutate block
        """Return OpenAI-compatible model list."""
        import time

        models = []
        if self._backends:
            for _provider, _key, profile in self._backends:
                models.append(profile.model)
        elif self._model:
            models.append(self._model)

        now = int(time.time())
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": m, "object": "model", "created": now, "owned_by": "kitty-bridge"} for m in models],
            }
        )

    # ── Responses API handler ─────────────────────────────────────────────

    async def _handle_responses(self, request: web.Request) -> web.StreamResponse:
        # pragma: no mutate block
        exc = await self._select_backend_or_hold(request)
        if exc is not None:
            return self._all_unhealthy_response(exc, style="openai_responses")
        if _is_subscription_provider(self._active_provider):
            return self._subscription_route_rejection(style="openai_responses")
        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            logger.warning("Responses API request body exceeded %d bytes", _CLIENT_MAX_SIZE)
            return self._error_response(
                {"error": {"code": "invalid_request", "message": "Request body too large"}},
            )
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning("Malformed JSON in Responses API request body: %s", exc)
            return self._error_response(
                {"error": {"code": "invalid_request", "message": "Invalid JSON body"}},
            )

        logger.debug("═══ RESPONSES API REQUEST ═══")
        logger.debug("Request headers: %s", BridgeServer._debug_headers(request.headers))
        logger.debug("Request body: %s", json.dumps(body, indent=2, ensure_ascii=False))

        # Before the body forks: `_original_body` below hands this dict to a custom transport (KBR-144).
        # Sited between the two `try`s on purpose -- above, it reads as bad JSON; below, as a 500.
        try:
            body = normalize_responses_request(body)
        except InvalidResponsesRequest as exc:
            logger.warning("Malformed Responses API request body: %s", exc)
            # `reason` marks which of this endpoint's four same-shaped 400s fired.
            return self._error_response(
                {"error": {"code": "invalid_request", "message": str(exc), "reason": "invalid_input"}}
            )

        try:
            translator = ResponsesTranslator()
            # KBR-169: on a custom-transport provider the shipped body is built
            # from `_original_body` — this very dict — so the route's M3 and M7
            # protections must run on it directly; the CC-shape passes below
            # rewrite a copy that never ships on this route.
            if self._active_provider.use_custom_transport:
                self._truncate_oversized_responses_outputs(body)
                self._drop_orphan_responses_tool_outputs(body)
            cc_request = translator.translate_request(body)
            # The selector's baseline: identity-matched against the
            # post-compaction list to prune this body to the surviving
            # conversation (KBR-169). Empty when the body will not ship raw.
            pre_compaction_messages = (
                list(cc_request["messages"]) if self._active_provider.use_custom_transport else []
            )
            self._normalize_model(cc_request)
            self._active_provider.normalize_request(cc_request)

            logger.debug("Translated CC request: %s", json.dumps(cc_request, indent=2, ensure_ascii=False))

            # Truncate oversized tool results before compaction runs
            self._truncate_oversized_tool_results(cc_request)

            # Compact messages before size check
            try:
                self._apply_compaction(cc_request)
            except CompactionFailedError:
                return self._compaction_failed_response(style="openai_responses")

            # KBR-169: compaction pruned the CC copy — prune the Responses body
            # to the surviving conversation, or the wire ships un-compacted.
            if self._active_provider.use_custom_transport and pre_compaction_messages:
                self._prune_compacted_responses_input(
                    body, pre_compaction_messages, cc_request["messages"], translator
                )

            # P4: Context size guardrail
            size_error = self._check_request_size(cc_request)
            if size_error is not None:
                return size_error

            if cc_request.get("stream"):
                return await self._stream_responses(request, body, translator, cc_request)

            # For custom-transport providers, attach the original Responses API body
            # so the provider can forward it directly without CC round-trip translation.
            if self._active_provider.use_custom_transport:
                cc_request["_original_body"] = body
                self._log_backend_selection()

            try:
                cc_response = await self._request_with_retry(cc_request)
            except CompactionFailedError:
                # Must precede `except Exception`, which would render a 500.
                return self._compaction_failed_response(style="openai_responses")
            except UpstreamError as exc:
                error_msg = self._translate_upstream_error(exc.status, exc.body)
                return web.json_response(
                    {"error": {"code": "upstream_error", "message": error_msg}},
                    status=exc.status,
                )
            except Exception as exc:
                error_msg = self._custom_transport_error_message(exc)
                return web.json_response(
                    {"error": {"code": "internal_error", "message": error_msg}},
                    status=500,
                )

            # KBR-300 closed the four non-native cells; KBR-304 dropped the
            # `not use_native_messages` conjunct so native providers on this
            # route hit the same D4 terminal. The empty ladder already walked
            # inside _request_with_retry (its built-in walk — mirror the existing
            # walk, invent no second ladder); the exhaust of that walk is a
            # defined D4 terminal, not a fabricated assistant reply, and no
            # usage is billed and no backend is marked healthy for a
            # judged-empty completion. The D4 body carries no top-level `type`
            # wrapper — every other non-streaming error envelope on this route
            # returns `{"error": {...}}` only, and OpenAI's documented Responses
            # error shape puts the error class inside `error` (ticket
            # correction, KBR-300 PR review round 1; recorded in SYSTEM_DESIGN
            # §5.4). Reasoning-only trade-off (KBR-287/293/297/298) carries
            # over unchanged: custom transports drop reasoning in the parser →
            # ladder; raw-CC counts reasoning_content (KBR-277) → release on
            # first attempt.
            if self._is_empty_cc_response(cc_response):
                logger.warning(
                    "Responses non-streaming empty response (%s), responding with the "
                    "empty-response terminal",
                    self._active_provider.provider_type,
                )
                return web.json_response(
                    {
                        "error": {
                            "code": "empty_response",
                            "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                            "reason": "empty_response",
                        },
                    },
                    status=502,
                )
            result = translator.translate_response(cc_response, context=self._empty_response_context())
            self._log_usage(cc_response.get("usage"))
            if self._backends and self._current_backend_idx >= 0:
                self._mark_backend_healthy(self._current_backend_idx)
            return web.json_response(result)
        except Exception as exc:
            logger.exception(
                "Unhandled exception in Responses handler: %s: %s",
                type(exc).__name__,
                exc,
            )
            return web.json_response(
                {
                    "error": {
                        "code": "internal_error",
                        "message": "An internal error occurred. Check kitty logs for details.",
                    },
                },
                status=500,
            )

    async def _stream_responses(
        self,
        request: web.Request,
        body: dict,
        translator: ResponsesTranslator,
        cc_request: dict,
    ) -> web.StreamResponse:
        # pragma: no mutate block
        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        model = cc_request.get("model", body.get("model", ""))
        logger.debug("═══ STREAM RESPONSES START ═══ response_id=%s model=%s", response_id, model)
        sr = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                **self._attribution_headers(),
            },
        )
        await sr.prepare(request)

        # KBR-254: transport-class dispatch loop. Mirrors `_stream_messages` (KBR-249,
        # §5.3 S8/S9 of SYSTEM_DESIGN.md). A streaming branch whose failover selects a
        # provider of the other transport class re-dispatches here so the matching
        # branch drives the response. The hop cap bounds pathological cooldown-expiry
        # ping-pong; mirroring `_stream_messages`'s `(2 * n_backends) + 1` bound.
        _crossings = 0
        _max_crossings = (2 * (len(self._backends) if self._backends else 1)) + 1
        while True:
            _cross_mode_to_custom = False
            _cross_cap_hit = False

            # Custom-transport providers handle their own HTTP requests.
            # For Responses API, pass the original body so the provider can
            # forward it directly without CC round-trip translation.
            if self._active_provider.use_custom_transport:
                cc_request["_resolved_key"] = self._active_key
                cc_request["_provider_config"] = self._active_provider_config
                cc_request["_original_body"] = body
                self._log_backend_selection()

                n_backends = len(self._backends) if self._backends else 1
                # KBR-293: widen the attempt loop exactly as the
                # `/v1/chat/completions` twin did (KBR-287): this branch's
                # transport errors ladder within `n_backends` via the
                # exception path, so its "original" budget is the failover
                # walk and only the empty ladder extends it.
                max_attempts = n_backends + len(_EMPTY_FINAL_DELAYS)
                for attempt in range(max_attempts):
                    # Final-delay prologue mirrors the plain-POST loop's
                    # (grep anchor: "Empty upstream response: final retry
                    # in"): attempts past the original `n_backends` walk
                    # sleep the route's empty-ladder tail before their
                    # upstream call.
                    if attempt >= n_backends:
                        delay = _EMPTY_FINAL_DELAYS[attempt - n_backends]
                        logger.warning(
                            "Empty upstream response on custom transport: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    # KBR-293: collect, don't write. Pre-fix this branch piped
                    # provider bytes straight to the client (`_tracked_write`),
                    # so a content-less completion delivered a skeleton the
                    # ladder could not retract and — for Bedrock/Ollama Cloud,
                    # which emit Chat Completions SSE on every route — bytes
                    # the Codex client cannot read at all.
                    raw_chunks: list[bytes] = []

                    async def _collect(chunk: bytes, _raw_chunks: list[bytes] = raw_chunks) -> None:
                        _raw_chunks.append(chunk)

                    try:
                        await self._active_provider.stream_request(cc_request, _collect)
                    except Exception as exc:
                        logger.warning("Custom-transport stream failed: %s", exc)
                        BridgeServer._log_custom_transport_failure_body(exc)
                        if self._backends and self._current_backend_idx >= 0:
                            kind = self._provider_error_failure_kind(exc)
                            self._mark_backend_unhealthy(
                                self._current_backend_idx,
                                failure_kind=kind,
                                cooldown=self._retry_after_from_exc(exc),
                            )
                            # KBR-293: the `_bytes_written` guard drops — the
                            # branch collects bytes instead of writing them, so
                            # a mid-stream failure has emitted nothing and
                            # failover is always pre-emission (§11 Q14(a)).
                            if self._any_healthy_backend(require_streaming=True) and attempt < n_backends - 1:
                                try:
                                    self._select_backend(require_streaming=True)
                                except AllBackendsUnhealthyError as all_unhealthy:
                                    logger.warning(
                                        "All streaming backends unhealthy (fast-fail), retry_after=%ds",
                                        all_unhealthy.retry_after,
                                    )
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request["_resolved_key"] = self._active_key
                                cc_request["_provider_config"] = self._active_provider_config
                                logger.info(
                                    "Custom-transport failover: attempt %d/%d (%s), switching backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                continue
                            # No custom-transport backend healthy — try cross-mode failover to standard backend.
                            if self._any_healthy_backend() and attempt < n_backends - 1:
                                try:
                                    self._select_backend()
                                except AllBackendsUnhealthyError:
                                    logger.warning("Cross-mode failover: all backends unhealthy")
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                cc_request.pop("_original_body", None)
                                logger.info(
                                    "Cross-mode failover: attempt %d/%d (%s), switching to standard backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                break
                        # All backends exhausted or single-backend mode — surface error
                        error_msg = self._custom_transport_error_message(exc)
                        error_status, _ = self._map_provider_error(exc)
                        error_code = "rate_limit_exhausted" if error_status == 429 else "upstream_error"
                        error_event = responses_format_error(
                            {"code": error_code, "message": error_msg},
                            seq=translator._next_seq(),
                        )
                        try:
                            await sr.write(error_event.encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before error event")
                        break
                    else:
                        # KBR-293: judge-first. The branch parses the whole
                        # upstream response before any write, so — exactly as
                        # the `/v1/chat/completions` twin records (KBR-287) —
                        # a single up-front verdict through the shared
                        # predicate produces the plain-POST ladder's wire
                        # behaviour, and the D5 ``MAX_HELD_BYTES`` cap and
                        # the non-JSON fail-open are satisfied by
                        # construction (nothing is withheld across writes;
                        # the judge runs on fully-parsed bytes). The
                        # synthesis is the KBR-287 shape ported physically
                        # (the KBR-277/KBR-285 mirror-as-divergence-guard
                        # convention): role chunk → content/tool_calls
                        # deltas → finish chunk + usage → ``[DONE]`` slot.
                        upstream_status: int | None = 200
                        raw_bytes = b"".join(raw_chunks)
                        if hasattr(self._active_provider, "parse_stream_to_cc_response"):
                            cc_response = self._active_provider.parse_stream_to_cc_response(raw_bytes)
                        else:
                            from kitty.providers.openai_subscription import OpenAISubscriptionAdapter

                            cc_response = OpenAISubscriptionAdapter._parse_sse_to_response(raw_bytes)

                        # The parsed response's own id/created/model go into
                        # the synthesised CC payloads (the translation reads
                        # the model for ``response.completed``); the events
                        # themselves use the route's ``response_id``, same
                        # as the plain-POST path. Distinct names: rebinding
                        # ``response_id`` here would corrupt the D4 arm's
                        # synthesize call below (one-function-scope trap).
                        cc_id = cc_response.get("id", "chatcmpl-sub")
                        cc_created = cc_response.get("created", 0)
                        cc_model = cc_response.get("model", "")

                        payloads: list[dict | None] = []

                        def _cc_record(
                            delta: dict,
                            fin: str | None = None,
                            usage: dict | None = None,
                            _response_id: str = cc_id,
                            _created: int = cc_created,
                            _model: str = cc_model,
                        ) -> None:
                            """Record one synthesised chunk (the KBR-287 payload shape).

                            Args:
                                delta: The chunk's ``choices[0].delta``.
                                fin: The chunk's ``finish_reason``.
                                usage: The chunk's ``usage`` block, when
                                    the branch carries one.
                                _response_id: The response id captured
                                    from the parsed ``cc_response``.
                                _created: The created timestamp captured
                                    from the parsed ``cc_response``.
                                _model: The model name captured from the
                                    parsed ``cc_response``.
                            """
                            payload: dict = {
                                "id": _response_id,
                                "object": "chat.completion.chunk",
                                "created": _created,
                                "model": _model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                            }
                            if usage is not None:
                                payload["usage"] = usage
                            payloads.append(payload)  # noqa: B023

                        choice = (cc_response.get("choices") or [{}])[0]
                        msg = choice.get("message", {})
                        finish_reason = choice.get("finish_reason", "stop")

                        # First chunk: role + content/tool_calls start —
                        # the same synthesis KBR-287 ships on the CC twin.
                        first_delta: dict = {"role": "assistant", "content": None}
                        if msg.get("content"):
                            first_delta["content"] = ""
                        if msg.get("tool_calls"):
                            first_delta["tool_calls"] = [
                                {
                                    "index": i,
                                    "id": tc.get("id", f"call_{i}"),
                                    "type": "function",
                                    "function": {"name": tc["function"]["name"], "arguments": ""},
                                }
                                for i, tc in enumerate(msg["tool_calls"])
                            ]
                        _cc_record(first_delta)
                        if msg.get("content"):
                            _cc_record({"content": msg["content"]})
                        for i, tc in enumerate(msg.get("tool_calls", [])):
                            args = tc.get("function", {}).get("arguments", "")
                            if args:
                                _cc_record(
                                    {"tool_calls": [{"index": i, "function": {"arguments": args}}]},
                                )
                        _cc_record({}, fin=finish_reason, usage=cc_response.get("usage"))
                        payloads.append(None)

                        carries = any(
                            payload is not None and _cc_chunk_carries_content(payload) for payload in payloads
                        )
                        if carries:
                            # Content arm: translate the synthesis through
                            # the route's translator — the step the CC twin
                            # does not need (its synthesis IS the route's
                            # wire). The lifecycle opening is written
                            # unconditionally, not lazily: the verdict is
                            # already known, and the plain path's laziness
                            # exists only because it streams incrementally
                            # (KBR-242/S7). Reusing the handler-level
                            # translator is state-leak-safe by construction:
                            # empty attempts never translate (the judge is
                            # pre-emission), the plain→custom crossing sites
                            # reset the translator before re-entry (KBR-254),
                            # and this arm ends the request. Usage logging
                            # sits outside the disconnect guard — log-on-
                            # release, per the KBR-287 record.
                            try:
                                for start_event in translator.translate_stream_start(response_id, model):
                                    await sr.write(start_event.encode())
                                finish_events_cc: list[str] = []
                                for payload in payloads:
                                    if payload is None:
                                        continue
                                    events = translator.translate_stream_chunk(response_id, payload)
                                    if self._chunk_has_finish_reason(payload):
                                        finish_events_cc.extend(events)
                                    else:
                                        for event in events:
                                            await sr.write(event.encode())
                                for event in finish_events_cc:
                                    await sr.write(event.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected during custom-transport emit")
                            self._log_usage(cc_response.get("usage"))
                            break
                        # Empty attempt: ladder. Mirrors the
                        # `/v1/chat/completions` twin's empty arm (KBR-287;
                        # grep anchor: "Check for empty response
                        # (pass-through: no content bytes written)") — one
                        # class-agnostic ``_select_backend()``; if it lands
                        # custom, stay in this branch and re-attempt; if
                        # plain, fall through to the standard streaming
                        # path below. Pool-less mode takes the exponential
                        # backoff retry; exhaustion emits the route's
                        # ``empty_response`` D4 terminal (discriminator
                        # ``code``, uniform with the plain-POST twin — not
                        # ``cross_class_exhaustion``, per §5.3 S8).
                        if self._backends and self._current_backend_idx >= 0:
                            if self._any_healthy_backend() and attempt < max_attempts - 1:
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                if self._active_provider.use_custom_transport:
                                    # Stay custom: refresh the custom keys
                                    # so the next attempt's stream_request
                                    # finds them. ``_original_body`` stays
                                    # set — the same request body ships.
                                    cc_request["_resolved_key"] = self._active_key
                                    cc_request["_provider_config"] = self._active_provider_config
                                    logger.info(
                                        "Responses stream empty response on custom transport: "
                                        "re-selecting custom backend, attempt %d/%d",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                # Cross to plain: the dispatch-loop tail's
                                # fall-through routes the plain provider
                                # into the standard streaming path.
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                cc_request.pop("_original_body", None)
                                logger.info(
                                    "Responses stream empty response: crossing custom → plain, attempt %d/%d",
                                    attempt + 1,
                                    max_attempts,
                                )
                                break
                        elif attempt < max_attempts - 1:
                            delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                            logger.warning(
                                "Responses stream empty response on custom transport: retrying in %.1fs (%d/%d)",
                                delay,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            "Responses stream empty response after %d attempts on custom transport, "
                            "emitting terminal error",
                            max_attempts,
                        )
                        # D4 exhaustion terminal, uniform with the
                        # plain-POST twin's ``empty_no_finish`` branch
                        # (grep anchor: "D4 exhaustion: no prior emission"):
                        # the error event, then response.completed(incomplete)
                        # — this branch returns before the post-loop that
                        # synthesizes it on the plain path, so it
                        # synthesizes here. No lifecycle opening was ever
                        # written (empty attempts translate nothing).
                        error_event = responses_format_error(
                            {
                                "code": "empty_response",
                                "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                            },
                            seq=translator._next_seq(),
                        )
                        try:
                            await sr.write(error_event.encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before empty-response exhaustion error could be sent")
                        try:
                            for synthesize_event in translator.synthesize_completed_events(
                                response_id, model, status="incomplete"
                            ):
                                await sr.write(synthesize_event.encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before completion events")
                        try:
                            await sr.write_eof()
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before stream EOF")
                        return sr

                cc_request.pop("_resolved_key", None)
                cc_request.pop("_provider_config", None)
                cc_request.pop("_original_body", None)
                # If cross-mode failover switched to a non-custom-transport provider,
                # fall through to the standard streaming path below.
                if not self._active_provider.use_custom_transport:
                    logger.info(
                        "Cross-mode failover: entering standard streaming path with %s",
                        type(self._active_provider).__name__,
                    )
                else:
                    try:
                        await sr.write_eof()
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        logger.debug("Client disconnected before stream EOF")
                    return sr

            # The lifecycle opening (response.created / response.in_progress) is
            # translated speculatively at the start of each attempt — before any
            # translate_stream_chunk call, so the attempt's sequence numbers start
            # with the lifecycle (0, 1) and content continues from 2 — and written
            # lazily, on the first non-finish write of that attempt (KBR-242). A
            # purely-empty attempt writes nothing, so no half-open lifecycle
            # crosses the empty-response failover; the next attempt rebuilds the
            # strings after its reset. Invalidating ``start_events`` at every
            # ``translator.reset()`` site inside the loop is part of this
            # contract, not a nicety: the strings bake in sequence numbers.
            start_events: list[str] | None = None
            start_events_written = False

            async def _write_lifecycle_start() -> None:
                """Write the current attempt's lifecycle opening once — whichever hook site invokes us first.

                ``start_events`` is late-bound: the closure reads the live variable at
                call time, and that variable is rebuilt after every
                ``translator.reset()`` (KBR-242 contract) and at each KBR-254
                cross-class re-dispatch. The ``# noqa: B023`` silence is load-bearing
                — the loop-over-variable pattern is correct here.
                """
                nonlocal start_events_written
                if start_events_written or start_events is None:  # noqa: B023
                    return
                start_events_written = True
                for event in start_events:  # noqa: B023
                    logger.debug("SSE (start) → %s", event.split("\n", 1)[0][:120])
                    await sr.write(event.encode())

            upstream_status = None
            terminal_status = "completed"
            last_usage: dict | None = None
            # KBR-247: the request-level emission flag, outside the attempt loop.
            # `events_emitted` resets per attempt, so it cannot answer "has this
            # *request* ever written to the client" — the question the post-emission
            # guard below must ask. `sr` is no oracle here: unlike `_stream_messages`
            # it is prepared eagerly, so `sr is not None` is true from the start.
            _request_emitted = False
            try:
                url = self._build_upstream_url(cc_request)
                headers = self._build_upstream_headers(cc_request)
                # Logged after the body is built, as the other three handlers do:
                # serialization can refuse (KBR-126), and logging first would record
                # a POST that never happens.
                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                logger.debug("Upstream POST → %s", BridgeServer._debug_url(url))

                stream_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)

                # Retry loop with backend failover for balancing mode
                n_backends = len(self._backends) if self._backends else 1
                _original_max_attempts = (_MAX_RETRIES + 1) * n_backends
                max_attempts = _original_max_attempts + len(_EMPTY_FINAL_DELAYS)
                transport_grace = TransportGrace()
                # A thinking strip gets its attempt back (KBR-238): the loop runs
                # wider by the strip budget and the ordinal is corrected below, so
                # strips never pull the empty-response schedule forward.
                strip_body: dict | None = None
                strip_count = 0
                strip_retries = 0
                # KBR-256: compact-and-retry budget — one recovery per attempt ordinal,
                # at most n_backends per request (parity with the non-streaming ladder,
                # where each backend gets one inline recovery). `last_recovery_attempt`
                # blocks a second recovery on the compacted re-POST's own attempt: a
                # second 413 there is the standard mark-unhealthy arm's input, not
                # another recovery.
                recovery_retries = 0
                last_recovery_attempt: int | None = None
                for raw_attempt in range(max_attempts + _MAX_THINKING_STRIPS + n_backends):
                    attempt = raw_attempt - strip_retries - recovery_retries
                    # The extra iterations exist only to give strips back. Without
                    # this the loop could run past the last real attempt — a
                    # `continue` that does not check `attempt` (the tool_use
                    # format fallback) would then index off the end of
                    # _EMPTY_FINAL_DELAYS. Ending here keeps the pre-strip
                    # invariant: at most `max_attempts` real attempts.
                    if attempt >= max_attempts:
                        break
                    if attempt >= _original_max_attempts:
                        delay = _EMPTY_FINAL_DELAYS[attempt - _original_max_attempts]
                        logger.warning(
                            "Empty upstream response: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    # Speculatively translate the lifecycle opening for this attempt,
                    # before any translate_stream_chunk: both draw from the same _seq
                    # counter, so the lifecycle must consume 0 and 1 before the first
                    # chunk's events. Rebuilt only after a translator.reset() (which
                    # restarts the counter) — see the invalidation sites below.
                    if start_events is None:
                        start_events = translator.translate_stream_start(response_id, model)
                    # A Messages-wire upstream speaks Anthropic SSE, which no Responses
                    # client can read: each line is converted to a Chat Completions
                    # chunk first (KBR-232).  Re-created per attempt so a failover onto
                    # a Chat Completions-wire backend re-evaluates the gate.
                    stream_converter = self._stream_converter_for(cc_request)
                    upstream = await self._open_upstream_stream(
                        url, upstream_body, headers, stream_timeout, transport_grace
                    )
                    async with upstream:
                        upstream_status = upstream.status
                        logger.debug("Upstream response status: %d", upstream.status)
                        logger.debug("Upstream response headers: %s", BridgeServer._debug_headers(upstream.headers))

                        if upstream.status not in (200, 201):
                            error_body = await upstream.text()

                            # Cloudflare challenge — never retryable, abort immediately
                            if self._is_cloudflare_block(upstream.status, error_body):
                                _log_cloudflare_block(upstream.status, error_body)
                                error_msg = self._translate_upstream_error(upstream.status, error_body)
                                error_event = responses_format_error(
                                    {"code": "upstream_error", "message": error_msg},
                                    seq=translator._next_seq(),
                                )
                                await sr.write(error_event.encode())
                                if self._backends and self._current_backend_idx >= 0:
                                    self._mark_backend_unhealthy(self._current_backend_idx, failure_kind="cloudflare")
                                break

                            # Native-passthrough tool_use format mismatch — convert
                            # to CC and retry the same backend without marking it
                            # unhealthy.  The native Anthropic format is the
                            # preferred format; only fall back when the upstream
                            # proves it cannot handle tool_use content blocks.
                            if (
                                _is_tool_use_format_error(upstream.status, error_body)
                                and cc_request.get("_native_messages_request")
                                and _has_tool_use_blocks(body)
                            ):
                                logger.warning(
                                    "tool_use format mismatch (status %d) — converting to CC and retrying same backend",
                                    upstream.status,
                                )
                                cc_request = _convert_native_to_cc_format(body)
                                cc_request["_native_messages_request"] = False
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                continue

                            # A signature the API will not verify is the bridge's history, not a sick
                            # backend: strip the broken thinking and retry the same backend
                            # (KBR-238; scope addition on KBR-232).  Strips are counted per
                            # serialized body, so a failover's rebuilt body starts over.
                            strips_done = strip_count if strip_body is upstream_body else 0
                            if (
                                attempt < max_attempts - 1
                                and _is_thinking_signature_error(upstream.status, error_body)
                                and _recover_rejected_thinking(upstream_body, error_body, strips_done)
                            ):
                                strip_body, strip_count = upstream_body, strips_done + 1
                                strip_retries = min(strip_retries + 1, _MAX_THINKING_STRIPS)
                                logger.warning(
                                    "Backend rejected a thinking signature (status %d) — stripped thinking "
                                    "and retrying the same backend (strip %d, attempt %d/%d)",
                                    upstream.status,
                                    strip_count,
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue

                            # KBR-256: an oversized 413 on a pre-byte streaming attempt
                            # recovers exactly like the non-streaming M6 path — compact
                            # tighter and retry the same backend. Streaming previously
                            # fell through to the mark-unhealthy + failover arm, cooling
                            # down a healthy backend for a conversation that is too big
                            # and never attempting the recovery the M6 row documents.
                            # The Responses handler prepares ``sr`` eagerly, so the
                            # pre-byte gate is the *position* of this block (before
                            # the mark-unhealthy arm, in the status-error branch which
                            # reads no body content): any client write terminates the
                            # attempt loop (KBR-183/Q14(a)), so a 413 is structurally
                            # pre-emission. The block's position is itself part of the
                            # contract, alongside the other same-backend repairs.
                            if (
                                attempt < max_attempts - 1
                                and upstream.status in (400, 413)
                                and recovery_retries < n_backends
                                and last_recovery_attempt != attempt
                                and BridgeServer._is_context_too_large_error(upstream.status, error_body)
                                and self._is_oversized_request(cc_request)
                            ):
                                logger.info(
                                    "Responses stream attempt %d/%d reported context-too-large; "
                                    "compacting tighter (factor=0.5) and retrying same backend "
                                    "(no failover, no mark-unhealthy)",
                                    attempt + 1,
                                    max_attempts,
                                )
                                try:
                                    self._compact_with_tighter_budget(cc_request, factor=0.5)
                                except CompactionFailedError:
                                    # KBR-5 parity: cannot shrink further for THIS backend's
                                    # budget. Fail over without marking — no second upstream
                                    # request was made against the compacted body, so there
                                    # is no evidence against this backend, and the pool's
                                    # minimum context means a larger-context sibling may
                                    # still accept it.
                                    logger.info(
                                        "Responses stream attempt %d/%d: conversation cannot be "
                                        "compacted further; failing over without marking the "
                                        "backend unhealthy",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    if (
                                        self._backends
                                        and self._current_backend_idx >= 0
                                        and self._any_healthy_backend()
                                    ):
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249 cross-class re-dispatch, mirroring the mark
                                        # block below. KBR-242 contract: invalidate the lifecycle
                                        # strings so the re-entry's `start_events is None` rebuild
                                        # starts from a clean state.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom",
                                                    _crossings, _max_crossings,
                                                )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            translator.reset()
                                            start_events = None
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                        continue
                                    # Nowhere to fail over to — surface the upstream error
                                    # directly. The mark-unhealthy arm below must not run: the
                                    # 413 is the conversation's fault, not the backend's (the
                                    # non-streaming fallback never marks).
                                    logger.error("Upstream error %d: %s", upstream.status, error_body)
                                    terminal_status = "incomplete"
                                    error_msg = self._translate_upstream_error(upstream.status, error_body)
                                    error_event = responses_format_error(
                                        {"code": "upstream_error", "message": error_msg},
                                        seq=translator._next_seq(),
                                    )
                                    await sr.write(error_event.encode())
                                    break
                                else:
                                    # Compaction succeeded — re-POST the same backend with the
                                    # compacted body. The counter gives the attempt back
                                    # (thinking-strip shape), so this re-POST does not consume
                                    # the failover budget. If the re-POST 413s again, the
                                    # `last_recovery_attempt` guard routes it to the standard
                                    # mark-unhealthy arm (second-413 parity with the
                                    # non-streaming path).
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    last_recovery_attempt = attempt
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    continue

                            # In balancing mode: mark unhealthy and try next backend for ANY error —
                            # except a signature rejection recovery could not fix: that history fails
                            # on every member alike, so it surfaces without cooling a backend (M17).
                            if (
                                self._backends
                                and self._current_backend_idx >= 0
                                and not _is_thinking_signature_error(upstream.status, error_body)
                            ):
                                kind = (
                                    "auth"
                                    if upstream.status in _AUTH_FAILURE_STATUSES
                                    else ("rate_limit" if upstream.status == 429 else "hard")
                                )
                                self._mark_backend_unhealthy(self._current_backend_idx, failure_kind=kind)
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call);
                                    # the non-2xx arm has no reset of its own, so the guard resets the
                                    # translator and invalidates the lifecycle strings (KBR-242
                                    # contract) so their state does not leak into the re-entry.
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        translator.reset()
                                        start_events = None
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "Responses stream failover: backend attempt %d/%d (status %d), "
                                        "switching backend",
                                        attempt + 1,
                                        max_attempts,
                                        upstream.status,
                                    )
                                    continue
                            elif self._should_retry_stream(upstream.status, error_body) and attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.debug(
                                    "Upstream %d, retrying in %.1fs (%d/%d)",
                                    upstream.status,
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue

                            # No healthy backends left or non-balancing mode — surface error to agent
                            logger.error("Upstream error %d: %s", upstream.status, error_body)
                            terminal_status = "incomplete"
                            error_msg = self._translate_upstream_error(upstream.status, error_body)
                            error_event = responses_format_error(
                                {"code": "upstream_error", "message": error_msg},
                                seq=translator._next_seq(),
                            )
                            await sr.write(error_event.encode())
                            break

                        # Success path — stream the response
                        line_buffer = bytearray()  # F23+F24: byte-based buffering
                        chunk_count = 0
                        done = False
                        stream_error = False
                        events_emitted = False
                        finish_events: list[str] = []  # buffered finish events
                        async for chunk_bytes in upstream.content:
                            chunk_count += 1
                            logger.debug("Upstream chunk #%d (%d bytes)", chunk_count, len(chunk_bytes))
                            if done:
                                break
                            try:
                                complete_lines = _append_sse_chunk(line_buffer, chunk_bytes)
                            except ValueError:
                                logger.error("SSE line exceeded maximum buffer size")
                                stream_error = True
                                done = True
                                break
                            for line in complete_lines:
                                if not line:
                                    continue
                                if line.startswith("data: "):
                                    # KBR-232: on a Messages-wire upstream the line is an
                                    # Anthropic event; the converter's output lines re-enter
                                    # the same body below and are never re-fed to it.
                                    upstream_lines = (
                                        [
                                            converted.decode("utf-8").removesuffix("\n\n")
                                            for converted in stream_converter.feed(f"{line}\n\n".encode())
                                        ]
                                        if stream_converter is not None
                                        else [line]
                                    )
                                    for line in upstream_lines:
                                        data_str = line[6:]
                                        if data_str.strip() == "[DONE]":
                                            logger.debug("Upstream [DONE] sentinel received")
                                            done = True
                                            break
                                        try:
                                            chunk = json.loads(data_str)
                                        except json.JSONDecodeError:
                                            logger.warning("Failed to parse upstream SSE data: %s", data_str[:200])
                                            continue
                                        # In balancing mode: detect in-stream errors and failover
                                        if self._is_upstream_stream_error(chunk):
                                            logger.warning(
                                                "Upstream sent error in stream chunk: %s", json.dumps(chunk)[:500]
                                            )
                                            if self._backends and self._current_backend_idx >= 0:
                                                cooldown = self._get_stream_error_cooldown(self._current_backend_idx)
                                                self._mark_backend_unhealthy(
                                                    self._current_backend_idx, cooldown=cooldown
                                                )
                                                if self._any_healthy_backend():
                                                    stream_error = True
                                                    done = True
                                                    break
                                            # No healthy backends — skip the error chunk, let terminal error handle it
                                            stream_error = True
                                            done = True
                                            break
                                        events = translator.translate_stream_chunk(response_id, chunk)
                                        # Buffer finish events to detect empty responses before writing
                                        if self._chunk_has_finish_reason(chunk):
                                            last_usage = chunk.get("usage")
                                            finish_events.extend(events)
                                        else:
                                            # Only a real event opens the lifecycle: a
                                            # non-finish chunk that translates to nothing
                                            # must not publish it before an empty verdict.
                                            if events:
                                                await _write_lifecycle_start()
                                            for event in events:
                                                logger.debug("SSE → %s", event.split("\n", 1)[0][:120])
                                                await sr.write(event.encode())
                                                events_emitted = True
                                                _request_emitted = True
                                    if done:
                                        break

                        logger.debug(
                            "Upstream stream ended. chunks=%d done=%s remaining_buffer=%d bytes",
                            chunk_count,
                            done,
                            len(line_buffer),
                        )

                        # Flush remaining buffer (last chunk without trailing \n)
                        if not done and line_buffer:
                            line = line_buffer.decode("utf-8", errors="replace").strip()
                            logger.debug("Flushing remaining buffer: %s", line[:500])
                            if line.startswith("data: "):
                                # KBR-232: same conversion as the main loop above.
                                upstream_lines = (
                                    [
                                        converted.decode("utf-8").removesuffix("\n\n")
                                        for converted in stream_converter.feed(f"{line}\n\n".encode())
                                    ]
                                    if stream_converter is not None
                                    else [line]
                                )
                                for line in upstream_lines:
                                    data_str = line[6:]
                                    if data_str.strip() != "[DONE]":
                                        try:
                                            chunk = json.loads(data_str)
                                            events = translator.translate_stream_chunk(response_id, chunk)
                                            if self._chunk_has_finish_reason(chunk):
                                                last_usage = chunk.get("usage")
                                                finish_events.extend(events)
                                            else:
                                                # Same guard as the main loop above: only a
                                                # real flushed event opens the lifecycle.
                                                if events:
                                                    await _write_lifecycle_start()
                                                for event in events:
                                                    logger.debug("SSE (flush) → %s", event.split("\n", 1)[0][:120])
                                                    await sr.write(event.encode())
                                                    events_emitted = True
                                                    _request_emitted = True
                                        except json.JSONDecodeError:
                                            logger.warning("Failed to parse flushed SSE data: %s", data_str[:200])

                        # Handle in-stream error failover
                        if stream_error:
                            if events_emitted:
                                logger.warning("Responses stream error after client events emitted; not retrying")
                                # Q14(a) (KBR-247): this arm fires for any in-stream
                                # error after the attempt has written, not only after
                                # an empty verdict. Falling through to the exhaustion
                                # arm below would still end the turn (KBR-250's
                                # break) but would claim "All upstream providers
                                # returned errors" — false on a single-provider
                                # profile that sent one mid-stream error. End the
                                # turn here with the accurate reason; the post-loop
                                # synthesize closes whatever the client saw open
                                # under `status="incomplete"`.
                                terminal_status = "incomplete"
                                error_event = responses_format_error(
                                    {
                                        "code": "upstream_error",
                                        "message": (
                                            "Upstream provider sent an error after the response had begun"
                                        ),
                                    },
                                    seq=translator._next_seq(),
                                )
                                try:
                                    await sr.write(error_event.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug(
                                        "Client disconnected before error could be sent for %s",
                                        response_id,
                                    )
                                break
                            elif attempt < max_attempts - 1:
                                translator.reset()
                                start_events = None
                                finish_events.clear()
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                # KBR-254: cross-class failover — this branch cannot drive a
                                # custom-transport provider via session.post(...). Re-dispatch into
                                # the custom-transport branch with the failover-selected provider
                                # as its initial selection (no further _select_backend call); the
                                # arm above already reset the translator and the lifecycle
                                # strings, so their state does not leak into the re-entry.
                                if self._active_provider.use_custom_transport:
                                    if _crossings >= _max_crossings:
                                        logger.warning(
                                            "Re-dispatch cap reached (%d crossings, cap %d); "
                                            "not crossing plain → custom",
                                            _crossings, _max_crossings,
                                            )
                                        _cross_cap_hit = True
                                        break
                                    _crossings += 1
                                    # Arm above already reset the translator + lifecycle strings.
                                    logger.info(
                                        "Re-dispatching plain → custom after transport-class "
                                        "failover (attempt %d, %d crossings)",
                                        attempt + 1, _crossings,
                                        )
                                    _cross_mode_to_custom = True
                                    break
                                url = self._build_upstream_url(cc_request)
                                headers = self._build_upstream_headers(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                logger.info(
                                    "Responses stream failover: in-stream error (no output yet), "
                                    "backend attempt %d/%d, switching backend",
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue
                            # No more backends — emit error event and mark incomplete.
                            # KBR-250: break here, so the exhausted in-stream error
                            # does not fall through to the empty-response gate below
                            # (the no-finish arm would otherwise write a second
                            # terminal error event after this one; the messages
                            # branch has always ended its in-stream-error exhaustion
                            # with a break).
                            terminal_status = "incomplete"
                            error_event = responses_format_error(
                                {"code": "upstream_error", "message": "All upstream providers returned errors"},
                                seq=translator._next_seq(),
                            )
                            try:
                                await sr.write(error_event.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug(
                                    "Client disconnected before error could be sent for %s",
                                    response_id,
                                )
                            break

                        # Check for empty response. KBR-250 extends the gate with
                        # the no-finish arm (`empty_no_finish`) so a stream whose
                        # upstream produced no finish chunk (zero bytes, [DONE]-only,
                        # or truncated before any chunk) enters the same ladder as
                        # the finish-chunk-empty case. When the ladder exhausts and
                        # the entry was the no-finish arm, write the D4 SSE error
                        # event and let the post-loop synthesize response.completed
                        # with status="incomplete" and write_eof. The
                        # `code: "empty_response"` field is the D4 discriminator on
                        # the Responses wire (TEST_SUITE.md §11 Q14, KBR-235).
                        #
                        # The post-emission arm (KBR-247, first branch inside the
                        # gate): an upstream that sends an empty finish chunk first
                        # latches `response_was_empty` True at that chunk, and
                        # content arriving after it never recomputes the flag — so
                        # this gate can fire after the request has already written
                        # to the client. Whole-response scoping only rules out the
                        # opposite content-then-empty-finish ordering (pinned by
                        # test_content_then_empty_finish_never_fires_the_empty_gate);
                        # see TEST_SUITE.md §11 Q14. `empty_no_finish` still
                        # requires `not events_emitted` on the current attempt; a
                        # prior attempt's emission is what `_request_emitted`
                        # carries into this gate.
                        empty_no_finish = not finish_events and not events_emitted
                        if (translator.response_was_empty and finish_events) or empty_no_finish:
                            # KBR-247 (§11 Q14(a)): when the empty verdict fires after
                            # the request has already written anything to the client
                            # — content arriving after the empty finish chunk was
                            # written live, since the chunk reset the translator and
                            # a new text item was opened on the wire — the empty
                            # ladder must not start a second attempt. Drop the
                            # buffered fallback events (the half-open lifecycle
                            # belongs to the post-loop `synthesize_completed_events`,
                            # which closes the item the client saw open under
                            # `status="incomplete"`), emit one terminal error, and
                            # let the agent retry the turn. No backend is charged:
                            # a polite empty reply keeps the empty ladder's
                            # no-quarantine model.
                            if _request_emitted:
                                finish_events.clear()
                                terminal_status = "incomplete"
                                logger.warning(
                                    "Responses stream empty response after content was emitted for %s; ending the turn",
                                    response_id,
                                )
                                error_event = responses_format_error(
                                    {
                                        "code": "upstream_error",
                                        "message": _EMPTY_RESPONSE_AFTER_EMISSION_MESSAGE,
                                    },
                                    seq=translator._next_seq(),
                                )
                                try:
                                    await sr.write(error_event.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug(
                                        "Client disconnected before error could be sent for %s",
                                        response_id,
                                    )
                                break
                            translator.reset()
                            start_events = None
                            finish_events.clear()
                            if self._backends and self._current_backend_idx >= 0:
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call); the
                                    # arm above already reset the translator and the lifecycle
                                    # strings, so their state does not leak into the re-entry.
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        # Arm above already reset the translator + lifecycle strings.
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "Responses stream empty response: attempt %d/%d, switching backend",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                logger.warning(
                                    "All backends returned empty response for %s, emitting fallback",
                                    response_id,
                                )
                            elif attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.warning(
                                    "Responses stream empty response: retrying in %.1fs (%d/%d)",
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue
                            else:
                                logger.warning(
                                    "Responses stream empty response after %d attempts, emitting fallback",
                                    max_attempts,
                                )

                            if empty_no_finish:
                                # D4 exhaustion: no prior emission, every attempt
                                # empty. Write the D4 SSE error event and let the
                                # post-loop synthesize response.completed(incomplete)
                                # and write_eof.
                                terminal_status = "incomplete"
                                error_event = responses_format_error(
                                    {
                                        "code": "empty_response",
                                        "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                    },
                                    seq=translator._next_seq(),
                                )
                                try:
                                    await sr.write(error_event.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug(
                                        "Client disconnected before empty-response exhaustion "
                                        "error could be sent for %s",
                                        response_id,
                                    )
                                break

                        # Write buffered finish events to client. The hook is
                        # defensive: by the time control reaches a real non-empty
                        # response the first content write already fired it, and an
                        # EOF-without-finish empty stream (no finish events) must not
                        # gain a half-open lifecycle it does not have today.
                        if finish_events:
                            await _write_lifecycle_start()
                        for event in finish_events:
                            logger.debug("SSE (finish) → %s", event.split("\n", 1)[0][:120])
                            await sr.write(event.encode())
                        self._log_usage(last_usage)
                        # Mark backend healthy on clean stream completion
                        if self._backends and self._current_backend_idx >= 0:
                            self._mark_backend_healthy(self._current_backend_idx)
                        break  # Exit retry loop
            except asyncio.TimeoutError:
                terminal_status = "incomplete"
                logger.error("Upstream POST timed out after %ds for %s", _STREAM_READ_TIMEOUT, response_id)
                error_event = responses_format_error(
                    {
                        "code": "timeout",
                        "message": (
                            f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s). Try /clear to reduce context size."
                        ),
                    },
                    seq=translator._next_seq(),
                )
                try:
                    await sr.write(error_event.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before timeout error could be sent for %s", response_id)
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected during Responses API streaming for %s", response_id)
            except Exception as exc:
                terminal_status = "incomplete"
                logger.exception("Exception in _stream_responses: %s", exc)
                error_event = responses_format_error(
                    {"code": "internal_error", "message": str(exc)},
                    seq=translator._next_seq(),
                )
                try:
                    await sr.write(error_event.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before error could be sent for %s", response_id)


            # Dispatch-loop routing (KBR-254). Every plain-POST crossing site
            # ran pre-emission, so a re-dispatch here starts the matching branch
            # on a fresh attempt of the same request.
            if _cross_mode_to_custom:
                continue
            if _cross_cap_hit:
                logger.warning(
                    "Re-dispatch cap reached (%d crossings, cap %d); surfacing "
                    "cross-class exhaustion for %s",
                    _crossings,
                    _max_crossings,
                    response_id,
                )
                terminal_status = "incomplete"
                error_event = responses_format_error(
                    {
                        "code": "cross_class_exhaustion",
                        "message": (
                            "Upstream backends exhausted (the bridge could not "
                            "land on a usable backend on this request)"
                        ),
                        "reason": "cross_class_exhaustion",
                    },
                    seq=translator._next_seq(),
                )
                try:
                    await sr.write(error_event.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug(
                        "Client disconnected before error could be sent for %s",
                        response_id,
                    )
                break
            break
        # Ensure response.completed lifecycle is always sent before EOF
        try:
            synthesize_events = translator.synthesize_completed_events(
                response_id,
                model,
                status=terminal_status,
            )
            logger.debug("synthesize_completed_events produced %d events", len(synthesize_events))
            for event in synthesize_events:
                logger.debug("SSE (synthesize) → %s", event.split("\n", 1)[0][:120])
                await sr.write(event.encode())
        except (ConnectionResetError, BrokenPipeError, OSError):
            logger.debug("Client disconnected before completion events for %s", response_id)

        logger.info("Responses stream completed for %s (upstream_status=%s)", response_id, upstream_status)
        # Client (e.g. Codex CLI) may disconnect before write_eof() completes — benign race.
        try:
            await sr.write_eof()
        except (ConnectionResetError, BrokenPipeError, OSError):
            logger.debug("Client disconnected before stream EOF for %s", response_id)
        return sr

    # ── Messages API handler ──────────────────────────────────────────────

    async def _handle_messages(self, request: web.Request) -> web.StreamResponse:
        # pragma: no mutate block
        """Handle an inbound Anthropic Messages request end to end.

        Validates and normalizes the request, then either streams the reply
        (delegating to :meth:`_stream_messages`) or, non-streaming, sends one
        upstream request and decides by the reply's shape: a native
        Messages-shaped reply is judged through the D3 truncation check and
        the empty gate (KBR-306) before it ships as-is; a Chat
        Completions-shaped reply is judged by the empty gate and translated.
        Errors surface in the endpoint's own envelope (``type: "error"``).

        Args:
            request: The inbound client request carrying the Messages API body.

        Returns:
            A JSON ``Response`` — the translated message, the D3 ``400``
            truncation terminal, or the D4 ``502 empty_response`` terminal —
            or, for ``stream: true``, the prepared SSE stream.
        """
        # The relay opt-in lives at the bridge boundary, not the launcher:
        # a server that was not launched for Claude Code refuses any pool
        # containing a subscription backend before selection or body parsing.
        if self._subscription_relay_forbidden():
            return self._subscription_route_rejection(style="anthropic")
        exc = await self._select_backend_or_hold(request)
        if exc is not None:
            return self._all_unhealthy_response(exc, style="anthropic")
        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            logger.warning("Messages API request body exceeded %d bytes", _CLIENT_MAX_SIZE)
            return self._error_response(
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "Request body too large"},
                },
            )
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning("Malformed JSON in Messages API request body: %s", exc)
            return self._error_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )

        logger.debug("═══ MESSAGES API REQUEST ═══")
        logger.debug("Request body: %s", json.dumps(body, indent=2, ensure_ascii=False))

        # KBR-328: set on every Messages request, so a probe's flag can never
        # outlive it. Meaningful only for a pool: a single backend never walks.
        quota_probe = bool(self._backends) and _is_quota_probe(body)
        _quota_probe.set(quota_probe)
        if quota_probe:
            logger.info("Claude Code quota probe: one attempt, no failover, no transient-failure parking")

        # Subscription traffic is Claude Code's own request: relay it byte for
        # byte (until Anthropic refuses its reasoning, §16) instead of translating
        # it. `request.read()` serves the cached
        # bytes `request.json()` consumed above, so this performs no second I/O.
        if _is_subscription_provider(self._active_provider):
            if not isinstance(body, dict):
                return self._error_response(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": f"Request body must be a JSON object, got {type(body).__name__}",
                        },
                    },
                )
            try:
                relayed = await self._relay_subscription_messages(
                    request, body, await request.read(), may_fall_over=True
                )
            except Exception as exc:
                envelope = self._relay_failure_envelope(exc)
                if envelope is None:
                    raise
                return envelope
            if relayed is not None:
                return relayed
            # The relay failed before any byte reached the client and selected a
            # translated member: the walk below serves the request under that
            # member's own key. Claude Code's OAuth headers go no further (§16).
            request[_RELAY_REFUSED_REQUEST_KEY] = True

        try:
            _normalize_messages_request(body)
        except InvalidMessagesRequest as exc:
            logger.warning("Malformed Messages API request body: %s", exc)
            return self._error_response(
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": str(exc)},
                },
            )

        try:
            translator = MessagesTranslator(thinking_warned=self._thinking_warned)
            if self._active_provider.use_native_messages:
                cc_request = dict(body)
                cc_request["_native_messages_request"] = True
                self._normalize_model(cc_request)
                self._active_provider.normalize_request(cc_request)
                logger.debug("Native Messages request: %s", json.dumps(cc_request, indent=2, ensure_ascii=False))
            else:
                cc_request = translator.translate_request(body)
                self._normalize_model(cc_request)
                self._active_provider.normalize_request(cc_request)
                self._thinking_warned = translator.thinking_warned
                logger.debug("Translated CC request: %s", json.dumps(cc_request, indent=2, ensure_ascii=False))

            # Truncate oversized tool results before compaction runs
            self._truncate_oversized_tool_results(cc_request)

            # Compact messages before size check
            try:
                self._apply_compaction(cc_request)
            except CompactionFailedError:
                return self._compaction_failed_response(style="anthropic")

            # P4: Context size guardrail
            size_error = self._check_request_size(cc_request)
            if size_error is not None:
                return size_error

            if cc_request.get("stream"):
                return await self._stream_messages(request, body, translator, cc_request)

            try:
                cc_response = await self._request_with_retry(cc_request)
            except CompactionFailedError:
                # Must precede `except Exception`, which would render a 500.
                return self._compaction_failed_response(style="anthropic")
            except Exception as exc:
                # §16 last resort: the translated walk is exhausted and the
                # error would surface pre-emission (non-streaming writes
                # nothing before this point). Both error arms cross — a walk
                # whose last attempt is a custom-transport member re-raises a
                # ProviderError, which must cross like an UpstreamError would.
                # A request-shaped failure is barred: the body is known-bad.
                try:
                    relay_response = (
                        None
                        if self._crossing_barred(_surfaced_status(exc))
                        else await self._relay_last_resort(request, body)
                    )
                except Exception as relay_exc:
                    # The crossing applied and the relay attempt itself
                    # failed: the relay's own envelope wins (§16) — a stall
                    # 504s like the arrival path instead of landing in the
                    # function-level 500 internal-error handler (review
                    # 2026-10-29). A non-transport failure is a bug and
                    # propagates untouched.
                    envelope = self._relay_failure_envelope(relay_exc)
                    if envelope is None:
                        raise
                    return envelope
                if relay_response is not None:
                    return relay_response
                if isinstance(exc, UpstreamError):
                    error_msg = self._translate_upstream_error(exc.status, exc.body)
                    return web.json_response(
                        {"type": "error", "error": {"type": "api_error", "message": error_msg}},
                        status=exc.status,
                    )
                error_msg = self._custom_transport_error_message(exc)
                return web.json_response(
                    {"type": "error", "error": {"type": "api_error", "message": error_msg}},
                    status=500,
                )

            # Decide by the reply's shape: a native provider answers in Chat Completions form
            # when `_native_messages_request` is unset (it is set only in the native branch
            # above, and cleared by the tool_use-format fallback) (KBR-237).
            if cc_response.get("type") == "message":
                # D3 (KBR-235): a truncation before content is not delivered as a blank
                # reply — it fails at once with a request-shaped 400 the agent will not
                # retry, matching the native streaming branch.
                truncation = self._messages_truncation_before_content(cc_response)
                if truncation is not None:
                    return web.json_response(_d3_truncation_error_body(truncation), status=400)
                # KBR-306: judge the parsed native reply through the Messages-shaped arm
                # of _is_empty_cc_response (mirrors PreambleHold._block_start_releases Q14 D1;
                # a thinking block does not count as content, consistent with the streaming
                # hold; tool_use blocks count as content per D1). The empty ladder already
                # walked inside _request_with_retry (its built-in walk — mirror the existing
                # walk, invent no second ladder); the gate sits after the walk, before the
                # audit/bill/mark block, so a judged-empty completion triggers no handler
                # side effects at all. The D4 body byte-images the elif D4 (server.py:5510)
                # and the streaming S11 terminal (server.py:7095); one client branch
                # (502, reason=empty_response) covers the route in both stream modes.
                # Whitespace-only text carries over as non-empty (arm as-is — closing that
                # cell would require widening the arm AND the streaming hold together,
                # changing streaming behaviour the ticket records as fine); reasoning-only
                # trade-off KBR-287/293/297/298/300 carries over unchanged.
                if self._is_empty_cc_response(cc_response):
                    logger.warning(
                        "Messages non-streaming empty native response (%s), responding with the "
                        "empty-response terminal",
                        self._active_provider.provider_type,
                    )
                    # §16: this terminal is a pre-emission walk-exhaustion
                    # point like the error terminals — every translated
                    # member answered empty and nothing reached the client —
                    # so the subscription relay is offered before it (review
                    # 2026-10-29). The relay's own envelope wins when the
                    # crossing fails (review round 4).
                    try:
                        relay_response = await self._relay_last_resort(request, body)
                    except Exception as relay_exc:
                        envelope = self._relay_failure_envelope(relay_exc)
                        if envelope is None:
                            raise
                        return envelope
                    if relay_response is not None:
                        return relay_response
                    return web.json_response(
                        {
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                "reason": "empty_response",
                            },
                        },
                        status=502,
                    )
                result = cc_response
            # KBR-298 widened by KBR-300, KBR-304 closed the native carve-out: judge
            # the parsed cc_response through _is_empty_cc_response before
            # translate_response dresses it in fabricated fallback text. KBR-298
            # gated on use_custom_transport and closed only the custom-transport
            # cell; KBR-300 widens to the ticket's literal predicate —
            # `not use_native_messages and _is_empty_cc_response(cc_response)` — so
            # the same gate closes the raw-CC cell (use_custom_transport = False,
            # the default) without a parallel structure to maintain; KBR-304 drops
            # the `not use_native_messages` conjunct so native providers — including
            # the KBR-237 tool-use-format fallback cell on this route (a native
            # Anthropic provider whose reply is CC-shaped) — hit the same D4
            # terminal. The empty ladder already walked inside _request_with_retry
            # (its built-in walk — mirror the existing walk, invent no second
            # ladder); the exhaust of that walk is a defined D4 terminal, not a
            # fabricated assistant reply, and no usage is billed and no backend is
            # marked healthy for a judged-empty completion. The gate sits in the
            # translated arm, so a native Messages reply (the `if` above) is
            # structurally unreachable here. The reasoning-only accepted trade-off
            # KBR-287/293/297/298 pin carries over (none of the three custom parsers
            # surfaces reasoning; on raw-CC the KBR-277 predicate counts
            # reasoning_content non-empty as content and releases the reply).
            elif self._is_empty_cc_response(cc_response):
                logger.warning(
                    "Messages non-streaming empty response (%s), responding with the "
                    "empty-response terminal",
                    self._active_provider.provider_type,
                )
                # §16: pre-emission walk exhaustion — offer the relay before
                # the terminal (review 2026-10-29). The relay's own envelope
                # wins when the crossing fails (review round 4).
                try:
                    relay_response = await self._relay_last_resort(request, body)
                except Exception as relay_exc:
                    envelope = self._relay_failure_envelope(relay_exc)
                    if envelope is None:
                        raise
                    return envelope
                if relay_response is not None:
                    return relay_response
                return web.json_response(
                    {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                            "reason": "empty_response",
                        },
                    },
                    status=502,
                )
            else:
                result = translator.translate_response(cc_response, context=self._empty_response_context())
            self._audit_response_tool_use(result, collect_tool_schemas(body))
            # A native Messages reply names its counters input_tokens/output_tokens,
            # which _log_usage would read as zeros (issue #316); a CC-shaped reply
            # (translated, or KBR-237's fallback) already uses the names it reads.
            if cc_response.get("type") == "message":
                self._log_usage(_anthropic_usage_for_attribution(cc_response.get("usage")))
            else:
                self._log_usage(cc_response.get("usage"))
            if self._backends and self._current_backend_idx >= 0:
                self._mark_backend_healthy(self._current_backend_idx)
            return web.json_response(result)
        except Exception as exc:
            logger.exception(
                "Unhandled exception in Messages handler: %s: %s",
                type(exc).__name__,
                exc,
            )
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "internal_error",
                        "message": "An internal error occurred. Check kitty logs for details.",
                    },
                },
                status=500,
            )

    def _subscription_relay_headers(self, request: web.Request) -> dict[str, str]:
        # pragma: no mutate block
        """Build the upstream header set for the subscription relay.

        Every end-to-end inbound header keeps its value — including Claude
        Code's OAuth ``Authorization`` and any inbound ``x-api-key``. Only
        the routing and framing headers of the localhost hop are dropped; no
        credential is synthesized, so no ``x-api-key`` appears unless the
        client sent one. :func:`_declare_mcp_replay_beta` is the one later
        addition.

        Args:
            request: The inbound client request.

        Returns:
            The headers to post upstream.
        """
        return {
            key: value for key, value in request.headers.items() if key.lower() not in _SUBSCRIPTION_STRIPPED_HEADERS
        }

    def _subscription_relay_forbidden(self) -> bool:
        # pragma: no mutate block
        """Return whether subscription traffic must be refused on this server.

        The relay exists only for Claude Code launches, which opt in at
        construction. A server that was not opted in refuses any pool
        containing a subscription backend — the bridge-boundary half of the
        Claude-only rule whose launcher half lives in
        :func:`kitty.profiles.eligibility.require_launcher_eligible_profile`.

        Returns:
            True when the relay is not allowed here and a subscription
            backend is present.
        """
        if self._allow_subscription_relay:
            return False
        if _is_subscription_provider(self._active_provider):
            return True
        return any(_is_subscription_provider(backend[0]) for backend in (self._backends or []))

    def _subscription_route_rejection(self, *, style: str) -> web.Response:
        # pragma: no mutate block
        """Reject a subscription backend on a route it cannot serve.

        The subscription relay exists only on ``POST /v1/messages``; any
        other ingress would have to translate the request, which the
        subscription contract forbids. The rejection happens before any
        upstream traffic or health transition.

        Args:
            style: Error dialect of the calling endpoint — ``"anthropic"``
                (``/v1/messages``), ``"openai_chat"`` (``/v1/chat/completions``),
                ``"openai_responses"`` (``/v1/responses``), or ``"google"``
                (Gemini ``generateContent``).

        Returns:
            The 400 JSON response in the calling endpoint's dialect.
        """
        message = (
            "Profile uses an Anthropic Claude.ai subscription and requires the Claude Code "
            "Messages relay (POST /v1/messages)"
        )
        # The dialect branches mix value types, so the union is declared up
        # front rather than inferred from the first branch.
        body: dict
        if style == "openai_chat":
            body = {"error": {"message": message, "type": "invalid_request_error"}}
        elif style == "openai_responses":
            body = {"error": {"code": "invalid_request", "message": message}}
        elif style == "google":
            body = {"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}}
        else:  # anthropic
            body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        return self._error_response(body)

    def _subscription_error_message_envelope(self, exc: UpstreamError) -> web.Response:
        # pragma: no mutate block
        """Render an :class:`UpstreamError` as the agent's error envelope.

        The same shape the handler's subscription branch answers with, so a
        failure surfaced from inside the relay loop is indistinguishable from
        one surfaced in single-backend mode.

        Args:
            exc: The relay failure carrying status and bounded body.

        Returns:
            The JSON error response carrying the upstream status.
        """
        return web.json_response(
            {
                "type": "error",
                "error": {"type": "api_error", "message": self._subscription_error_message(exc)},
            },
            status=exc.status,
        )

    def _subscription_error_message(self, exc: UpstreamError) -> str:
        # pragma: no mutate block
        """Agent-facing message for a relay failure, subscription-aware.

        The shared translator speaks the API-key dialect for 401/403 — a
        subscription profile has no API key and setup takes none, so its
        auth-class rejections point at the Claude Code session instead.
        Everything else keeps the shared translator's message, including the
        Cloudflare 403 branch, which already disclaims the key.

        Args:
            exc: The relay failure carrying status and bounded body.

        Returns:
            The message shown to the agent.
        """
        text = exc.body if isinstance(exc.body, str) else ""
        if exc.status in (401, 403) and not (exc.status == 403 and self._is_cloudflare_block(exc.status, text)):
            if exc.status == 403 and is_entitlement_error(exc.status, text):
                return (
                    "Anthropic rejected this request for your Claude.ai subscription (HTTP 403): "
                    "the plan does not cover this model or action."
                )
            return (
                f"Your Claude Code session was rejected by Anthropic (HTTP {exc.status}). "
                "Run `claude auth login` to sign in again, then retry."
            )
        return self._translate_upstream_error(exc.status, exc.body)

    async def _relay_last_resort(self, request: web.Request, body: dict) -> web.StreamResponse | None:
        # pragma: no mutate block
        """Cross an exhausted translated Messages walk into the raw relay.

        The overflow role a mixed pool's subscription member exists to play
        (§16): when every translated attempt has failed and the error would
        surface before any byte has reached the client, the healthy member is
        selected and the original inbound bytes, not any compacted form, are
        relayed under Claude Code's own headers. The relay keeps all of its
        semantics — its refused-reasoning recovery, the shared health classifier,
        and its own terminal envelopes when it fails too. It does not fall over
        again: the translated walk has already been exhausted.

        Args:
            request: The inbound client request (raw bytes are re-read from
                aiohttp's cache, never re-parsed from ``body``).
            body: The parsed inbound body, used only for the stream flag and
                the upstream URL.

        Returns:
            The relay's response, or ``None`` when the crossing does not
            apply: single-backend mode, the relay forbidden, no healthy
            member, the relay already refused this request, or the original
            bytes unreadable.

        Raises:
            Exception: Whatever the relay attempt raises once the crossing
                applies. Callers render the relay's terminal envelope via
                :meth:`_relay_failure_envelope` and re-raise what it does
                not own (a bug). Callers also bar request-shaped failures
                (:func:`_surfaced_status` + :meth:`_crossing_barred`) before offering — "every
                translated attempt has failed" means member-shaped
                failures (auth, rate limit, upstream breakage); a body two
                members already rejected with 400 is not offered again.
        """
        if not self._backends or self._subscription_relay_forbidden():
            return None
        # KBR-328: the quota probe had its one attempt; crossing would spend another member on it.
        if _quota_probe.get():
            return None
        # This walk may itself be the relay's fall-over; relaying again would only repeat the refusal.
        if request.get(_RELAY_REFUSED_REQUEST_KEY):
            return None
        if not self._any_healthy_backend(require_subscription=True):
            return None
        self._select_backend(require_subscription=True)
        logger.info(
            "Crossing translated → subscription relay (last resort): member %s",
            self._backends[self._current_backend_idx][2].name,
        )
        try:
            raw = await request.read()
        except Exception:
            logger.debug("Last-resort crossing could not read the original bytes", exc_info=True)
            return None
        return await self._relay_subscription_messages(request, body, raw)

    @staticmethod
    def _crossing_barred(status: int | None) -> bool:
        """Report whether a surfaced upstream status bars the relay.

        A 400/404/413/422 from the last translated attempt means the request
        itself is bad — F4 stops the walk on it and D3's rationale says the
        agent will not retry, so another attempt at a body known to be malformed
        gains nothing (review round 4). Auth and rate-limit statuses stay
        member-shaped: the crossing is exactly what serves them.

        Args:
            status: The surfaced upstream status (``None`` — no upstream
                exchange, e.g. a transport failure — never bars).

        Returns:
            True when the relay must not be offered for this failure.
        """
        return status in (400, 404, 413, 422)

    def _relay_failure_envelope(self, exc: Exception) -> web.Response | None:
        """Render the relay's terminal envelope for a failed relay attempt.

        One implementation of the arrival path's handler chain, shared with
        the crossing sites (§16: the crossing reuses the relay's terminal
        envelopes): an upstream status surfaces the provider's envelope, a
        stall the 504 envelope with the /clear hint, and a dropped wire the
        connection-failed envelope. A non-transport failure is a bug and
        gets ``None`` so the caller re-raises it untouched.

        Args:
            exc: The failure raised by the relay attempt.

        Returns:
            The envelope response, or ``None`` when the failure is not one
            the relay owns.
        """
        if isinstance(exc, UpstreamError):
            return self._subscription_error_message_envelope(exc)
        if isinstance(exc, asyncio.TimeoutError):
            # A stalled upstream mirrors the translated Messages path: the
            # agent gets its 504 envelope and no backend is parked — a
            # timeout is a slow request, not a sick backend.
            logger.error("Upstream POST timed out after %ds for the subscription relay", _STREAM_READ_TIMEOUT)
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": (
                            f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s). "
                            "Try /clear to reduce context size."
                        ),
                    },
                },
                status=504,
            )
        if _is_transport_error(exc):
            # Single-backend mode has no relay loop, so a dropped wire to
            # Anthropic would otherwise surface as the middleware's
            # bridge-shaped 500. Balancing parks and fails over inside the
            # loop; here there is no backend to park, and the agent gets
            # the same api_error envelope the translated non-streaming arm
            # answers for a generic failure.
            logger.warning("Subscription relay transport failure: %s", exc)
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "Upstream connection to Anthropic failed. Check the network and try again.",
                    },
                },
                status=500,
            )
        return None

    async def _relay_subscription_messages(
        self, request: web.Request, body: dict, raw: bytes, *, may_fall_over: bool = False
    ) -> web.StreamResponse | None:
        # pragma: no mutate block
        """Relay Claude Code's Messages request to Anthropic byte for byte.

        The body changes only after Anthropic refuses its reasoning (see
        :meth:`_relay_attempt_recovering_thinking`). A failure that leaves no
        subscription sibling falls over to a translated member when the caller
        allows it, so one rejected attempt does not end the turn while the rest
        of the pool is healthy (§16).

        Args:
            request: The inbound client request.
            body: Parsed for the stream flag, the upstream URL and any recovery;
                a fall-over always serves it unedited.
            raw: The inbound JSON bytes, exactly as received.
            may_fall_over: Whether a translated walk can take over. True on the
                arrival path; False on the last-resort crossing, whose translated
                walk has already been exhausted.

        Returns:
            The upstream JSON or SSE reply as received, a terminal envelope, or
            ``None`` when a translated member was selected to serve the request.

        Raises:
            UpstreamError: When the relay's retry policy exhausts.
            asyncio.TimeoutError: When the upstream read timeout expires.
        """
        url = self._build_upstream_url(body)
        headers = self._subscription_relay_headers(request)
        # Another member's MCP blocks stay in the history, and Anthropic refuses them undeclared (§16).
        if _has_mcp_blocks(body):
            headers = _declare_mcp_replay_beta(headers, request.headers.getall("anthropic-beta", []))
        # KBR-328: the quota probe gets this one member and no walk -- neither to
        # a subscription sibling nor over to a translated member.
        quota_probe = _quota_probe.get()
        may_fall_over = may_fall_over and not quota_probe
        # One grace budget per request, shared across members, exactly as the
        # translated routes ride out connection trouble (README Balanced
        # Profiles promises this pool-wide).
        grace = TransportGrace()
        if not self._backends:
            while True:
                try:
                    return await self._relay_attempt_recovering_thinking(request, body, raw, url, headers)
                except Exception as exc:
                    # Single-backend mode honours the same grace before
                    # surfacing: the handler's transport arm answers once the
                    # window is spent.
                    if not await self._wait_out_transport_blip(exc, grace):
                        raise
        while True:
            try:
                response = await self._relay_attempt_recovering_thinking(request, body, raw, url, headers)
            except UpstreamError as exc:
                self._mark_subscription_unhealthy(exc)
                # The probe's answer is the upstream's answer: no next member.
                if quota_probe:
                    return self._subscription_error_message_envelope(exc)
                # Subscription siblings share one identity and would refuse the
                # same request, and nothing was parked, so retrying could not end.
                if exc.status in _RELAY_REQUEST_SHAPED_STATUSES:
                    if self._fall_over_to_translated(may_fall_over):
                        return None
                    return self._subscription_error_message_envelope(exc)
            except Exception as exc:
                # A dropped wire to Anthropic first rides out the same
                # transport grace every translated route honours: retry the
                # same member while the window lasts. Once the window is
                # spent it is a sick backend: park it as transport and fail
                # over. Anything that is not a transport blip propagates
                # untouched.
                if await self._wait_out_transport_blip(exc, grace):
                    continue
                if not _is_transport_error(exc):
                    raise
                # The probe parks nothing for a transport blip and tries no other
                # member; the caller renders the relay's transport envelope.
                if quota_probe:
                    raise
                if self._current_backend_idx >= 0:
                    self._mark_backend_unhealthy(self._current_backend_idx, failure_kind="transport")
            else:
                if self._current_backend_idx >= 0:
                    self._mark_backend_healthy(self._current_backend_idx)
                return response
            # No eligible subscription sibling left: the existing terminal.
            # Checked before selecting so the cooldown gamble cannot send an
            # already-parked member another doomed attempt.
            if not self._any_healthy_backend(require_subscription=True):
                if self._fall_over_to_translated(may_fall_over):
                    return None
                return self._all_unhealthy_response(
                    self._subscription_all_unhealthy(whole_pool=may_fall_over), style="anthropic"
                )
            try:
                self._select_backend(require_subscription=True)
            except AllBackendsUnhealthyError:
                # Lost a race with another request, which parked the last
                # eligible member between the check and the selection.
                if self._fall_over_to_translated(may_fall_over):
                    return None
                return self._all_unhealthy_response(
                    self._subscription_all_unhealthy(whole_pool=may_fall_over), style="anthropic"
                )
            url = self._build_upstream_url(body)

    def _fall_over_to_translated(self, may_fall_over: bool) -> bool:
        # pragma: no mutate block
        """Select a translated member to serve a request the relay could not.

        Args:
            may_fall_over: Whether the caller has a translated walk to continue into.

        Returns:
            True when a translated member is now the active backend.
        """
        if not may_fall_over or not self._backends or not self._any_healthy_backend():
            return False
        try:
            self._select_backend()
        except AllBackendsUnhealthyError:
            return False
        logger.warning(
            "Subscription relay failed; falling over to translated member %s",
            self._backends[self._current_backend_idx][2].name,
        )
        return True

    async def _relay_attempt_recovering_thinking(
        self, request: web.Request, body: dict, raw: bytes, url: str, headers: dict[str, str]
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Post one relay attempt, removing reasoning Anthropic refuses to verify.

        A mixed pool's transcript carries ``thinking`` blocks other members signed,
        and Anthropic rejects the whole request for them. The first attempt stays
        byte-exact: only Anthropic can say which signatures it accepts, and guessing
        from their shape would edit transcripts it would have served. A refusal
        removes the reasoning Anthropic did not issue through this bridge and
        retries the same member, and later requests do that before relaying. If
        Anthropic still refuses, the translated routes' escalating strip takes
        over and the issued signatures are forgotten, since they could not be
        trusted. Bytes change only when a block was actually removed.

        Args:
            request: The inbound client request.
            body: The parsed inbound body; never edited.
            raw: The inbound JSON bytes, exactly as received.
            url: The upstream Messages endpoint.
            headers: The relayed end-to-end headers.

        Returns:
            The upstream reply.

        Raises:
            UpstreamError: When the upstream fails for any other reason, or the
                strip has nothing left to remove.
        """
        working = dict(body)
        payload = raw
        if self._relay_strip_thinking and _strip_thinking_not_issued(working, self._relay_issued_signatures):
            logger.debug("Subscription relay removed reasoning Anthropic did not issue before relaying")
            self._record_thinking_stripped()
            payload = json.dumps(working).encode()
        strips_done = 0
        while True:
            try:
                return await self._relay_subscription_attempt(request, working, payload, url, headers)
            except UpstreamError as exc:
                # The park alone says "hard"; without the upstream's words a rejection cannot be diagnosed.
                logger.error("Subscription relay upstream error %d: %s", exc.status, exc.body)
                if not _is_thinking_signature_error(exc.status, exc.body):
                    raise
                self._relay_strip_thinking = True
                if not _strip_thinking_not_issued(working, self._relay_issued_signatures):
                    if not _recover_rejected_thinking(working, exc.body, strips_done):
                        raise
                    strips_done += 1
                    # Anthropic refused blocks it had signed, so recognising them proves nothing.
                    self._relay_issued_signatures.clear()
                self._record_thinking_stripped()
                logger.warning("Subscription relay removed reasoning Anthropic refused; retrying the same member")
                payload = json.dumps(working).encode()

    def _subscription_all_unhealthy(self, *, whole_pool: bool = False) -> AllBackendsUnhealthyError:
        # pragma: no mutate block
        """Build the all-unhealthy error for an exhausted subscription pool.

        Carries each member's remaining cooldown and cause so the 503 names the
        rate limit, auth, or entitlement failure that took the pool down — the
        same shape selection failures produce.

        Args:
            whole_pool: Report every member. True when the fall-over was refused
                because the rest of the pool is down too, so the 503 does not name
                one backend while several are out. False on the crossing, which
                speaks only for the subscription subset.

        Returns:
            The error to render with :meth:`_all_unhealthy_response`.
        """
        now = time.monotonic()
        backend_status = []
        remaining_periods: list[int] = []
        for idx, backend in enumerate(self._backends or []):
            if not whole_pool and not _is_subscription_provider(backend[0]):
                continue
            health = self._backend_health[idx]
            remaining = 0
            if health["failed_at"] is not None:
                elapsed = now - health["failed_at"]
                remaining = max(0, int(health["cooldown"] - elapsed))
            remaining_periods.append(remaining)
            backend_status.append(
                {
                    "name": backend[2].name,
                    "healthy": False,
                    "remaining_cooldown": remaining,
                    "reason": health.get("last_failure_kind") or "unknown",
                }
            )
        retry_after = min(remaining_periods, default=0)
        return AllBackendsUnhealthyError(backend_status, retry_after)

    def _mark_subscription_unhealthy(self, exc: UpstreamError) -> None:
        # pragma: no mutate block
        """Park the active subscription backend under the existing failure kind.

        Uses the shared classifier precedence (cloudflare > entitlement >
        rate_limit > auth > hard) so a subscription member cools
        down exactly like any other backend. Rate limits honor the upstream
        ``Retry-After`` hint the failure carries, when present. Transport
        blips never arrive here — they bypass :class:`UpstreamError` and are
        parked by the relay loop itself. A rejection of the request itself
        parks nobody: the member is healthy, and a cooldown would only take it
        away from the requests it can serve (§16).

        Args:
            exc: The relay failure carrying status, body, and retry hint.
        """
        idx = self._current_backend_idx
        if idx < 0:
            return
        text = exc.body if isinstance(exc.body, str) else json.dumps(exc.body, ensure_ascii=False)
        if exc.status in _RELAY_REQUEST_SHAPED_STATUSES:
            return
        if exc.status == 429:
            failure_kind = "rate_limit"
        elif isinstance(exc.body, str) and self._is_cloudflare_block(exc.status, exc.body):
            failure_kind = "cloudflare"
        elif exc.status == 403 and is_entitlement_error(exc.status, text):
            failure_kind = "entitlement"
        elif exc.status in (401, 403):
            failure_kind = "auth"
        else:
            failure_kind = "hard"
        cooldown = exc.retry_after if failure_kind == "rate_limit" else None
        if cooldown is not None:
            self._mark_backend_unhealthy(idx, failure_kind=failure_kind, cooldown=cooldown)
        else:
            self._mark_backend_unhealthy(idx, failure_kind=failure_kind)

    async def _relay_subscription_attempt(
        self, request: web.Request, body: dict, raw: bytes, url: str, headers: dict[str, str]
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Post one relay attempt upstream.

        Non-streaming replies return the upstream bytes verbatim; streaming
        replies pump through :meth:`_relay_subscription_messages_stream`.
        Failures raise :class:`UpstreamError` with the truncated error text
        and the parsed ``Retry-After`` hint.

        Args:
            request: The inbound client request.
            body: The parsed inbound body, read only for the stream flag.
            raw: The JSON bytes to post: the inbound bytes unless reasoning was removed.
            url: The upstream Messages endpoint.
            headers: The relayed end-to-end headers.

        Returns:
            The upstream reply.

        Raises:
            UpstreamError: When the upstream answers with a failure status.
        """
        if body.get("stream"):
            return await self._relay_subscription_messages_stream(request, raw, url, headers)
        request_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)
        session = await self._session_for(url)
        async with session.post(url, data=raw, headers=headers, timeout=request_timeout) as resp:
            status = resp.status
            raw_upstream = await resp.read()
            if status >= 400:
                text = raw_upstream.decode("utf-8", errors="replace")
                bounded = _truncate_for_log(text, _SUBSCRIPTION_MAX_ERROR_CHARS)
                raise UpstreamError(
                    status,
                    bounded,
                    retry_after=parse_retry_after_seconds(resp.headers.get("Retry-After")),
                )
            response_headers = {"Content-Type": resp.headers.get("Content-Type", "application/json")}
            request_id = resp.headers.get("request-id")
            if request_id is not None:
                response_headers["request-id"] = request_id
            try:
                parsed = json.loads(raw_upstream)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                self._log_usage(_anthropic_usage_for_attribution(parsed.get("usage")))
                for block in parsed.get("content") or []:
                    signature = block.get("signature") if isinstance(block, dict) else None
                    if isinstance(signature, str) and signature and block.get("type") == "thinking":
                        self._relay_issued_signatures.add(signature)
        return web.Response(body=raw_upstream, status=status, headers=response_headers)

    async def _relay_subscription_messages_stream(
        self, request: web.Request, raw: bytes, url: str, headers: dict[str, str]
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Stream Claude Code's Messages SSE reply back unmodified.

        Upstream bytes are pumped to the client verbatim — no translation,
        no preamble hold, no audit. A failure before the first byte raises
        :class:`UpstreamError` so the handler answers with a JSON error;
        once bytes have reached the client, a failure closes the stream
        rather than retrying (``TEST_SUITE.md`` §11 Q14).

        Args:
            request: The inbound client request.
            raw: The JSON bytes to post: the inbound bytes unless reasoning was removed.
            url: The upstream Messages endpoint.
            headers: The relayed end-to-end headers.

        Returns:
            The prepared SSE stream.

        Raises:
            UpstreamError: When the upstream fails before streaming starts.
        """
        stream_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)
        session = await self._session_for(url)
        async with session.post(url, data=raw, headers=headers, timeout=stream_timeout) as upstream:
            if upstream.status not in (200, 201):
                text = (await upstream.read()).decode("utf-8", errors="replace")
                raise UpstreamError(
                    upstream.status,
                    _truncate_for_log(text, _SUBSCRIPTION_MAX_ERROR_CHARS),
                    retry_after=parse_retry_after_seconds(upstream.headers.get("Retry-After")),
                )
            sr = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    **self._attribution_headers(),
                },
            )
            await sr.prepare(request)
            # A transport-broken stream closed the client's turn without a
            # usable reply: it must not count as a healthy completion.
            stream_failed = False
            # Usage attribution rides along: complete SSE lines are read for
            # their usage counters while the forwarded bytes stay untouched.
            sse_buffer = b""
            stream_usage: dict = {}
            usage_seen = False
            try:
                async for chunk_bytes in upstream.content:
                    await _write_client(sr, chunk_bytes)
                    # A newline-less upstream (faulty path) must not grow the
                    # buffer for the life of the stream: drop the accumulation
                    # immediately on crossing the translators' line cap and
                    # resync at the next line boundary. Only local usage
                    # attribution degrades; forwarded bytes are untouched.
                    sse_buffer += chunk_bytes
                    # Complete lines are read first, so the cap only ever
                    # drops a newline-less remainder (review of #322).
                    while b"\n" in sse_buffer:
                        line, _, sse_buffer = sse_buffer.partition(b"\n")
                        if _anthropic_sse_usage(line, stream_usage):
                            usage_seen = True
                        elif b"signature_delta" in line:
                            signature = _anthropic_sse_signature(line)
                            if signature:
                                self._relay_issued_signatures.add(signature)
                    if len(sse_buffer) > _SSE_MAX_LINE_BYTES:
                        logger.warning("Subscription relay SSE line exceeded the cap; dropping the buffered line")
                        sse_buffer = b""
            except ClientDisconnectedError:
                return sr
            except Exception as exc:
                logger.warning("Subscription relay stream failed mid-response: %s", exc)
                stream_failed = True
            try:
                await sr.write_eof()
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected before relay stream EOF")
        if usage_seen:
            self._log_usage(stream_usage)
        if not stream_failed and self._backends and self._current_backend_idx >= 0:
            self._mark_backend_healthy(self._current_backend_idx)
        return sr

    async def _stream_messages(
        self,
        request: web.Request,
        body: dict,
        translator: MessagesTranslator,
        cc_request: dict,
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Stream an Anthropic Messages response to the client from one upstream request.

        Four upstream shapes share this handler and its retry loop: a custom
        transport (collected, then translated), a Chat Completions stream
        (translated event by event, finish events buffered so an empty reply is
        judged before it is written), a Responses-wire stream (each SSE line
        converted to a Chat Completions chunk first through the per-attempt wire
        converter, KBR-274, then translated exactly like a Chat Completions
        stream), and the native Messages passthrough
        (forwarded verbatim behind a :class:`~kitty.bridge.preamble_hold.PreambleHold`,
        so an empty reply is likewise judged before any byte is written —
        KBR-155). Once a byte has reached the client, failures close the stream
        rather than retry (``TEST_SUITE.md`` §11 Q14).

        The two transport branches sit inside a dispatch loop (KBR-249,
        §5.3 S7 of ``SYSTEM_DESIGN.md``): when a branch's failover selects a
        provider of the other transport class, the loop re-enters the branch
        that provider's class requires, reusing the failover's selection. A
        per-request hop cap of ``(2 * n_backends) + 1`` bounds pathological
        cooldown ping-pong and surfaces a JSON ``502`` when exceeded.

        Args:
            request: The inbound client request.
            body: The client's Messages API request body.
            translator: The translator for the Chat Completions shape.
            cc_request: The request as sent upstream, mutated on failover.

        Returns:
            The prepared SSE stream, or a JSON error response when the request
            failed before any byte was written.
        """
        message_id = f"msg_{uuid.uuid4().hex[:24]}"
        model = cc_request.get("model", body.get("model", ""))
        # The client's own tool declarations are the only ground truth for what
        # shape a returned tool_use should have (issue #33).
        tool_schemas = collect_tool_schemas(body)

        logger.debug("═══ STREAM MESSAGES START ═══ message_id=%s model=%s", message_id, model)

        # Defer StreamResponse preparation until content is ready to stream.
        # If all upstream attempts fail before any content is emitted, we return
        # a plain HTTP error response (with proper status code) instead of a
        # 200-status SSE stream containing only an error event.  This lets
        # Claude Code's compaction handler properly detect API errors.
        sr: web.StreamResponse | None = None
        _last_error_status: int = 502  # default error status for pre-stream failures

        async def _ensure_prepared() -> web.StreamResponse:
            """Lazily prepare the SSE StreamResponse on first content write.

            ``sr`` is assigned only once the headers are actually on the wire,
            so ``sr is not None`` means exactly "the client has received
            something".  Both the grace gate and the finalize gate below read
            it that way.  Preparing writes to the client, so a client that dies
            here is reported as a client disconnect, not an upstream fault.

            Returns:
                The prepared SSE response.

            Raises:
                ClientDisconnectedError: When the client is already gone.
            """
            nonlocal sr
            if sr is None:
                prepared = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        **self._attribution_headers(),
                    },
                )
                try:
                    await prepared.prepare(request)
                except (ConnectionResetError, BrokenPipeError, OSError) as exc:
                    raise ClientDisconnectedError(str(exc) or type(exc).__name__) from exc
                sr = prepared
            return sr

        def _make_error_response(error_data: dict, status: int) -> web.Response:
            """Build a Messages API error response for pre-stream failures."""
            return web.json_response(error_data, status=status)

        def _raise_if_client_gone() -> None:
            """Stop work for a client that has already disconnected.

            While the native preamble hold writes nothing, a failed write can no
            longer reveal a gone client, and aiohttp does not cancel the handler
            (``handler_cancellation`` is off), so the connection is checked on
            each held chunk and before each native upstream attempt.

            Raises:
                ClientDisconnectedError: When the client connection is closed.
            """
            if request.transport is None or request.transport.is_closing():
                raise ClientDisconnectedError("client disconnected while the reply was held")

        last_usage: dict | None = None
        stream_ok = False  # Set True only on clean completion

        # KBR-249 — transport-class dispatch loop. A streaming branch whose
        # failover selects a provider of the other transport class re-dispatches
        # here so the matching branch drives the response. The hop cap bounds
        # pathological cooldown-expiry ping-pong; see the ticket for the seven
        # plain-POST failover sites and the three dispatch signals (completed,
        # re-dispatch, cross-mode fall-through).
        _crossings = 0
        # The bound is generous by construction: each crossing consumes a
        # backend's health (the failover that caused it marked its source
        # unhealthy), so a healthy other-class peer is the precondition for
        # the next hop. `2 * n_backends` covers both directions with margin;
        # the `+1` absorbs the initial-entry leg, which is not a crossing.
        # In a healthy pool the test's plain → custom hop is the only
        # crossing, so this cap never fires in normal operation — it is
        # defence in depth against pathological cooldown-expiry ping-pong
        # (§5.3 S7 of `SYSTEM_DESIGN.md`).
        _max_crossings = (2 * (len(self._backends) if self._backends else 1)) + 1

        while True:

            # Custom-transport providers (e.g. openai_subscription) return
            # Responses API SSE.  We must collect the raw stream, parse it into
            # a Chat Completions response, translate to Messages API format, and
            # emit proper SSE events to the client.
            if self._active_provider.use_custom_transport:
                cc_request["_resolved_key"] = self._active_key
                cc_request["_provider_config"] = self._active_provider_config
                self._log_backend_selection()

                n_backends = len(self._backends) if self._backends else 1
                # KBR-297: widen the attempt loop exactly as the
                # `/v1/chat/completions` (KBR-287) and `/v1/responses` +
                # `/v1/gemini` (KBR-293) twins did: this branch's transport
                # errors ladder within `n_backends` via the exception path,
                # so its "original" budget is the failover walk and only the
                # empty ladder extends it.
                max_attempts = n_backends + len(_EMPTY_FINAL_DELAYS)
                for attempt in range(max_attempts):
                    # Final-delay prologue mirrors the KBR-287/293 twins'
                    # (grep anchor: "Empty upstream response on custom
                    # transport: final retry in"): attempts past the
                    # original `n_backends` walk sleep the route's
                    # empty-ladder tail before their upstream call.
                    if attempt >= n_backends:
                        delay = _EMPTY_FINAL_DELAYS[attempt - n_backends]
                        logger.warning(
                            "Empty upstream response on custom transport: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    raw_chunks: list[bytes] = []

                    async def _collect(chunk: bytes, _raw_chunks: list[bytes] = raw_chunks) -> None:
                        _raw_chunks.append(chunk)

                    try:
                        await self._active_provider.stream_request(cc_request, _collect)
                    except Exception as exc:
                        logger.warning("Custom-transport stream failed: %s", exc)
                        BridgeServer._log_custom_transport_failure_body(exc)
                        # In balancing mode: mark unhealthy and failover
                        if self._backends and self._current_backend_idx >= 0:
                            kind = self._provider_error_failure_kind(exc)
                            self._mark_backend_unhealthy(
                                self._current_backend_idx,
                                failure_kind=kind,
                                # Same hint as the three sibling routes' custom
                                # arms: a rate-limited member recovers on the
                                # provider's own schedule, not the default.
                                cooldown=self._retry_after_from_exc(exc),
                            )
                            if self._any_healthy_backend(require_streaming=True) and attempt < n_backends - 1:
                                try:
                                    self._select_backend(require_streaming=True)
                                except AllBackendsUnhealthyError as all_unhealthy:
                                    logger.warning(
                                        "All streaming backends unhealthy (fast-fail), retry_after=%ds",
                                        all_unhealthy.retry_after,
                                    )
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request["_resolved_key"] = self._active_key
                                cc_request["_provider_config"] = self._active_provider_config
                                logger.info(
                                    "Custom-transport failover: attempt %d/%d (%s), switching backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                continue
                            # No custom-transport backend healthy — try cross-mode failover to standard backend
                            if self._any_healthy_backend() and attempt < n_backends - 1:
                                try:
                                    self._select_backend()
                                except AllBackendsUnhealthyError:
                                    logger.warning("Cross-mode failover: all backends unhealthy")
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                cc_request.pop("_original_body", None)
                                logger.info(
                                    "Cross-mode failover: attempt %d/%d (%s), switching to standard backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                break
                        # All backends exhausted or single-backend mode — surface error
                        error_msg = self._custom_transport_error_message(exc)
                        error_status, error_type = self._map_provider_error(exc)
                        error_data = {"type": "error", "error": {"type": error_type, "message": error_msg}}
                        if sr is None:
                            # §16 last resort: the custom-transport walk is
                            # exhausted and nothing has reached the client.
                            # The relay's own envelope wins when the crossing
                            # fails (§16, review 2026-10-29); a request-shaped
                            # failure is barred (review round 4).
                            try:
                                relay_response = (
                                    None
                                    if self._crossing_barred(_surfaced_status(exc))
                                    else await self._relay_last_resort(request, body)
                                )
                            except Exception as relay_exc:
                                envelope = self._relay_failure_envelope(relay_exc)
                                if envelope is None:
                                    raise
                                return envelope
                            if relay_response is not None:
                                return relay_response
                            return _make_error_response(error_data, status=error_status)
                        try:
                            await sr.write(messages_format_error(error_data).encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before error event")
                        break
                    else:
                        # Success — parse and emit SSE events
                        raw_bytes = b"".join(raw_chunks)
                        logger.debug(
                            "Custom-transport collected %d chunks, %d bytes raw SSE",
                            len(raw_chunks),
                            len(raw_bytes),
                        )

                        if hasattr(self._active_provider, "parse_stream_to_cc_response"):
                            cc_response = self._active_provider.parse_stream_to_cc_response(raw_bytes)
                        else:
                            from kitty.providers.openai_subscription import OpenAISubscriptionAdapter

                            cc_response = OpenAISubscriptionAdapter._parse_sse_to_response(raw_bytes)
                        logger.debug(
                            "Parsed CC response: %s",
                            json.dumps(cc_response, ensure_ascii=False)[:2000],
                        )
                        # KBR-297: judge-first. The branch parses the whole
                        # upstream response before any write, so — exactly as
                        # the `/v1/chat/completions` (KBR-287) and
                        # `/v1/responses` + `/v1/gemini` (KBR-293) twins
                        # record — a single up-front verdict produces the
                        # plain-POST ladder's wire behaviour. The judge is
                        # the whole-response twin `_is_empty_cc_response`
                        # (KBR-285 lockstep): this branch is atomic
                        # parse-then-emit, so no chunk synthesis is needed —
                        # the twins synthesise chunk lists only because
                        # their route's wire is chunks. Pre-fix a
                        # judged-empty completion reached
                        # `translate_response`, whose defensive fallback
                        # fabricated the empty-assistant text and billed it
                        # as usage; now the attempt is discarded
                        # pre-emission and the ladder walks.
                        carries = not self._is_empty_cc_response(cc_response)
                        if not carries:
                            # Empty attempt: ladder. Mirrors the KBR-287/293
                            # twins' empty arm — one class-agnostic
                            # `_select_backend()`; if it lands custom, stay
                            # in this branch and re-attempt; if plain, fall
                            # through to the standard streaming path below.
                            # Pool-less mode takes the exponential backoff
                            # retry; exhaustion emits the route's own D4
                            # terminal — the bare-JSON `empty_no_finish`
                            # shape, not the SSE siblings' in-stream error
                            # event, because this route defers
                            # `sr.prepare()` and answers pre-stream failures
                            # with a JSON error (§5.3 S8). Empties never
                            # mark a backend unhealthy (KBR-287 parity), and
                            # the custom → plain crossing stays uncapped
                            # like the exception path's — termination is
                            # bounded by the capped reverse direction.
                            if self._backends and self._current_backend_idx >= 0:
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    if self._active_provider.use_custom_transport:
                                        # Stay custom: refresh the custom
                                        # keys so the next attempt's
                                        # stream_request finds them.
                                        cc_request["_resolved_key"] = self._active_key
                                        cc_request["_provider_config"] = self._active_provider_config
                                        logger.info(
                                            "Messages stream empty response on custom transport: "
                                            "re-selecting custom backend, attempt %d/%d",
                                            attempt + 1,
                                            max_attempts,
                                        )
                                        continue
                                    # Cross to plain: the dispatch-loop
                                    # tail's fall-through routes the plain
                                    # provider into the standard streaming
                                    # path.
                                    cc_request.pop("_resolved_key", None)
                                    cc_request.pop("_provider_config", None)
                                    cc_request.pop("_original_body", None)
                                    logger.info(
                                        "Messages stream empty response: crossing custom → plain, "
                                        "attempt %d/%d",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    break
                            elif attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.warning(
                                    "Messages stream empty response on custom transport: "
                                    "retrying in %.1fs (%d/%d)",
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue
                            logger.warning(
                                "Messages stream empty response after %d attempts on custom transport, "
                                "responding with the empty-response terminal",
                                max_attempts,
                            )
                            # D4 exhaustion terminal, uniform with the
                            # plain-POST twin's `empty_no_finish` branch:
                            # the judge guarantees nothing was emitted, so
                            # `sr is None` and the bare-JSON response is
                            # legal (§5.3 S8). The walk is exhausted and
                            # nothing reached the client, so the subscription
                            # relay is offered first (§16, review 2026-10-29).
                            # The relay's own envelope wins when the crossing
                            # fails (review round 4).
                            try:
                                relay_response = await self._relay_last_resort(request, body)
                            except Exception as relay_exc:
                                envelope = self._relay_failure_envelope(relay_exc)
                                if envelope is None:
                                    raise
                                return envelope
                            if relay_response is not None:
                                return relay_response
                            return _make_error_response(
                                {
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                        "reason": "empty_response",
                                    },
                                },
                                status=502,
                            )
                        result = translator.translate_response(cc_response, context=self._empty_response_context())
                        logger.debug(
                            "Translated Messages API result: %s",
                            json.dumps(result, ensure_ascii=False)[:2000],
                        )
                        # The custom transport builds its blocks here rather than
                        # streaming them, so it is audited from the finished result
                        # instead of at the write boundary (issue #33).
                        self._audit_response_tool_use(result, tool_schemas)

                        msg_id = result.get("id", message_id)
                        model = result.get("model", "")
                        usage = result.get("usage", {})

                        # Emit Messages API SSE events — client may disconnect mid-stream
                        try:
                            s = await _ensure_prepared()
                            await s.write(
                                format_message_start_event(
                                    {
                                        "id": msg_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [],
                                        "model": model,
                                        "stop_reason": None,
                                        "stop_sequence": None,
                                        "usage": usage,
                                    }
                                ).encode()
                            )

                            for idx, block in enumerate(result.get("content", [])):
                                btype = block.get("type")
                                if btype == "thinking":
                                    await s.write(
                                        format_content_block_start_event(
                                            idx,
                                            {"type": "thinking", "thinking": ""},
                                            ).encode()
                                    )
                                    await s.write(
                                        format_content_block_delta_event(
                                            idx, {"type": "thinking_delta", "thinking": block.get("thinking", "")}
                                        ).encode()
                                    )
                                    await s.write(format_content_block_stop_event(idx).encode())
                                elif btype == "text":
                                    await s.write(
                                        format_content_block_start_event(idx, {"type": "text", "text": ""}).encode()
                                    )
                                    await s.write(
                                        format_content_block_delta_event(
                                            idx, {"type": "text_delta", "text": block.get("text", "")}
                                        ).encode()
                                    )
                                    await s.write(format_content_block_stop_event(idx).encode())
                                elif btype == "tool_use":
                                    partial = json.dumps(block.get("input", {}), ensure_ascii=False)
                                    await s.write(
                                        format_content_block_start_event(
                                            idx,
                                            {
                                                "type": "tool_use",
                                                "id": block.get("id", ""),
                                                "name": block.get("name", ""),
                                                "input": {},
                                            },
                                        ).encode()
                                    )
                                    await s.write(
                                        format_content_block_delta_event(
                                            idx, {"type": "input_json_delta", "partial_json": partial}
                                        ).encode()
                                    )
                                    await s.write(format_content_block_stop_event(idx).encode())

                            stop_reason = result.get("stop_reason", "end_turn")
                            await s.write(
                                format_message_delta_event(
                                    {"stop_reason": stop_reason, "stop_sequence": None},
                                    {}
                                    ).encode()
                            )
                            await s.write(format_message_stop_event().encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected during custom-transport emit for %s", message_id)
                        self._log_usage(cc_response.get("usage"))
                        break

                cc_request.pop("_resolved_key", None)
                cc_request.pop("_provider_config", None)
                # If cross-mode failover switched to a non-custom-transport provider,
                # drop into the standard streaming path below. Inside the dispatch
                # loop (KBR-249) this is a `continue`, not fall-through.
                if not self._active_provider.use_custom_transport:
                    logger.info(
                        "Cross-mode failover: entering standard streaming path with %s",
                        type(self._active_provider).__name__,
                    )
                    continue
                else:
                    # Defensive. Reaching this needs the loop to exit after a
                    # transport failure but before any bytes are written, which
                    # every constructed scenario short-circuits into the 503
                    # all-backends-unhealthy response first. Kept because the
                    # alternative -- returning None -- makes aiohttp raise
                    # "handler should return a response" and the caller sees an
                    # opaque 500 with no diagnosis. Not covered by a test.
                    if sr is None:
                        return _make_error_response(
                            {
                                "type": "error",
                                "error": {"type": "api_error", "message": "Upstream returned an empty stream"},
                            },
                            status=_last_error_status,
                        )
                    try:
                        await sr.write_eof()
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        logger.debug("Client disconnected before stream EOF")
                    return sr

            # Per-iteration flags for the dispatch loop (KBR-249). Each is
            # set inside the plain-POST retry loop when a failover selects a
            # provider whose transport class differs from this branch's;
            # routing after the try/except reads them and continues / breaks.
            _cross_mode_to_custom = False
            _cross_cap_hit = False

            try:
                url = self._build_upstream_url(cc_request)
                headers = self._build_upstream_headers(cc_request)
                upstream_body = self._upstream_body_for(cc_request)
                logger.debug("Upstream POST → %s", BridgeServer._debug_url(url))

                stream_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)

                # Retry loop for retryable upstream errors with backend failover
                n_backends = len(self._backends) if self._backends else 1
                _original_max_attempts = (_MAX_RETRIES + 1) * n_backends
                max_attempts = _original_max_attempts + len(_EMPTY_FINAL_DELAYS)
                transport_grace = TransportGrace()
                # The body last stripped, and how often. Once a body is stripped the #32 repair must not
                # re-add an unsigned carrier the API would reject again: the two would take turns.
                strip_body: dict | None = None
                strip_count = 0
                # Strips given back to the attempt budget; capped so failovers cannot extend it forever.
                strip_retries = 0
                # KBR-256: compact-and-retry budget — one recovery per attempt ordinal,
                # at most n_backends per request (parity with the non-streaming ladder,
                # where each backend gets one inline recovery). `last_recovery_attempt`
                # blocks a second recovery on the compacted re-POST's own attempt: a
                # second 413 there is the standard mark-unhealthy arm's input, not
                # another recovery.
                recovery_retries = 0
                last_recovery_attempt: int | None = None
                # A grace retry re-sends to the *same* backend after a connection
                # blip, so it must not spend a failover attempt or pull the
                # empty-response schedule forward — the loop is extended by the most
                # grace can use, and `attempt` counts only real backend attempts.
                for raw_attempt in range(
                    max_attempts + len(_TRANSPORT_GRACE_DELAYS) + _MAX_THINKING_STRIPS + n_backends
                ):
                    # A thinking strip re-sends the bridge's own repaired history, like a grace retry,
                    # so it gets its attempt back rather than pulling the empty-response schedule forward.
                    attempt = raw_attempt - transport_grace.retries - strip_retries - recovery_retries
                    # The extra iterations exist only to give grace retries back.
                    # Without this the loop could run past the last real attempt —
                    # a `continue` that does not check `attempt` (the tool_use
                    # format fallback) would then index off the end of
                    # _EMPTY_FINAL_DELAYS. Ending here keeps the pre-grace
                    # invariant: at most `max_attempts` real attempts.
                    if attempt >= max_attempts:
                        break
                    if attempt >= _original_max_attempts:
                        delay = _EMPTY_FINAL_DELAYS[attempt - _original_max_attempts]
                        logger.warning(
                            "Empty upstream response: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    try:
                        # Until release a Messages-wire attempt writes nothing, so no failed write can reveal a
                        # gone client — on the first attempt or a retry; check before paying for one.
                        if sr is None and self._serves_messages_wire(cc_request):
                            _raise_if_client_gone()
                        session = await self._session_for(url)
                        async with session.post(
                            url,
                            json=upstream_body,
                            headers=headers,
                            timeout=stream_timeout,
                        ) as upstream:
                            logger.debug("Upstream response status: %d", upstream.status)

                            if upstream.status not in (200, 201):
                                error_body = await upstream.text()

                                # Cloudflare challenge before output: fail over if a healthy backend remains.
                                if self._is_cloudflare_block(upstream.status, error_body):
                                    _log_cloudflare_block(upstream.status, error_body)
                                    if self._backends and self._current_backend_idx >= 0:
                                        self._mark_backend_unhealthy(
                                            self._current_backend_idx, failure_kind="cloudflare"
                                            )
                                        if self._any_healthy_backend() and attempt < max_attempts - 1:
                                            self._select_backend()
                                            self._normalize_model(cc_request)
                                            self._active_provider.normalize_request(cc_request)
                                            # KBR-249: cross-class failover — this branch cannot drive a
                                            # custom-transport provider via session.post(...). Re-dispatch into
                                            # the custom-transport branch with the failover-selected provider
                                            # as its initial selection (no further _select_backend call); reset
                                            # the translator so its incremental state from the failed attempt
                                            # does not leak into the re-entry.
                                            if self._active_provider.use_custom_transport:
                                                if _crossings >= _max_crossings:
                                                    logger.warning(
                                                        "Re-dispatch cap reached (%d crossings, cap %d); "
                                                        "not crossing plain → custom for %s",
                                                    _crossings, _max_crossings, message_id,
                                                        )
                                                    _cross_cap_hit = True
                                                    break
                                                _crossings += 1
                                                translator.reset()
                                                logger.info(
                                                    "Re-dispatching plain → custom after transport-class "
                                                    "failover (attempt %d, %d crossings)",
                                                    attempt + 1, _crossings,
                                                )
                                                _cross_mode_to_custom = True
                                                break
                                            url = self._build_upstream_url(cc_request)
                                            headers = self._build_upstream_headers(cc_request)
                                            upstream_body = self._upstream_body_for(cc_request)
                                            logger.info(
                                                "Messages stream Cloudflare failover: attempt %d/%d, switching backend",
                                                attempt + 1,
                                                max_attempts,
                                            )
                                            continue
                                    error_msg = self._translate_upstream_error(upstream.status, error_body)
                                    error_data = {"type": "error", "error": {"type": "api_error", "message": error_msg}}
                                    if sr is None:
                                        _last_error_status = upstream.status
                                        return _make_error_response(error_data, status=upstream.status)
                                    await _write_client(sr, messages_format_error(error_data).encode())
                                    break

                                # Ahead of M9: this error's "expected" list names `tool_use`, so M9
                                # would match it, and its rebuild restores the same block (section 18).
                                if self._recover_unsupported_redacted_thinking(
                                    upstream.status, error_body, upstream_body
                                ):
                                    strip_retries = min(strip_retries + 1, _MAX_THINKING_STRIPS)
                                    continue

                                # Native-passthrough tool_use format mismatch — convert
                                # to CC and retry the same backend.
                                if (
                                    _is_tool_use_format_error(upstream.status, error_body)
                                    and cc_request.get("_native_messages_request")
                                    and _has_tool_use_blocks(body)
                                ):
                                    logger.warning(
                                        "tool_use format mismatch (status %d) — converting to CC "
                                        "and retrying same backend",
                                        upstream.status,
                                    )
                                    cc_request = _convert_native_to_cc_format(body)
                                    cc_request["_native_messages_request"] = False
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._upstream_body_for(cc_request)
                                    continue

                                # A signature the API will not verify is the bridge's history, not a sick
                                # backend: strip the broken thinking and retry the same backend (KBR-238).
                                # Strips are counted per serialized body, so a failover's rebuilt body starts over.
                                strips_done = strip_count if strip_body is upstream_body else 0
                                if (
                                    attempt < max_attempts - 1
                                    and _is_thinking_signature_error(upstream.status, error_body)
                                    and _recover_rejected_thinking(upstream_body, error_body, strips_done)
                                ):
                                    strip_body, strip_count = upstream_body, strips_done + 1
                                    strip_retries = min(strip_retries + 1, _MAX_THINKING_STRIPS)
                                    self._record_thinking_stripped()
                                    logger.warning(
                                        "Backend rejected a thinking signature (status %d) — stripped thinking "
                                        "and retrying the same backend (strip %d, attempt %d/%d)",
                                        upstream.status,
                                        strip_count,
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue

                                # Transcript the bridge malformed, not a sick backend
                                # (issue #32): repair and retry the same backend.
                                # A False repair means nothing changed, so retrying
                                # would re-send identical bytes — fall through.
                                #
                                # KBR-137: the repair writes a carrier only for
                                # MESSAGES and CHAT_COMPLETIONS bodies.  A Responses
                                # or OTHER backend has no carrier semantics for this
                                # function, so the branch is skipped entirely: a
                                # flag added to ``_thinking_repair_backends`` there
                                # would never produce a repair on a later turn, and
                                # the retry would re-send identical bytes.
                                wire_shape_for_repair = self._active_provider.upstream_wire_shape_for_model(
                                    _route_model(cc_request)
                                )
                                if (
                                    wire_shape_for_repair in (WireShape.MESSAGES, WireShape.CHAT_COMPLETIONS)
                                    and not (strip_body is upstream_body and strip_count)
                                    and attempt < max_attempts - 1
                                    and _is_thinking_roundtrip_error(upstream.status, error_body)
                                    and _repair_thinking_roundtrip(
                                        upstream_body,
                                        wire_shape=wire_shape_for_repair,
                                    )
                                ):
                                    self._thinking_repair_backends.add(self._current_backend_idx)
                                    logger.warning(
                                        "Backend rejected the transcript's thinking round-trip (status %d) "
                                        "— repaired and retrying the same backend (attempt %d/%d)",
                                        upstream.status,
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue

                                # KBR-256: an oversized 413 on a pre-byte streaming attempt
                                # recovers exactly like the non-streaming M6 path — compact
                                # tighter and retry the same backend. Streaming previously
                                # fell through to the mark-unhealthy + failover arm, cooling
                                # down a healthy backend for a conversation that is too big
                                # and never attempting the recovery the M6 row documents.
                                # The pre-byte gate (`sr is None`) is defensive: the
                                # status branch reads no body content, so a 413 is
                                # structurally pre-emission today — but a future code path
                                # that delivered a status 413 after emission must not
                                # recover, because the recovery cannot take written bytes
                                # back (Q14(a)). Position of this block is itself part of
                                # the contract: before the mark-unhealthy arm, alongside the
                                # other same-backend repairs.
                                if (
                                    attempt < max_attempts - 1
                                    and sr is None
                                    and upstream.status in (400, 413)
                                    and recovery_retries < n_backends
                                    and last_recovery_attempt != attempt
                                    and BridgeServer._is_context_too_large_error(upstream.status, error_body)
                                    and self._is_oversized_request(cc_request)
                                ):
                                    logger.info(
                                        "Messages stream attempt %d/%d reported context-too-large; "
                                        "compacting tighter (factor=0.5) and retrying same backend "
                                        "(no failover, no mark-unhealthy)",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    try:
                                        self._compact_with_tighter_budget(cc_request, factor=0.5)
                                    except CompactionFailedError:
                                        # KBR-5 parity: cannot shrink further for THIS
                                        # backend's budget. Fail over without marking — no
                                        # second upstream request was made against the
                                        # compacted body, so there is no evidence against
                                        # this backend, and the pool's minimum context means
                                        # a larger-context sibling may still accept it.
                                        logger.info(
                                            "Messages stream attempt %d/%d: conversation cannot be "
                                            "compacted further; failing over without marking the "
                                            "backend unhealthy",
                                            attempt + 1,
                                            max_attempts,
                                        )
                                        recovery_retries = min(recovery_retries + 1, n_backends)
                                        if (
                                            self._backends
                                            and self._current_backend_idx >= 0
                                            and self._any_healthy_backend()
                                        ):
                                            self._select_backend()
                                            self._normalize_model(cc_request)
                                            self._active_provider.normalize_request(cc_request)
                                            # KBR-249: cross-class failover — same contract as
                                            # the generic arm below; the 413 is pre-body-read,
                                            # so the translator's seq state is untouched and
                                            # only the crossing itself needs the reset.
                                            if self._active_provider.use_custom_transport:
                                                if _crossings >= _max_crossings:
                                                    logger.warning(
                                                        "Re-dispatch cap reached (%d crossings, cap %d); "
                                                        "not crossing plain → custom for %s",
                                                        _crossings,
                                                        _max_crossings,
                                                        message_id,
                                                    )
                                                    _cross_cap_hit = True
                                                    break
                                                _crossings += 1
                                                translator.reset()
                                                logger.info(
                                                    "Re-dispatching plain → custom after transport-class "
                                                    "failover (attempt %d, %d crossings)",
                                                    attempt + 1,
                                                    _crossings,
                                                )
                                                _cross_mode_to_custom = True
                                                break
                                            url = self._build_upstream_url(cc_request)
                                            headers = self._build_upstream_headers(cc_request)
                                            upstream_body = self._upstream_body_for(cc_request)
                                            continue
                                        # Nowhere to fail over to — surface the upstream error
                                        # directly. The mark-unhealthy arm below must not run:
                                        # the 413 is the conversation's fault, not the
                                        # backend's (the non-streaming fallback never marks).
                                        logger.error("Upstream error %d: %s", upstream.status, error_body)
                                        error_msg = self._translate_upstream_error(upstream.status, error_body)
                                        error_data = {
                                            "type": "error",
                                            "error": {"type": "api_error", "message": error_msg},
                                        }
                                        if sr is None:
                                            _last_error_status = upstream.status
                                            return _make_error_response(error_data, status=upstream.status)
                                        await _write_client(sr, messages_format_error(error_data).encode())
                                        break
                                    else:
                                        # Compaction succeeded — re-POST the same backend with
                                        # the compacted body. The counter gives the attempt
                                        # back (thinking-strip shape), so this re-POST does not
                                        # consume the failover budget or pull the empty-response
                                        # schedule forward. If the re-POST 413s again, the
                                        # `last_recovery_attempt` guard above routes it to the
                                        # standard mark-unhealthy arm (second-413 parity with
                                        # the non-streaming path).
                                        recovery_retries = min(recovery_retries + 1, n_backends)
                                        last_recovery_attempt = attempt
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._upstream_body_for(cc_request)
                                        continue

                                retryable = self._should_retry_stream(upstream.status, error_body)
                                # In balancing mode: mark unhealthy and try next backend for ANY error —
                                # except a signature rejection recovery could not fix: that history fails
                                # on every member alike, so it surfaces without cooling a backend (M17).
                                if (
                                    self._backends
                                    and self._current_backend_idx >= 0
                                    and not _is_thinking_signature_error(upstream.status, error_body)
                                ):
                                    kind = (
                                        "auth"
                                        if upstream.status in _AUTH_FAILURE_STATUSES
                                        else ("rate_limit" if upstream.status == 429 else "hard")
                                    )
                                    # §6.1: a rate-limited member parks for the
                                    # provider's own retry hint when it sends one —
                                    # the same treatment _mark_subscription_unhealthy
                                    # gives the relay path.
                                    hint = (
                                        parse_retry_after_seconds(upstream.headers.get("Retry-After"))
                                        if kind == "rate_limit"
                                        else None
                                    )
                                    if hint is not None:
                                        logger.debug(
                                            "Backend %s sent Retry-After: %ds — parking for the hint",
                                            self._backends[self._current_backend_idx][2].name,
                                            hint,
                                        )
                                        self._mark_backend_unhealthy(
                                            self._current_backend_idx, failure_kind=kind, cooldown=hint
                                        )
                                    else:
                                        self._mark_backend_unhealthy(self._current_backend_idx, failure_kind=kind)
                                    if self._any_healthy_backend() and attempt < max_attempts - 1:
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249: cross-class failover — this branch cannot drive a
                                        # custom-transport provider via session.post(...). Re-dispatch into
                                        # the custom-transport branch with the failover-selected provider
                                        # as its initial selection (no further _select_backend call); reset
                                        # the translator so its incremental state from the failed attempt
                                        # does not leak into the re-entry.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom for %s",
                                                _crossings, _max_crossings, message_id,
                                                    )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            translator.reset()
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._upstream_body_for(cc_request)
                                        logger.info(
                                            "Messages stream failover: attempt %d/%d (status %d), switching backend",
                                            attempt + 1,
                                            max_attempts,
                                            upstream.status,
                                        )
                                        continue
                                    # No healthy backends left — fall through to surface error
                                elif retryable and attempt < max_attempts - 1:
                                    delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                    await asyncio.sleep(delay)
                                    continue

                                # All backends exhausted or non-balancing mode — surface error to agent
                                logger.error("Upstream error %d: %s", upstream.status, error_body)
                                # §16 last resort: the walk is exhausted and nothing
                                # has reached the client (sr is None is the
                                # pre-emission invariant); cross into the raw relay.
                                if sr is None:
                                    # The relay's own envelope wins when the
                                    # crossing fails (§16) — a stall must not
                                    # leak into the dispatch-loop's catch-all,
                                    # which mangles it (review 2026-10-29). A
                                    # request-shaped failure is barred
                                    # (review round 4).
                                    try:
                                        relay_response = (
                                            None
                                            if self._crossing_barred(upstream.status)
                                            else await self._relay_last_resort(request, body)
                                        )
                                    except Exception as relay_exc:
                                        envelope = self._relay_failure_envelope(relay_exc)
                                        if envelope is None:
                                            raise
                                        return envelope
                                    if relay_response is not None:
                                        return relay_response
                                error_msg = self._translate_upstream_error(upstream.status, error_body)
                                error_data = {"type": "error", "error": {"type": "api_error", "message": error_msg}}
                                if sr is None:
                                    _last_error_status = upstream.status
                                    return _make_error_response(error_data, status=upstream.status)
                                await _write_client(sr, messages_format_error(error_data).encode())
                                break

                            # Success path — stream the response
                            if self._serves_messages_wire(cc_request):
                                # Messages wire, native or translated (KBR-227): forward raw
                                # SSE bytes to client, withholding the leading events until
                                # content arrives (KBR-155, §11 Q14(b)) so an empty reply is
                                # judged before any byte is written and can still be retried.
                                # The auditor reads the bytes written, so the forwarded
                                # tool_use inputs are recoverable from our own log
                                # (issue #33); it never alters what is written.
                                auditor = ToolUseAuditor(
                                    tool_schemas,
                                    backend=self._backend_label(),
                                    on_anomaly=self._record_malformed_tool_use,
                                )
                                hold = PreambleHold()
                                # Issue #316: the usage blocks ride on the forwarded
                                # message_start/message_delta events. Read them from the
                                # released bytes only, so a discarded empty attempt bills
                                # nothing; the bytes written are unchanged.
                                usage_reader = _AnthropicSseUsageReader()
                                try:
                                    async for chunk_bytes in upstream.content:
                                        released = hold.feed(chunk_bytes)
                                        if released:
                                            s = await _ensure_prepared()
                                            await _write_client(s, released)
                                            auditor.feed(released)
                                            usage_reader.feed(released)
                                        elif sr is None:
                                            # An abandoned request must not keep a thinking phase billing.
                                            _raise_if_client_gone()
                                        if hold.error_seen and hold.error_event_complete:
                                            # D2 as amended by KBR-241: an upstream error event is the
                                            # provider's terminal word, so the attempt is judged on it
                                            # now rather than read out — but only once the event's own
                                            # lines have all arrived, or a chunk boundary between the
                                            # name line and its data line would truncate the payload.
                                            # Leaving the ``async with`` releases the response and the
                                            # connector closes the unconsumed body; the upstream may
                                            # see a reset on its next write.
                                            break
                                    else:
                                        # The body ended: read a final line it left unterminated.
                                        usage_reader.flush()
                                finally:
                                    # Bytes may already have reached the client even if
                                    # the iteration raised, so the partial tool_use is
                                    # still worth reporting.
                                    auditor.finish()
                                if hold.released:
                                    # Count the turn in /stats as the translated branch does; a
                                    # discarded empty attempt is not a completion (KBR-227).
                                    # The counters are the upstream's own (issue #316).
                                    self._log_usage(usage_reader.usage)
                                    stream_ok = True
                                    break

                                # This attempt wrote nothing, so its discarded bytes exist only here.
                                usable_payload = _usable_upstream_error_payload(hold)
                                if usable_payload is not None:
                                    err_type = usable_payload["error"].get("type")
                                    # The error is on record even when its payload carries no
                                    # name: the log marker must not vanish with it.
                                    held_error_type = err_type if isinstance(err_type, str) else "unknown"
                                elif hold.error_seen:
                                    held_error_type = "unusable"
                                else:
                                    held_error_type = None
                                error_note = f", upstream_error={held_error_type}" if held_error_type else ""
                                logger.warning(
                                    "Native Messages stream ended with no content for %s (%d bytes held, "
                                    "stop_reason=%s%s)",
                                    message_id,
                                    hold.held_size,
                                    hold.stop_reason,
                                    error_note,
                                )
                                logger.debug("Discarded native reply head: %r", hold.head(_MAX_LOGGED_HELD_BYTES))

                                # An earlier attempt already wrote (the KBR-183 failover), so a JSON
                                # error cannot follow: per Q14(a) the open stream ends in an error event.
                                if sr is not None:
                                    # Guarded-dead post-KBR-183, and post-KBR-236 again (that fix
                                    # removed the translated empty-response retry, the last route
                                    # that could hand an open stream here); kept because a future
                                    # route that reached it must not fall through to the
                                    # pre-emission ladder, which would retry with sr open — the
                                    # exact hazard. If it ever runs, the terminal error is
                                    # the provider's own when this attempt carried a usable one, and
                                    # kitty's error wording otherwise — never the empty-reply message,
                                    # which would misreport an errored attempt as an empty one.
                                    if usable_payload is not None:
                                        terminal_error = usable_payload
                                    elif hold.error_seen:
                                        terminal_error = {
                                            "type": "error",
                                            "error": {
                                                "type": "api_error",
                                                "message": _NATIVE_UPSTREAM_ERROR_MESSAGE,
                                            },
                                        }
                                    else:
                                        terminal_error = {
                                            "type": "error",
                                            "error": {
                                                "type": "api_error",
                                                "message": _EMPTY_RESPONSE_AFTER_EMISSION_MESSAGE,
                                            },
                                        }
                                    await _write_client(sr, messages_format_error(terminal_error).encode())
                                    break

                                # D3: a truncation before any content is not improved by a retry.
                                if hold.stop_reason in _NATIVE_TRUNCATING_STOP_REASONS:
                                    return _make_error_response(_d3_truncation_error_body(hold.stop_reason), status=400)

                                # KBR-99 (S13): quarantine parity with the CC-wire path.
                                # When this attempt's upstream sent the pre-content
                                # error event the hold judged, the backend carries the
                                # same stream-error cooldown an in-stream error charges
                                # on the Chat Completions wire (first charge 30 s,
                                # escalating) — KBR-241's D2 amendment kept the health
                                # model different deliberately, and the owner closed the
                                # difference: without it a persistently-erroring backend
                                # kept drawing ~1/n of the attempts on a balancing pool.
                                # The recognition rule and the exhaustion payload from
                                # the D2 amendment are untouched.
                                if hold.error_seen and self._backends and (
                                    self._current_backend_idx >= 0
                                ):
                                    self._mark_backend_unhealthy(
                                        self._current_backend_idx,
                                        cooldown=self._get_stream_error_cooldown(
                                            self._current_backend_idx
                                        ),
                                    )

                                # Empty reply, nothing written: the translated path's
                                # empty-response ladder, including its balancing quirk of
                                # retrying only inside the final delays once no backend
                                # is healthy.
                                retry = attempt < max_attempts - 1
                                balancing = bool(self._backends) and self._current_backend_idx >= 0
                                if retry and balancing and not self._any_healthy_backend():
                                    final_idx = attempt - _original_max_attempts
                                    retry = 0 <= final_idx < len(_EMPTY_FINAL_DELAYS)
                                    if retry:
                                        await asyncio.sleep(_EMPTY_FINAL_DELAYS[final_idx])
                                if retry:
                                    if balancing:
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249: cross-class failover — this branch cannot drive a
                                        # custom-transport provider via session.post(...). Re-dispatch into
                                        # the custom-transport branch with the failover-selected provider
                                        # as its initial selection (no further _select_backend call); reset
                                        # the translator so its incremental state from the failed attempt
                                        # does not leak into the re-entry.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom for %s",
                                                _crossings, _max_crossings, message_id,
                                                    )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            translator.reset()
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._upstream_body_for(cc_request)
                                    else:
                                        await asyncio.sleep(_BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1))))
                                    logger.warning(
                                        "Native Messages stream empty response: retrying (%d/%d)",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                logger.warning("Native Messages stream empty response after %d attempts", attempt + 1)
                                # D4, plus KBR-241's error variant: whenever an upstream error was
                                # seen the reason marker says so — the ladder did not watch an empty
                                # reply. The provider's payload is what the client is written against
                                # (D2's rationale at exhaustion), so a usable one is re-embedded with
                                # only the marker added; a malformed one cannot be delivered, and the
                                # body falls back to kitty's own upstream-error wording (Q9), never to
                                # the empty-reply message that would misreport what happened.
                                # Pre-emission walk exhaustion: the subscription relay is offered
                                # before the terminal (§16, review 2026-10-29). The relay's own
                                # envelope wins when the crossing fails (review round 4).
                                try:
                                    relay_response = await self._relay_last_resort(request, body)
                                except Exception as relay_exc:
                                    envelope = self._relay_failure_envelope(relay_exc)
                                    if envelope is None:
                                        raise
                                    return envelope
                                if relay_response is not None:
                                    return relay_response
                                if usable_payload is not None:
                                    exhaustion_error = {
                                        **usable_payload,
                                        "error": {**usable_payload["error"], "reason": "upstream_error"},
                                    }
                                elif hold.error_seen:
                                    exhaustion_error = {
                                        "type": "error",
                                        "error": {
                                            "type": "api_error",
                                            "message": _NATIVE_UPSTREAM_ERROR_MESSAGE,
                                            "reason": "upstream_error",
                                        },
                                    }
                                else:
                                    exhaustion_error = {
                                        "type": "error",
                                        "error": {
                                            "type": "api_error",
                                            "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                            "reason": "empty_response",
                                        },
                                    }
                                return _make_error_response(exhaustion_error, status=502)

                            # KBR-274: a wire the per-byte helper cannot represent (today
                            # the OpenCode Go Responses route) has each SSE line converted
                            # to a Chat Completions chunk first, mirroring
                            # `_stream_responses`'s KBR-232 gate.  Allocated after the
                            # Messages-wire dispatch so the passthrough branch never
                            # creates a converter it cannot feed; re-created per attempt
                            # so a failover onto another wire re-evaluates the gate.
                            stream_converter = self._stream_converter_for(cc_request)
                            line_buffer = bytearray()  # F23+F24: byte-based buffering
                            done = False
                            stream_error = False
                            events_emitted = False
                            chunk_count = 0
                            finish_events: list[str] = []  # buffered finish events
                            last_finish_reason: str | None = None  # KBR-99 S12: D3 stop-reason capture
                            # Fed the Messages-API events we emit, so the translated
                            # path is audited by the same assembler as the native one
                            # (issue #33).  Per attempt: a failover resets the stream.
                            auditor = ToolUseAuditor(
                                tool_schemas,
                                backend=self._backend_label(),
                                on_anomaly=self._record_malformed_tool_use,
                            )
                            async for chunk_bytes in upstream.content:
                                if done:
                                    break
                                chunk_count += 1
                                try:
                                    complete_lines = _append_sse_chunk(line_buffer, chunk_bytes)
                                except ValueError:
                                    logger.error("SSE line exceeded maximum buffer size")
                                    stream_error = True
                                    done = True
                                    break
                                for line in complete_lines:
                                    if not line:
                                        continue
                                    if line.startswith("data: "):
                                        # KBR-274: on a Responses-wire upstream the line is a
                                        # Responses event; the converter's output lines re-enter
                                        # the same body below and are never re-fed to it.
                                        upstream_lines = (
                                            [
                                                converted.decode("utf-8").removesuffix("\n\n")
                                                for converted in stream_converter.feed(f"{line}\n\n".encode())
                                            ]
                                            if stream_converter is not None
                                            else [line]
                                        )
                                        for line in upstream_lines:
                                            data_str = line[6:]
                                            if data_str.strip() == "[DONE]":
                                                done = True
                                                break
                                            try:
                                                chunk = json.loads(data_str)
                                            except json.JSONDecodeError:
                                                logger.warning(
                                                    "Failed to parse upstream SSE data: %s", data_str[:200]
                                                )
                                                continue
                                            # In balancing mode: detect in-stream errors and failover
                                            if self._is_upstream_stream_error(chunk):
                                                logger.warning(
                                                    "Upstream sent error in stream chunk: %s",
                                                    json.dumps(chunk)[:500],
                                                )
                                                if self._backends and self._current_backend_idx >= 0:
                                                    cooldown = self._get_stream_error_cooldown(
                                                        self._current_backend_idx
                                                    )
                                                    self._mark_backend_unhealthy(
                                                        self._current_backend_idx, cooldown=cooldown
                                                    )
                                                    if self._any_healthy_backend():
                                                        stream_error = True
                                                        done = True
                                                        break
                                                # No healthy backends — let the terminal error handle it
                                                stream_error = True
                                                done = True
                                                break
                                            events = translator.translate_stream_chunk(message_id, model, chunk)
                                            # Buffer finish events to detect empty responses before writing
                                            if self._chunk_has_finish_reason(chunk):
                                                last_usage = chunk.get("usage")
                                                last_finish_reason = self._chunk_finish_reason(chunk)
                                                finish_events.extend(events)
                                            else:
                                                for event in events:
                                                    s = await _ensure_prepared()
                                                    encoded = event.encode()
                                                    await _write_client(s, encoded)
                                                    auditor.feed(encoded)
                                                    events_emitted = True
                                        if done:
                                            break

                            logger.debug("Upstream stream ended. chunks=%d done=%s", chunk_count, done)

                            # Flush remaining buffer (last chunk without trailing \n)
                            if not done and line_buffer:
                                line = line_buffer.decode("utf-8", errors="replace").strip()
                                if line.startswith("data: "):
                                    # KBR-274: same conversion as the main loop above.
                                    upstream_lines = (
                                        [
                                            converted.decode("utf-8").removesuffix("\n\n")
                                            for converted in stream_converter.feed(f"{line}\n\n".encode())
                                        ]
                                        if stream_converter is not None
                                        else [line]
                                    )
                                    for line in upstream_lines:
                                        data_str = line[6:]
                                        if data_str.strip() != "[DONE]":
                                            try:
                                                chunk = json.loads(data_str)
                                                events = translator.translate_stream_chunk(
                                                    message_id, model, chunk
                                                )
                                                if self._chunk_has_finish_reason(chunk):
                                                    last_usage = chunk.get("usage")
                                                    last_finish_reason = self._chunk_finish_reason(chunk)
                                                    finish_events.extend(events)
                                                else:
                                                    for event in events:
                                                        s = await _ensure_prepared()
                                                        encoded = event.encode()
                                                        await _write_client(s, encoded)
                                                        auditor.feed(encoded)
                                                        # A flushed event is as client-visible as a
                                                        # loop-written one: the emptiness gate and the
                                                        # FI-8.3 truncation guard both read this flag.
                                                        events_emitted = True
                                            except json.JSONDecodeError:
                                                logger.warning(
                                                    "Failed to parse flushed SSE data: %s", data_str[:200]
                                                )

                            # Handle in-stream error failover
                            # FI-8.3: clean upstream truncation (done=False, no error chunk)
                            # is finalized as a partial response — NOT retried on other
                            # backends. Re-POSTing a known-oversized body to other
                            # upstreams cannot succeed and produces the cascade observed
                            # in production (every backend lands in cooldown → 503).
                            if (
                                not done
                                and not stream_error
                                and events_emitted
                                and translator._message_started
                            ):
                                logger.warning(
                                    "Messages stream truncated (done=False) after %d chunks; "
                                    "finalizing partial response without failover",
                                    chunk_count,
                                )
                                try:
                                    s = await _ensure_prepared()
                                    for event in translator.finalize_interrupted_stream():
                                        encoded = event.encode()
                                        await s.write(encoded)
                                        auditor.feed(encoded)
                                except (
                                    ConnectionResetError,
                                    BrokenPipeError,
                                    OSError,
                                ):
                                    logger.debug(
                                        "Client disconnected before interrupted stream finalization for %s",
                                        message_id,
                                    )
                                # A truncated stream is exactly when a half-delivered
                                # tool_use is worth seeing, so audit before leaving.
                                auditor.finish()
                                break

                            # Handle in-stream error failover
                            if stream_error:
                                if events_emitted:
                                    logger.warning(
                                        "Messages stream error after client events emitted; finalizing partial response"
                                    )
                                    try:
                                        s = await _ensure_prepared()
                                        for event in translator.finalize_interrupted_stream():
                                            encoded = event.encode()
                                            await s.write(encoded)
                                            auditor.feed(encoded)
                                    except (
                                        ConnectionResetError,
                                        BrokenPipeError,
                                        OSError,
                                    ):
                                        logger.debug(
                                            "Client disconnected before interrupted stream finalization for %s",
                                            message_id,
                                        )
                                    auditor.finish()
                                    break
                                elif attempt < max_attempts - 1:
                                    translator.reset()
                                    finish_events.clear()
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-249: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call); reset
                                    # the translator so its incremental state from the failed attempt
                                    # does not leak into the re-entry.
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom for %s",
                                            _crossings, _max_crossings, message_id,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        translator.reset()
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                        )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._upstream_body_for(cc_request)
                                    logger.info(
                                        "Messages stream in-stream error (no output yet): "
                                        "attempt %d/%d, switching backend",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                # All backends failed — emit clean error event
                                error_data = {
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "message": "All upstream providers returned errors",
                                    },
                                }
                                if sr is None:
                                    return _make_error_response(error_data, status=502)
                                try:
                                    await sr.write(messages_format_error(error_data).encode())
                                except (
                                    ConnectionResetError,
                                    BrokenPipeError,
                                    OSError,
                                ):
                                    logger.debug(
                                        "Client disconnected before error could be sent for %s",
                                        message_id,
                                    )
                                break

                            # Check for empty response. Two shapes are empty replies: the
                            # translator saw a finish chunk without content, or (KBR-235) the
                            # attempt produced nothing judgeable at all — no content written and
                            # no finish events buffered, whether the read ended cleanly, with
                            # [DONE], or truncated before anything arrived. Both take the same
                            # ladder below. A reply whose bytes already reached the client never
                            # reaches that ladder: the post-emission arm inside the finish-chunk
                            # gate ends the turn instead (§11 Q14(a), KBR-236), and the
                            # no-finish arm additionally requires `sr is None` — `events_emitted`
                            # counts only the current attempt, while `sr` records every write
                            # the request ever made.
                            empty_no_finish = not finish_events and not events_emitted and sr is None
                            if (translator.response_was_empty and finish_events) or empty_no_finish:
                                if sr is not None:
                                    # Content from this attempt already reached the client: the
                                    # empty finish chunk judged the reply and reset the
                                    # translator, so content arriving after it was written live
                                    # (§11 Q14(a), KBR-236). No second attempt may follow what
                                    # the client saw: close the blocks it saw open, drop the
                                    # buffered fallback events, and end in one terminal error.
                                    # The stop fallback mirrors the post-emission failure arm
                                    # below; nothing reaches it today, because every live
                                    # emitting write re-opens a block after the verdict's reset.
                                    # No health charge: a polite empty reply keeps the empty
                                    # ladder's no-quarantine model.
                                    logger.warning(
                                        "Messages stream empty response after content was emitted "
                                        "for %s; ending the turn",
                                        message_id,
                                    )
                                    block_stops = translator.close_open_blocks()
                                    if not block_stops:
                                        block_stops = _stops_for_blocks_the_client_saw(finish_events)
                                    try:
                                        for stop in block_stops:
                                            stop_bytes = stop.encode()
                                            await _write_client(sr, stop_bytes)
                                            auditor.feed(stop_bytes)
                                    except ClientDisconnectedError:
                                        logger.debug(
                                            "Client disconnected before open blocks were closed for %s", message_id
                                        )
                                    auditor.finish()
                                    await _write_client(
                                        sr,
                                        messages_format_error(
                                            {
                                                "type": "error",
                                                "error": {
                                                    "type": "api_error",
                                                    "message": _EMPTY_RESPONSE_AFTER_EMISSION_MESSAGE,
                                                },
                                            }
                                        ).encode(),
                                    )
                                    break
                                # KBR-99 (S12): streaming D3 on the translated route. A
                                # truncation before content (`max_tokens` / context window)
                                # is a failure no retry can improve — D3's native-route
                                # rationale verbatim — so the ladder ends on this attempt
                                # with the request-shaped 400 the agent will not retry.
                                # The stop reason is the upstream's raw finish_reason
                                # mapped through `TranslationEngine.map_finish_reason`
                                # (`length` → `max_tokens`; unknown spellings pass
                                # through), compared against the same set the native
                                # route uses. `sr is None` here (the post-emission arm
                                # above handled an emitting request), so the JSON error
                                # is legal. D4 stays the exhaustion for every other
                                # stop reason.
                                if last_finish_reason is not None:
                                    truncation_stop = TranslationEngine.map_finish_reason(
                                        last_finish_reason
                                    )
                                    if truncation_stop in _NATIVE_TRUNCATING_STOP_REASONS:
                                        logger.warning(
                                            "Messages stream truncated before content "
                                            "(%s) for %s; failing without retry",
                                            truncation_stop,
                                            message_id,
                                        )
                                        return _make_error_response(
                                            _d3_truncation_error_body(truncation_stop),
                                            status=400,
                                        )
                                retried = False
                                if self._backends and self._current_backend_idx >= 0:
                                    if self._any_healthy_backend() and attempt < max_attempts - 1:
                                        translator.reset()
                                        finish_events.clear()
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249: cross-class failover — this branch cannot drive a
                                        # custom-transport provider via session.post(...). Re-dispatch into
                                        # the custom-transport branch with the failover-selected provider
                                        # as its initial selection (no further _select_backend call); reset
                                        # the translator so its incremental state from the failed attempt
                                        # does not leak into the re-entry.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom for %s",
                                                _crossings, _max_crossings, message_id,
                                                    )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            translator.reset()
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._upstream_body_for(cc_request)
                                        logger.info(
                                            "Messages stream empty response: attempt %d/%d, switching backend",
                                            attempt + 1,
                                            max_attempts,
                                        )
                                        retried = True
                                    elif attempt < max_attempts - 1:
                                        final_idx = attempt - _original_max_attempts
                                        if 0 <= final_idx < len(_EMPTY_FINAL_DELAYS):
                                            delay = _EMPTY_FINAL_DELAYS[final_idx]
                                            logger.warning(
                                                "Messages stream empty response: final retry in %.1fs (%d/%d)",
                                                delay,
                                                attempt + 1,
                                                max_attempts,
                                            )
                                            await asyncio.sleep(delay)
                                            translator.reset()
                                            finish_events.clear()
                                            self._select_backend()
                                            self._normalize_model(cc_request)
                                            self._active_provider.normalize_request(cc_request)
                                            # KBR-249: cross-class failover — this branch cannot drive a
                                            # custom-transport provider via session.post(...). Re-dispatch into
                                            # the custom-transport branch with the failover-selected provider
                                            # as its initial selection (no further _select_backend call); reset
                                            # the translator so its incremental state from the failed attempt
                                            # does not leak into the re-entry.
                                            if self._active_provider.use_custom_transport:
                                                if _crossings >= _max_crossings:
                                                    logger.warning(
                                                        "Re-dispatch cap reached (%d crossings, cap %d); "
                                                        "not crossing plain → custom for %s",
                                                    _crossings, _max_crossings, message_id,
                                                        )
                                                    _cross_cap_hit = True
                                                    break
                                                _crossings += 1
                                                translator.reset()
                                                logger.info(
                                                    "Re-dispatching plain → custom after transport-class "
                                                    "failover (attempt %d, %d crossings)",
                                                    attempt + 1, _crossings,
                                                )
                                                _cross_mode_to_custom = True
                                                break
                                            url = self._build_upstream_url(cc_request)
                                            headers = self._build_upstream_headers(cc_request)
                                            upstream_body = self._upstream_body_for(cc_request)
                                            retried = True
                                    else:
                                        logger.warning(
                                            "All backends returned empty response for %s",
                                            message_id,
                                        )
                                elif attempt < max_attempts - 1:
                                    # Non-balancing: retry with backoff
                                    translator.reset()
                                    finish_events.clear()
                                    delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                    logger.warning(
                                        "Messages stream empty response: retrying in %.1fs (%d/%d)",
                                        delay,
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    await asyncio.sleep(delay)
                                    retried = True
                                else:
                                    logger.warning(
                                        "Messages stream empty response after %d attempts for %s",
                                        max_attempts,
                                        message_id,
                                    )
                                if retried:
                                    continue

                                # KBR-235, owner decision 2026-09-14: exhausting a stream that
                                # never produced a finish chunk ends in the D4 error, as on the
                                # native route — not fallback text. KBR-99 (S11) unifies the
                                # split KBR-235 deliberately kept: the finish-chunk empty arm
                                # now exhausts into the same D4 error instead of the M12
                                # fallback text — Q14(a)'s rationale already says a `200`
                                # carrying substituted text is the one thing the route must
                                # never produce, and the same upstream failure was producing
                                # a normal-looking turn or an error depending on an accident
                                # of the upstream's chunking. M12 stays live on non-streaming
                                # replies and the other inbound protocols; only this streaming
                                # write path stops delivering the substitution. Nothing has
                                # been written on any attempt of this request (the gate's
                                # post-emission arm above broke out when `sr is not None`),
                                # so the JSON error is legal; the attempt counts no
                                # completion, and no backend health changes.
                                logger.warning(
                                    "Messages stream empty (empty-response ladder exhausted) "
                                    "after %d attempts for %s",
                                    attempt + 1,
                                    message_id,
                                )
                                # Pre-emission walk exhaustion: the subscription relay is
                                # offered before the terminal (§16, review 2026-10-29). The
                                # relay's own envelope wins when the crossing fails
                                # (review round 4).
                                try:
                                    relay_response = await self._relay_last_resort(request, body)
                                except Exception as relay_exc:
                                    envelope = self._relay_failure_envelope(relay_exc)
                                    if envelope is None:
                                        raise
                                    return envelope
                                if relay_response is not None:
                                    return relay_response
                                return _make_error_response(
                                    {
                                        "type": "error",
                                        "error": {
                                            "type": "api_error",
                                            "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                            "reason": "empty_response",
                                        },
                                    },
                                    status=502,
                                )

                            # Write buffered finish events to client
                            s = await _ensure_prepared()
                            for event in finish_events:
                                encoded = event.encode()
                                await _write_client(s, encoded)
                                auditor.feed(encoded)
                            auditor.finish()
                            self._log_usage(last_usage)
                            stream_ok = True
                            break  # Exit retry loop
                    except ClientDisconnectedError as exc:
                        # The agent went away, not the provider (issue #38). Leave
                        # backend health alone and stop: a failover would only write
                        # to the same dead socket and quarantine the next backend.
                        logger.info("Client disconnected mid-stream for %s (%s)", message_id, exc)
                        break
                    except Exception as exc:
                        if _is_retryable_exception(exc):
                            # Ride out a connection blip on the same backend before
                            # spending its health on it (issue #38).  `sr is None`
                            # comes first so a drop that happened after the client
                            # saw bytes does not spend grace it cannot use: once
                            # bytes are on the wire a restart would duplicate them.
                            if sr is None and await self._wait_out_transport_blip(exc, transport_grace):
                                translator.reset()
                                continue
                            # Bytes already reached the client, so a restart on any
                            # backend would duplicate them.  Close the message off
                            # instead — the same choice FI-8.3 makes for a clean
                            # truncation, and it spares the backend a cooldown it
                            # would only spread to its siblings.
                            if _is_transport_error(exc) and sr is not None:
                                logger.warning(
                                    "Upstream connection dropped mid-stream (%s); finalizing partial response for %s",
                                    type(exc).__name__,
                                    message_id,
                                )
                                # The Messages-wire forwarding path never drives the
                                # translator, so it has no half-open message to
                                # close and would otherwise leave the client on an
                                # SSE stream that just stops.  Those get the error
                                # event they got before this branch existed.
                                closing = [e.encode() for e in translator.finalize_interrupted_stream()] or [
                                    messages_format_error(
                                        {
                                            "type": "error",
                                            "error": {
                                                "type": "api_error",
                                                "message": "Upstream connection dropped mid-stream",
                                            },
                                        }
                                    ).encode()
                                ]
                                try:
                                    for encoded in closing:
                                        await _write_client(sr, encoded)
                                        auditor.feed(encoded)
                                except ClientDisconnectedError:
                                    logger.debug(
                                        "Client disconnected before interrupted stream finalization for %s",
                                        message_id,
                                    )
                                # A truncated stream is exactly when a half-delivered
                                # tool_use is worth seeing, as FI-8.3 notes.
                                auditor.finish()
                                break
                            # A non-transport failure (a timeout, most often) lands here with bytes on the
                            # wire; any retry would write a second attempt onto them (§11 Q14(a)).
                            if sr is not None:
                                logger.warning(
                                    "Upstream failed mid-stream (%s); ending the turn with an error for %s",
                                    type(exc).__name__,
                                    message_id,
                                )
                                if self._backends and self._current_backend_idx >= 0:
                                    self._mark_backend_unhealthy(
                                        self._current_backend_idx, cooldown=self._backend_cooldown
                                        )
                                block_stops = translator.close_open_blocks()
                                # A finish chunk already reset the translator; its stops sit unwritten in the buffer.
                                if not block_stops and not self._serves_messages_wire(cc_request):
                                    block_stops = _stops_for_blocks_the_client_saw(finish_events)
                                try:
                                    for stop in block_stops:
                                        stop_bytes = stop.encode()
                                        await _write_client(sr, stop_bytes)
                                        auditor.feed(stop_bytes)
                                except ClientDisconnectedError:
                                    logger.debug(
                                        "Client disconnected before open blocks were closed for %s",
                                        message_id
                                        )
                                auditor.finish()
                            elif attempt < max_attempts - 1:
                                # In balancing mode: mark unhealthy, try next backend
                                if self._backends and self._current_backend_idx >= 0:
                                    is_transport = _is_transport_error(exc)
                                    cooldown = (
                                        self._get_transport_error_cooldown(self._current_backend_idx)
                                        if is_transport
                                        else self._backend_cooldown
                                    )
                                    kind = "transport" if is_transport else "hard"
                                    self._mark_backend_unhealthy(
                                        self._current_backend_idx,
                                        cooldown=cooldown,
                                        failure_kind=kind,
                                    )
                                    if self._any_healthy_backend():
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249: cross-class failover — this branch cannot drive a
                                        # custom-transport provider via session.post(...). Re-dispatch into
                                        # the custom-transport branch with the failover-selected provider
                                        # as its initial selection (no further _select_backend call); reset
                                        # the translator so its incremental state from the failed attempt
                                        # does not leak into the re-entry.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom for %s",
                                                _crossings, _max_crossings, message_id,
                                                    )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            translator.reset()
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._upstream_body_for(cc_request)
                                        logger.info(
                                            "Streaming failover: backend attempt %d/%d failed (%s), switching backend",
                                            attempt + 1,
                                            max_attempts,
                                            type(exc).__name__,
                                        )
                                        translator.reset()
                                        continue
                                    # No healthy backends — fall through to surface error
                                else:
                                    delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                    logger.debug(
                                        "Upstream request failed (%s), retrying in %.1fs (%d/%d)",
                                        type(exc).__name__,
                                        delay,
                                        attempt + 1,
                                        max_attempts - 1,
                                    )
                                    await asyncio.sleep(delay)
                                    translator.reset()
                                    continue

                            if isinstance(exc, asyncio.TimeoutError):
                                logger.error(
                                    "Upstream POST timed out after %ds for %s",
                                    _STREAM_READ_TIMEOUT, message_id
                                    )
                                error_msg = (
                                    f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s). "
                                    "Try /clear to reduce context size."
                                )
                            else:
                                logger.error(
                                    "Upstream POST failed after %d attempts for %s: %s",
                                    max_attempts,
                                    message_id,
                                    exc,
                                )
                                error_msg = str(exc) or "Upstream provider request failed"

                            error_data = {"type": "error", "error": {"type": "api_error", "message": error_msg}}
                            if sr is None:
                                # §16 last resort: same crossing as the plain
                                # arm's terminal — the walk is exhausted with
                                # nothing written to the client. The relay's
                                # own envelope wins when the crossing fails
                                # (§16, review 2026-10-29); a request-shaped
                                # failure is barred (review round 4).
                                try:
                                    relay_response = (
                                        None
                                        if self._crossing_barred(_surfaced_status(exc))
                                        else await self._relay_last_resort(request, body)
                                    )
                                except Exception as relay_exc:
                                    envelope = self._relay_failure_envelope(relay_exc)
                                    if envelope is None:
                                        raise
                                    return envelope
                                if relay_response is not None:
                                    return relay_response
                                return _make_error_response(error_data, status=_last_error_status)
                            try:
                                await sr.write(messages_format_error(error_data).encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected before error could be sent for %s", message_id)
                            break

                        raise

            except asyncio.TimeoutError:
                logger.error("Upstream POST timed out after %ds for %s", _STREAM_READ_TIMEOUT, message_id)
                error_data = {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": (
                            f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s). Try /clear to reduce context size."
                        ),
                    },
                }
                if sr is None:
                    return _make_error_response(error_data, status=504)
                try:
                    await sr.write(messages_format_error(error_data).encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before timeout error could be sent for %s", message_id)
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected during Messages API streaming for %s", message_id)
            except Exception as exc:
                logger.exception("Exception in _stream_messages: %s", exc)
                error_data = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
                if sr is None:
                    return _make_error_response(error_data, status=502)
                try:
                    await sr.write(messages_format_error(error_data).encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before error could be sent for %s", message_id)

            # Dispatch-loop routing (KBR-249). Every plain-POST crossing site
            # ran pre-emission (sr is None), so a re-dispatch here starts the
            # custom-transport branch on a fresh stream response.
            if _cross_mode_to_custom:
                continue
            if _cross_cap_hit:
                logger.warning(
                    "Re-dispatch cap reached (%d crossings, cap %d); surfacing "
                    "cross-class exhaustion for %s",
                    _crossings,
                    _max_crossings,
                    message_id,
                    )
                return _make_error_response(
                    {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": (
                                "Upstream backends exhausted (the bridge could not "
                                "land on a usable backend on this request)"
                            ),
                            # Every other pre-stream exhaustion 502 on this handler
                            # carries a "reason" marker (D4, KBR-241): keep the cap-hit
                            # in the same family so a client that branches on "reason"
                            # sees a distinguishable outcome rather than an unlabelled
                            # 502.
                            "reason": "cross_class_exhaustion",
                        },
                    },
                    status=502,
                )
            break

        logger.info("Messages stream completed for %s", message_id)
        # Mark backend healthy on success so cooldown resets for next request
        if stream_ok and self._backends and self._current_backend_idx >= 0:
            self._mark_backend_healthy(self._current_backend_idx)
        # Client may disconnect before write_eof() completes — benign race.
        if sr is not None:
            try:
                await sr.write_eof()
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected before stream EOF for %s", message_id)
            return sr
        # Fallback: if sr was never prepared (should not happen), return a generic error.
        return _make_error_response(
            {"type": "error", "error": {"type": "api_error", "message": "No upstream response"}},
            status=502,
        )

    async def _handle_gemini(self, request: web.Request) -> web.StreamResponse:
        # pragma: no mutate block
        """Handle Gemini generateContent / streamGenerateContent requests."""
        exc = await self._select_backend_or_hold(request)
        if exc is not None:
            return self._all_unhealthy_response(exc, style="google")
        if _is_subscription_provider(self._active_provider):
            return self._subscription_route_rejection(style="google")
        model_from_path = request.match_info["model"]

        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            logger.warning("Gemini request body exceeded %d bytes", _CLIENT_MAX_SIZE)
            return self._error_response(
                {"error": {"code": 400, "message": "Request body too large"}},
            )
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning("Malformed JSON in Gemini API request body: %s", exc)
            return self._error_response(
                {"error": {"code": 400, "message": "Invalid JSON body"}},
            )

        logger.debug("═══ GEMINI API REQUEST ═══ model=%s", model_from_path)
        logger.debug("Request body: %s", json.dumps(body, indent=2, ensure_ascii=False))

        try:
            _normalize_gemini_request(body)
        except InvalidGeminiRequest as exc:
            logger.warning("Malformed Gemini API request body: %s", exc)
            return self._error_response(
                {"error": {"code": 400, "message": str(exc), "status": "INVALID_ARGUMENT"}},
            )

        translator = GeminiTranslator()
        cc_request = translator.translate_request(body)
        # Inject model from URL path so _normalize_model can override it
        cc_request["model"] = model_from_path
        self._normalize_model(cc_request)
        self._active_provider.normalize_request(cc_request)

        logger.debug("Translated CC request: %s", json.dumps(cc_request, indent=2, ensure_ascii=False))

        # Truncate oversized tool results before compaction runs
        self._truncate_oversized_tool_results(cc_request)

        # Compact messages before size check
        try:
            self._apply_compaction(cc_request)
        except CompactionFailedError:
            return self._compaction_failed_response(style="google")

        # P4: Context size guardrail
        size_error = self._check_request_size(cc_request)
        if size_error is not None:
            return size_error

        # Gemini CLI streams via streamGenerateContent; generateContent is non-streaming.
        # The translator defaults stream=True (Gemini's interactive mode always streams),
        # but non-streaming requests must use stream=False so _make_upstream_request
        # gets a single JSON response instead of an SSE stream.
        is_stream = "streamGenerateContent" in request.path
        if not is_stream:
            cc_request["stream"] = False

        if is_stream:
            return await self._stream_gemini(request, translator, cc_request)

        try:
            cc_response = await self._request_with_retry(cc_request)
        except CompactionFailedError:
            # Must precede `except Exception`. This handler has no outer try, so
            # an uncaught exception would reach _access_log_middleware and become
            # a dialect-less 500 the Gemini CLI cannot parse.
            return self._compaction_failed_response(style="google")
        except UpstreamError as exc:
            error_msg = self._translate_upstream_error(exc.status, exc.body)
            return web.json_response(
                {"error": {"code": exc.status, "message": error_msg}},
                status=exc.status,
            )
        except Exception as exc:
            error_msg = self._custom_transport_error_message(exc)
            return web.json_response(
                {"error": {"code": 500, "message": error_msg}},
                status=500,
            )

        # KBR-300 closed the four non-native cells; KBR-304 dropped the
        # `not use_native_messages` conjunct so native providers on this route
        # hit the same D4 terminal. The empty ladder already walked inside
        # _request_with_retry (its built-in walk); the exhaust of that walk is
        # a defined D4 terminal, not an empty billed turn, and no usage is
        # billed and no backend is marked healthy for a judged-empty completion.
        # The D4 body byte-mirrors KBR-293's Gemini streaming SSE error
        # payload: ``error.code == 502``, ``error.message ==
        # _NATIVE_EMPTY_REPLY_MESSAGE``, ``error.reason == "empty_response"`` —
        # no top-level ``type`` (Gemini carries ``code`` as int, not the
        # responses error envelope). Reasoning-only trade-off
        # (KBR-287/293/297/298) carries over unchanged.
        if self._is_empty_cc_response(cc_response):
            logger.warning(
                "Gemini non-streaming empty response (%s), responding with the "
                "empty-response terminal",
                self._active_provider.provider_type,
            )
            return web.json_response(
                {
                    "error": {
                        "code": 502,
                        "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                        "reason": "empty_response",
                    },
                },
                status=502,
            )
        result = translator.translate_response(cc_response, context=self._empty_response_context())
        self._log_usage(cc_response.get("usage"))
        if self._backends and self._current_backend_idx >= 0:
            self._mark_backend_healthy(self._current_backend_idx)
        return web.json_response(result)

    async def _stream_gemini(
        self,
        request: web.Request,
        translator: GeminiTranslator,
        cc_request: dict,
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Stream Gemini generateContent response via SSE."""
        logger.debug("═══ STREAM GEMINI START ═══")

        sr = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                **self._attribution_headers(),
            },
        )
        await sr.prepare(request)

        last_usage: dict | None = None
        stream_ok = False  # Set True only on clean completion
        # KBR-247: the request-level emission flag, outside the attempt loop.
        # `events_emitted` resets per attempt, so it cannot answer "has this
        # *request* ever written to the client" — the question the post-emission
        # guard below must ask. `sr` is no oracle here: unlike `_stream_messages`
        # it is prepared eagerly, so `sr is not None` is true from the start.
        _request_emitted = False

        # KBR-254: transport-class dispatch loop. Mirrors `_stream_messages` (KBR-249,
        # §5.3 S8/S9 of SYSTEM_DESIGN.md). A streaming branch whose failover selects a
        # provider of the other transport class re-dispatches here so the matching
        # branch drives the response. The hop cap bounds pathological cooldown-expiry
        # ping-pong; mirroring `_stream_messages`'s `(2 * n_backends) + 1` bound.
        _crossings = 0
        _max_crossings = (2 * (len(self._backends) if self._backends else 1)) + 1
        while True:
            _cross_mode_to_custom = False
            _cross_cap_hit = False

            # Custom-transport providers handle their own HTTP requests.
            if self._active_provider.use_custom_transport:
                cc_request["_resolved_key"] = self._active_key
                cc_request["_provider_config"] = self._active_provider_config
                self._log_backend_selection()

                n_backends = len(self._backends) if self._backends else 1
                # KBR-293: widen the attempt loop exactly as the
                # `/v1/chat/completions` twin did (KBR-287): this branch's
                # transport errors ladder within `n_backends` via the
                # exception path, so its "original" budget is the failover
                # walk and only the empty ladder extends it.
                max_attempts = n_backends + len(_EMPTY_FINAL_DELAYS)
                for attempt in range(max_attempts):
                    # Final-delay prologue mirrors the plain-POST loop's
                    # (grep anchor: "Empty upstream response: final retry
                    # in"): attempts past the original `n_backends` walk
                    # sleep the route's empty-ladder tail before their
                    # upstream call.
                    if attempt >= n_backends:
                        delay = _EMPTY_FINAL_DELAYS[attempt - n_backends]
                        logger.warning(
                            "Empty upstream response on custom transport: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    # KBR-293: collect, don't write. Pre-fix this branch piped
                    # provider bytes straight to the client (`_tracked_write`)
                    # — and on this route the wire is wrong for EVERY
                    # custom-transport provider: Bedrock/Ollama Cloud emit
                    # Chat Completions SSE on every route, and the Codex
                    # subscription (no ``_original_body`` here) emits
                    # Responses-API SSE. A Gemini client can read neither.
                    raw_chunks: list[bytes] = []

                    async def _collect(chunk: bytes, _raw_chunks: list[bytes] = raw_chunks) -> None:
                        _raw_chunks.append(chunk)

                    try:
                        await self._active_provider.stream_request(cc_request, _collect)
                    except Exception as exc:
                        logger.warning("Custom-transport stream failed: %s", exc)
                        BridgeServer._log_custom_transport_failure_body(exc)
                        if self._backends and self._current_backend_idx >= 0:
                            kind = self._provider_error_failure_kind(exc)
                            self._mark_backend_unhealthy(
                                self._current_backend_idx,
                                failure_kind=kind,
                                cooldown=self._retry_after_from_exc(exc),
                            )
                            # KBR-293: the `_bytes_written` guard drops — the
                            # branch collects bytes instead of writing them, so
                            # a mid-stream failure has emitted nothing and
                            # failover is always pre-emission (§11 Q14(a)).
                            if self._any_healthy_backend(require_streaming=True) and attempt < n_backends - 1:
                                translator.reset()  # F22: clear stale tool buffers before same-mode failover
                                try:
                                    self._select_backend(require_streaming=True)
                                except AllBackendsUnhealthyError as all_unhealthy:
                                    logger.warning(
                                        "All streaming backends unhealthy (fast-fail), retry_after=%ds",
                                        all_unhealthy.retry_after,
                                    )
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request["_resolved_key"] = self._active_key
                                cc_request["_provider_config"] = self._active_provider_config
                                logger.info(
                                    "Custom-transport failover: attempt %d/%d (%s), switching backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                continue
                            # No custom-transport backend healthy — try cross-mode failover to standard backend.
                            if self._any_healthy_backend() and attempt < n_backends - 1:
                                try:
                                    self._select_backend()
                                except AllBackendsUnhealthyError:
                                    logger.warning("Cross-mode failover: all backends unhealthy")
                                    break
                                self._normalize_model(cc_request)
                                translator.reset()  # F22: clear stale tool buffers before cross-mode failover
                                self._active_provider.normalize_request(cc_request)
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                logger.info(
                                    "Cross-mode failover: attempt %d/%d (%s), switching to standard backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                break
                        # All backends exhausted or single-backend mode — surface error
                        error_msg = self._custom_transport_error_message(exc)
                        error_status, _ = self._map_provider_error(exc)
                        error_code = error_status if error_status != 502 else "stream_error"
                        error_sse = f"data: {json.dumps({'error': {'code': error_code, 'message': error_msg}})}\n\n"
                        try:
                            await sr.write(error_sse.encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before error event")
                        break
                    else:
                        # KBR-293: judge-first. The branch parses the whole
                        # upstream response before any write, so — exactly as
                        # the `/v1/chat/completions` twin records (KBR-287) —
                        # a single up-front verdict through the shared
                        # predicate produces the plain-POST ladder's wire
                        # behaviour, and the D5 ``MAX_HELD_BYTES`` cap and
                        # the non-JSON fail-open are satisfied by
                        # construction (nothing is withheld across writes;
                        # the judge runs on fully-parsed bytes). The
                        # synthesis is the KBR-287 shape ported physically
                        # (the KBR-277/KBR-285 mirror-as-divergence-guard
                        # convention): role chunk → content/tool_calls
                        # deltas → finish chunk + usage → ``[DONE]`` slot.
                        raw_bytes = b"".join(raw_chunks)
                        if hasattr(self._active_provider, "parse_stream_to_cc_response"):
                            cc_response = self._active_provider.parse_stream_to_cc_response(raw_bytes)
                        else:
                            from kitty.providers.openai_subscription import OpenAISubscriptionAdapter

                            cc_response = OpenAISubscriptionAdapter._parse_sse_to_response(raw_bytes)

                        cc_id = cc_response.get("id", "chatcmpl-sub")
                        cc_created = cc_response.get("created", 0)
                        cc_model = cc_response.get("model", "")

                        payloads: list[dict | None] = []

                        def _cc_record(
                            delta: dict,
                            fin: str | None = None,
                            usage: dict | None = None,
                            _response_id: str = cc_id,
                            _created: int = cc_created,
                            _model: str = cc_model,
                        ) -> None:
                            """Record one synthesised chunk (the KBR-287 payload shape).

                            Args:
                                delta: The chunk's ``choices[0].delta``.
                                fin: The chunk's ``finish_reason``.
                                usage: The chunk's ``usage`` block, when
                                    the branch carries one.
                                _response_id: The response id captured
                                    from the parsed ``cc_response``.
                                _created: The created timestamp captured
                                    from the parsed ``cc_response``.
                                _model: The model name captured from the
                                    parsed ``cc_response``.
                            """
                            payload: dict = {
                                "id": _response_id,
                                "object": "chat.completion.chunk",
                                "created": _created,
                                "model": _model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                            }
                            if usage is not None:
                                payload["usage"] = usage
                            payloads.append(payload)  # noqa: B023

                        choice = (cc_response.get("choices") or [{}])[0]
                        msg = choice.get("message", {})
                        finish_reason = choice.get("finish_reason", "stop")

                        # First chunk: role + content/tool_calls start —
                        # the same synthesis KBR-287 ships on the CC twin.
                        first_delta: dict = {"role": "assistant", "content": None}
                        if msg.get("content"):
                            first_delta["content"] = ""
                        if msg.get("tool_calls"):
                            first_delta["tool_calls"] = [
                                {
                                    "index": i,
                                    "id": tc.get("id", f"call_{i}"),
                                    "type": "function",
                                    "function": {"name": tc["function"]["name"], "arguments": ""},
                                }
                                for i, tc in enumerate(msg["tool_calls"])
                            ]
                        _cc_record(first_delta)
                        if msg.get("content"):
                            _cc_record({"content": msg["content"]})
                        for i, tc in enumerate(msg.get("tool_calls", [])):
                            args = tc.get("function", {}).get("arguments", "")
                            if args:
                                _cc_record(
                                    {"tool_calls": [{"index": i, "function": {"arguments": args}}]},
                                )
                        _cc_record({}, fin=finish_reason, usage=cc_response.get("usage"))
                        payloads.append(None)

                        carries = any(
                            payload is not None and _cc_chunk_carries_content(payload) for payload in payloads
                        )
                        if carries:
                            # Content arm: translate the synthesis through
                            # the route's translator — the step the CC twin
                            # does not need (its synthesis IS the route's
                            # wire), and on THIS route the step is what makes
                            # content reachable at all: every custom-transport
                            # provider emits a non-Gemini wire pre-fix. The
                            # handler-level translator is state-leak-safe by
                            # construction: empty attempts never translate
                            # (the judge is pre-emission), the plain→custom
                            # crossing sites reset the translator before
                            # re-entry (KBR-254), and this arm ends the
                            # request. Usage logging sits outside the
                            # disconnect guard — log-on-release, per the
                            # KBR-287 record.
                            try:
                                finish_events_cc: list[str] = []
                                for payload in payloads:
                                    if payload is None:
                                        continue
                                    events = translator.translate_stream_chunk(payload)
                                    if self._chunk_has_finish_reason(payload):
                                        finish_events_cc.extend(events)
                                    else:
                                        for event in events:
                                            await sr.write(event.encode())
                                for event in finish_events_cc:
                                    await sr.write(event.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected during custom-transport emit")
                            self._log_usage(cc_response.get("usage"))
                            break
                        # Empty attempt: ladder. Mirrors the
                        # `/v1/chat/completions` twin's empty arm (KBR-287;
                        # grep anchor: "Check for empty response
                        # (pass-through: no content bytes written)") — one
                        # class-agnostic ``_select_backend()``; if it lands
                        # custom, stay in this branch and re-attempt; if
                        # plain, fall through to the standard streaming
                        # path below. Pool-less mode takes the exponential
                        # backoff retry; exhaustion emits the route's
                        # ``empty_response`` D4 terminal (discriminator
                        # ``reason``, uniform with the plain-POST twin — not
                        # ``cross_class_exhaustion``, per §5.3 S8).
                        if self._backends and self._current_backend_idx >= 0:
                            if self._any_healthy_backend() and attempt < max_attempts - 1:
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                if self._active_provider.use_custom_transport:
                                    # Stay custom: refresh the custom keys
                                    # so the next attempt's stream_request
                                    # finds them.
                                    cc_request["_resolved_key"] = self._active_key
                                    cc_request["_provider_config"] = self._active_provider_config
                                    logger.info(
                                        "Gemini stream empty response on custom transport: "
                                        "re-selecting custom backend, attempt %d/%d",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                # Cross to plain: the dispatch-loop tail's
                                # fall-through routes the plain provider
                                # into the standard streaming path.
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                logger.info(
                                    "Gemini stream empty response: crossing custom → plain, attempt %d/%d",
                                    attempt + 1,
                                    max_attempts,
                                )
                                break
                        elif attempt < max_attempts - 1:
                            delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                            logger.warning(
                                "Gemini stream empty response on custom transport: retrying in %.1fs (%d/%d)",
                                delay,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            "Gemini stream empty response after %d attempts on custom transport, "
                            "emitting terminal error",
                            max_attempts,
                        )
                        # D4 exhaustion terminal, uniform with the
                        # plain-POST twin's ``empty_no_finish`` branch
                        # (grep anchor: "D4 exhaustion: no prior emission"):
                        # the route's error event, then write_eof — no
                        # lifecycle synthesize on this protocol.
                        error_payload = {
                            "error": {
                                "code": 502,
                                "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                "reason": "empty_response",
                            }
                        }
                        error_sse = f"data: {json.dumps(error_payload)}\n\n"
                        try:
                            await sr.write(error_sse.encode())
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before empty-response exhaustion error could be sent")
                        try:
                            await sr.write_eof()
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before stream EOF")
                        return sr

                cc_request.pop("_resolved_key", None)
                cc_request.pop("_provider_config", None)
                # If cross-mode failover switched to a non-custom-transport provider,
                # fall through to the standard streaming path below.
                if not self._active_provider.use_custom_transport:
                    logger.info(
                        "Cross-mode failover: entering standard streaming path with %s",
                        type(self._active_provider).__name__,
                    )
                else:
                    try:
                        await sr.write_eof()
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        logger.debug("Client disconnected before stream EOF")
                    return sr

            try:
                url = self._build_upstream_url(cc_request)
                headers = self._build_upstream_headers(cc_request)
                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                logger.debug("Upstream POST → %s", BridgeServer._debug_url(url))

                stream_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)

                # Retry loop with backend failover for balancing mode
                n_backends = len(self._backends) if self._backends else 1
                _original_max_attempts = (_MAX_RETRIES + 1) * n_backends
                max_attempts = _original_max_attempts + len(_EMPTY_FINAL_DELAYS)
                transport_grace = TransportGrace()
                # A thinking strip gets its attempt back (KBR-238): the loop runs
                # wider by the strip budget and the ordinal is corrected below, so
                # strips never pull the empty-response schedule forward.
                strip_body: dict | None = None
                strip_count = 0
                strip_retries = 0
                # KBR-256: compact-and-retry budget — one recovery per attempt ordinal,
                # at most n_backends per request (parity with the non-streaming ladder,
                # where each backend gets one inline recovery). `last_recovery_attempt`
                # blocks a second recovery on the compacted re-POST's own attempt: a
                # second 413 there is the standard mark-unhealthy arm's input, not
                # another recovery.
                recovery_retries = 0
                last_recovery_attempt: int | None = None
                for raw_attempt in range(max_attempts + _MAX_THINKING_STRIPS + n_backends):
                    attempt = raw_attempt - strip_retries - recovery_retries
                    # The extra iterations exist only to give strips back. Without
                    # this the loop could run past the last real attempt — a
                    # `continue` that does not check `attempt` (the tool_use
                    # format fallback) would then index off the end of
                    # _EMPTY_FINAL_DELAYS. Ending here keeps the pre-strip
                    # invariant: at most `max_attempts` real attempts.
                    if attempt >= max_attempts:
                        break
                    if attempt >= _original_max_attempts:
                        delay = _EMPTY_FINAL_DELAYS[attempt - _original_max_attempts]
                        logger.warning(
                            "Empty upstream response: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    # A Messages-wire upstream speaks Anthropic SSE, which no Gemini
                    # client can read: each line is converted to a Chat Completions
                    # chunk first (KBR-232).  Re-created per attempt so a failover onto
                    # a Chat Completions-wire backend re-evaluates the gate.
                    stream_converter = self._stream_converter_for(cc_request)
                    upstream = await self._open_upstream_stream(
                        url, upstream_body, headers, stream_timeout, transport_grace
                    )
                    async with upstream:
                        logger.debug("Upstream response status: %d", upstream.status)

                        if upstream.status not in (200, 201):
                            error_body = await upstream.text()

                            # Cloudflare challenge — never retryable, abort immediately
                            if self._is_cloudflare_block(upstream.status, error_body):
                                _log_cloudflare_block(upstream.status, error_body)
                                error_msg = self._translate_upstream_error(upstream.status, error_body)
                                error_sse = (
                                    f"data: {json.dumps({'error': {'code': 'upstream_error', 'message': error_msg}})}"
                                    "\n\n"
                                )
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before Cloudflare error event")
                                if self._backends and self._current_backend_idx >= 0:
                                    self._mark_backend_unhealthy(self._current_backend_idx, failure_kind="cloudflare")
                                break

                            logger.error("Upstream error %d: %s", upstream.status, error_body)

                            # Native-passthrough tool_use format mismatch — convert
                            # to CC and retry the same backend.
                            if (
                                _is_tool_use_format_error(upstream.status, error_body)
                                and cc_request.get("_native_messages_request")
                                and _has_tool_use_blocks(cc_request)
                            ):
                                logger.warning(
                                    "tool_use format mismatch (status %d) — converting to CC and retrying same backend",
                                    upstream.status,
                                )
                                cc_request = _convert_native_to_cc_format(cc_request)
                                cc_request["_native_messages_request"] = False
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                url = self._build_upstream_url(cc_request)
                                headers = self._build_upstream_headers(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                continue

                            # A signature the API will not verify is the bridge's history, not a sick
                            # backend: strip the broken thinking and retry the same backend
                            # (KBR-238; scope addition on KBR-232).  Strips are counted per
                            # serialized body, so a failover's rebuilt body starts over.
                            strips_done = strip_count if strip_body is upstream_body else 0
                            if (
                                attempt < max_attempts - 1
                                and _is_thinking_signature_error(upstream.status, error_body)
                                and _recover_rejected_thinking(upstream_body, error_body, strips_done)
                            ):
                                strip_body, strip_count = upstream_body, strips_done + 1
                                strip_retries = min(strip_retries + 1, _MAX_THINKING_STRIPS)
                                logger.warning(
                                    "Backend rejected a thinking signature (status %d) — stripped thinking "
                                    "and retrying the same backend (strip %d, attempt %d/%d)",
                                    upstream.status,
                                    strip_count,
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue

                            # KBR-256: an oversized 413 on a pre-byte streaming attempt
                            # recovers exactly like the non-streaming M6 path — compact
                            # tighter and retry the same backend. Streaming previously
                            # fell through to the mark-unhealthy + failover arm, cooling
                            # down a healthy backend for a conversation that is too big
                            # and never attempting the recovery the M6 row documents.
                            # The Gemini handler prepares ``sr`` eagerly, so the pre-byte
                            # gate is the *position* of this block (before the mark-
                            # unhealthy arm, in the status-error branch which reads no
                            # body content): any client write terminates the attempt
                            # loop (KBR-183/Q14(a)), so a 413 is structurally pre-emission.
                            # The block's position is itself part of the contract.
                            if (
                                attempt < max_attempts - 1
                                and upstream.status in (400, 413)
                                and recovery_retries < n_backends
                                and last_recovery_attempt != attempt
                                and BridgeServer._is_context_too_large_error(upstream.status, error_body)
                                and self._is_oversized_request(cc_request)
                            ):
                                logger.info(
                                    "Gemini stream attempt %d/%d reported context-too-large; "
                                    "compacting tighter (factor=0.5) and retrying same backend "
                                    "(no failover, no mark-unhealthy)",
                                    attempt + 1,
                                    max_attempts,
                                )
                                try:
                                    self._compact_with_tighter_budget(cc_request, factor=0.5)
                                except CompactionFailedError:
                                    # KBR-5 parity: cannot shrink further for THIS backend's
                                    # budget. Fail over without marking — no second upstream
                                    # request was made against the compacted body, so there
                                    # is no evidence against this backend, and the pool's
                                    # minimum context means a larger-context sibling may
                                    # still accept it.
                                    logger.info(
                                        "Gemini stream attempt %d/%d: conversation cannot be "
                                        "compacted further; failing over without marking the "
                                        "backend unhealthy",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    if (
                                        self._backends
                                        and self._current_backend_idx >= 0
                                        and self._any_healthy_backend()
                                    ):
                                        # F22 contract: clear stale tool buffers before select,
                                        # same as the mark block below.
                                        translator.reset()
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249 cross-class re-dispatch — translator is already
                                        # reset above (F22).
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom",
                                                    _crossings, _max_crossings,
                                                )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                        continue
                                    # Nowhere to fail over to — surface the upstream error
                                    # directly. The mark-unhealthy arm below must not run: the
                                    # 413 is the conversation's fault, not the backend's (the
                                    # non-streaming fallback never marks).
                                    logger.error("Upstream error %d: %s", upstream.status, error_body)
                                    error_msg = self._translate_upstream_error(upstream.status, error_body)
                                    error_payload = {
                                        "error": {"code": upstream.status, "message": error_msg}
                                    }
                                    error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                    try:
                                        await sr.write(error_sse.encode())
                                    except (ConnectionResetError, BrokenPipeError, OSError):
                                        logger.debug("Client disconnected before upstream error could be sent")
                                    break
                                else:
                                    # Compaction succeeded — re-POST the same backend with the
                                    # compacted body. The counter gives the attempt back
                                    # (thinking-strip shape), so this re-POST does not consume
                                    # the failover budget. If the re-POST 413s again, the
                                    # `last_recovery_attempt` guard routes it to the standard
                                    # mark-unhealthy arm (second-413 parity with the
                                    # non-streaming path).
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    last_recovery_attempt = attempt
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    continue

                            # In balancing mode: mark unhealthy and try next backend for ANY error —
                            # except a signature rejection recovery could not fix: that history fails
                            # on every member alike, so it surfaces without cooling a backend (M17).
                            if (
                                self._backends
                                and self._current_backend_idx >= 0
                                and not _is_thinking_signature_error(upstream.status, error_body)
                            ):
                                kind = (
                                    "auth"
                                    if upstream.status in _AUTH_FAILURE_STATUSES
                                    else ("rate_limit" if upstream.status == 429 else "hard")
                                )
                                self._mark_backend_unhealthy(self._current_backend_idx, failure_kind=kind)
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    translator.reset()  # F22: clear stale tool buffers
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call); the
                                    # arm above already reset the translator (F22), so its stale
                                    # tool buffers do not leak into the re-entry.
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        # Arm above already reset the translator (F22).
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "Gemini stream failover: backend attempt %d/%d (status %d), switching backend",
                                        attempt + 1,
                                        max_attempts,
                                        upstream.status,
                                    )
                                    continue
                            elif self._should_retry_stream(upstream.status, error_body) and attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.debug(
                                    "Upstream %d, retrying in %.1fs (%d/%d)",
                                    upstream.status,
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue

                            # No healthy backends left or non-balancing mode — surface error to agent
                            error_msg = self._translate_upstream_error(upstream.status, error_body)
                            error_sse = (
                                f"data: {json.dumps({'error': {'code': upstream.status, 'message': error_msg}})}\n\n"
                            )
                            try:
                                await sr.write(error_sse.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected before upstream error could be sent")
                            break

                        # Success path — stream the response
                        line_buffer = bytearray()  # F23+F24: byte-based buffering
                        done = False
                        stream_error = False
                        events_emitted = False
                        finish_events: list[str] = []  # buffered finish events
                        async for chunk_bytes in upstream.content:
                            if done:
                                break
                            try:
                                complete_lines = _append_sse_chunk(line_buffer, chunk_bytes)
                            except ValueError:
                                logger.error("SSE line exceeded maximum buffer size")
                                stream_error = True
                                done = True
                                break
                            for line in complete_lines:
                                if not line:
                                    continue
                                if line.startswith("data: "):
                                    # KBR-232: on a Messages-wire upstream the line is an
                                    # Anthropic event; the converter's output lines re-enter
                                    # the same body below and are never re-fed to it.
                                    upstream_lines = (
                                        [
                                            converted.decode("utf-8").removesuffix("\n\n")
                                            for converted in stream_converter.feed(f"{line}\n\n".encode())
                                        ]
                                        if stream_converter is not None
                                        else [line]
                                    )
                                    for line in upstream_lines:
                                        data_str = line[6:]
                                        if data_str.strip() == "[DONE]":
                                            done = True
                                            break
                                        try:
                                            chunk = json.loads(data_str)
                                        except json.JSONDecodeError:
                                            logger.warning("Failed to parse upstream SSE data: %s", data_str[:200])
                                            continue
                                        # In balancing mode: detect in-stream errors and failover
                                        if self._is_upstream_stream_error(chunk):
                                            logger.warning(
                                                "Upstream sent error in stream chunk: %s", json.dumps(chunk)[:500]
                                            )
                                            if self._backends and self._current_backend_idx >= 0:
                                                cooldown = self._get_stream_error_cooldown(self._current_backend_idx)
                                                self._mark_backend_unhealthy(
                                                    self._current_backend_idx, cooldown=cooldown
                                                )
                                                if self._any_healthy_backend():
                                                    stream_error = True
                                                    done = True
                                                    break
                                            # No healthy backends — skip the error chunk, let terminal error handle it
                                            stream_error = True
                                            done = True
                                            break
                                        events = translator.translate_stream_chunk(chunk)
                                        # Buffer finish events to detect empty responses before writing
                                        if self._chunk_has_finish_reason(chunk):
                                            last_usage = chunk.get("usage")
                                            finish_events.extend(events)
                                        else:
                                            for event in events:
                                                await sr.write(event.encode())
                                                events_emitted = True
                                                _request_emitted = True
                                    if done:
                                        break

                        # Flush remaining buffer
                        if not done and line_buffer:
                            line = line_buffer.decode("utf-8", errors="replace").strip()
                            if line.startswith("data: "):
                                # KBR-232: same conversion as the main loop above.
                                upstream_lines = (
                                    [
                                        converted.decode("utf-8").removesuffix("\n\n")
                                        for converted in stream_converter.feed(f"{line}\n\n".encode())
                                    ]
                                    if stream_converter is not None
                                    else [line]
                                )
                                for line in upstream_lines:
                                    data_str = line[6:]
                                    if data_str.strip() != "[DONE]":
                                        try:
                                            chunk = json.loads(data_str)
                                            events = translator.translate_stream_chunk(chunk)
                                            if self._chunk_has_finish_reason(chunk):
                                                last_usage = chunk.get("usage")
                                                finish_events.extend(events)
                                            else:
                                                for event in events:
                                                    await sr.write(event.encode())
                                                    events_emitted = True
                                                    _request_emitted = True
                                        except json.JSONDecodeError:
                                            logger.warning("Failed to parse flushed SSE data: %s", data_str[:200])

                        # Handle in-stream error failover
                        if stream_error:
                            if events_emitted:
                                logger.warning("Gemini stream error after client events emitted; not retrying")
                                # KBR-99 (S10): the one silent arm gets its terminal
                                # diagnostic. The route's own KBR-247 convention — a
                                # single `{"error": ...}` SSE data event, then EOF —
                                # is what every sibling exhaustion arm writes; leaving
                                # this arm silent made a Gemini CLI session see the
                                # stream just stop (status="incomplete", no event).
                                # The stream-error cooldown was already charged at
                                # detection; no retry and no failover, per Q14(a).
                                error_payload = {
                                    "error": {
                                        "code": 502,
                                        "message": "Upstream provider sent an error after the response had begun",
                                    }
                                }
                                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before error could be sent")
                                break
                            if attempt < max_attempts - 1:
                                translator.reset()  # F22: clear stale tool buffers
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                # KBR-254: cross-class failover — this branch cannot drive a
                                # custom-transport provider via session.post(...). Re-dispatch into
                                # the custom-transport branch with the failover-selected provider
                                # as its initial selection (no further _select_backend call); the
                                # arm above already reset the translator (F22), so its stale
                                # tool buffers do not leak into the re-entry.
                                if self._active_provider.use_custom_transport:
                                    if _crossings >= _max_crossings:
                                        logger.warning(
                                            "Re-dispatch cap reached (%d crossings, cap %d); "
                                            "not crossing plain → custom",
                                            _crossings, _max_crossings,
                                            )
                                        _cross_cap_hit = True
                                        break
                                    _crossings += 1
                                    # Arm above already reset the translator (F22).
                                    logger.info(
                                        "Re-dispatching plain → custom after transport-class "
                                        "failover (attempt %d, %d crossings)",
                                        attempt + 1, _crossings,
                                        )
                                    _cross_mode_to_custom = True
                                    break
                                url = self._build_upstream_url(cc_request)
                                headers = self._build_upstream_headers(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                logger.info(
                                    "Gemini stream failover: in-stream error, backend attempt %d/%d, switching backend",
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue
                            # No more backends — error already logged, stream continues to end.
                            # KBR-250: break here so the exhausted in-stream error
                            # does not fall through to the empty-response gate below
                            # (the no-finish arm would otherwise write a second
                            # terminal error after the stream ends). The messages
                            # branch has always ended its in-stream-error exhaustion
                            # this way. Gemini did not write a terminal error on this
                            # path before KBR-250 either; the break preserves that.
                            done = True
                            break

                        # Check for empty response. KBR-250 extends the gate with
                        # the no-finish arm (`empty_no_finish`) so a stream whose
                        # upstream produced no finish chunk (zero bytes, [DONE]-only,
                        # or truncated before any chunk) enters the same ladder as
                        # the finish-chunk-empty case. When the ladder exhausts and
                        # the entry was the no-finish arm, write the D4 SSE error
                        # event and let the post-loop write_eof without the
                        # healthy-mark. The `reason: "empty_response"` field is the
                        # D4 discriminator on the Gemini wire (TEST_SUITE.md §11
                        # Q14, KBR-235).
                        #
                        # The post-emission arm (KBR-247, first branch inside the
                        # gate): an upstream that sends an empty finish chunk first
                        # latches `response_was_empty` True at that chunk, and
                        # content arriving after it never recomputes the flag — so
                        # this gate can fire after the request has already written
                        # to the client. Whole-response scoping only rules out the
                        # opposite content-then-empty-finish ordering (pinned by
                        # test_content_then_empty_finish_never_fires_the_empty_gate);
                        # see TEST_SUITE.md §11 Q14. `empty_no_finish` still
                        # requires `not events_emitted` on the current attempt; a
                        # prior attempt's emission is what `_request_emitted`
                        # carries into this gate.
                        empty_no_finish = not finish_events and not events_emitted
                        if (translator.response_was_empty and finish_events) or empty_no_finish:
                            # KBR-247 (§11 Q14(a)): when the empty verdict fires after
                            # the request has already written anything to the client —
                            # content arriving after the empty finish chunk was
                            # written live, since the chunk reset the translator — the
                            # empty ladder must not start a second attempt. Drop the
                            # buffered finish events, emit one terminal error in the
                            # route's own convention (a single `{"error": ...}` SSE
                            # data event, then EOF), and let the agent retry the
                            # turn. No backend is charged: a polite empty reply keeps
                            # the empty ladder's no-quarantine model.
                            if _request_emitted:
                                finish_events.clear()
                                logger.warning(
                                    "Gemini stream empty response after content was emitted; ending the turn"
                                )
                                error_payload = {
                                    "error": {"code": 502, "message": _EMPTY_RESPONSE_AFTER_EMISSION_MESSAGE}
                                }
                                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before error could be sent")
                                break
                            translator.reset()
                            finish_events.clear()
                            if self._backends and self._current_backend_idx >= 0:
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call); the
                                    # arm above already reset the translator (F22), so its stale
                                    # tool buffers do not leak into the re-entry.
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        # Arm above already reset the translator (F22).
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "Gemini stream empty response: attempt %d/%d, switching backend",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                logger.warning(
                                    "All backends returned empty response, emitting fallback",
                                )
                            elif attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.warning(
                                    "Gemini stream empty response: retrying in %.1fs (%d/%d)",
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue
                            else:
                                logger.warning(
                                    "Gemini stream empty response after %d attempts, emitting fallback",
                                    max_attempts,
                                )

                            if empty_no_finish:
                                # D4 exhaustion: no prior emission, every attempt
                                # empty. Write the D4 SSE error event and let the
                                # post-loop write_eof. stream_ok stays False so
                                # the backend is not marked healthy.
                                error_payload = {
                                    "error": {
                                        "code": 502,
                                        "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                        "reason": "empty_response",
                                    }
                                }
                                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug(
                                        "Client disconnected before empty-response exhaustion "
                                        "error could be sent"
                                    )
                                break

                        # Write buffered finish events
                        for event in finish_events:
                            await sr.write(event.encode())
                        self._log_usage(last_usage)
                        stream_ok = True
                        break  # Exit retry loop

            except asyncio.TimeoutError:
                logger.error("Upstream POST timed out after %ds for Gemini stream", _STREAM_READ_TIMEOUT)
                error_payload = {
                    "error": {
                        "code": 504,
                        "message": f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s)",
                    }
                }
                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                try:
                    await sr.write(error_sse.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before timeout error could be sent")
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected during Gemini streaming")
            except Exception as exc:
                logger.exception("Exception in _stream_gemini: %s", exc)
                error_sse = f"data: {json.dumps({'error': {'code': 500, 'message': str(exc)}})}\n\n"
                try:
                    await sr.write(error_sse.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before error could be sent")


            # Dispatch-loop routing (KBR-254). Every plain-POST crossing site
            # ran pre-emission, so a re-dispatch here starts the matching branch
            # on a fresh attempt of the same request.
            if _cross_mode_to_custom:
                continue
            if _cross_cap_hit:
                logger.warning(
                    "Re-dispatch cap reached (%d crossings, cap %d); surfacing "
                    "cross-class exhaustion",
                    _crossings,
                    _max_crossings,
                )
                error_payload = {
                    "error": {
                        "code": 502,
                        "message": (
                            "Upstream backends exhausted (the bridge could not "
                            "land on a usable backend on this request)"
                        ),
                        "reason": "cross_class_exhaustion",
                    }
                }
                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                try:
                    await sr.write(error_sse.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before cap-hit error could be sent")
                break
            break
        try:
            await sr.write_eof()
        except (ConnectionResetError, BrokenPipeError, OSError):
            logger.debug("Client disconnected before stream EOF")
        # Mark backend healthy on success so cooldown resets for next request
        if stream_ok and self._backends and self._current_backend_idx >= 0:
            self._mark_backend_healthy(self._current_backend_idx)
        return sr

    # ── Chat Completions pass-through handler ─────────────────────────────

    async def _request_with_retry(self, cc_request: dict) -> dict:
        # pragma: no mutate block
        """Make an upstream request with automatic retry on errors and empty responses.

        For non-balancing mode (no backends): retries empty responses up to
        len(_EMPTY_RETRY_DELAYS)+1 times with backoff.
        For balancing mode: retries up to N times (where N = number of backends),
        marking failed backends as unhealthy.  Also retries empty responses
        across backends.
        """
        # One window for the whole request, not one per upstream call: these
        # helpers call _make_upstream_request once per backend, and a fresh
        # grace each time would let a request spend 30s per backend.
        grace = TransportGrace()
        if self._backends:
            return await self._request_with_retry_balancing(cc_request, grace)
        return await self._request_with_retry_single(cc_request, grace)

    async def _request_with_retry_single(self, cc_request: dict, grace: TransportGrace) -> dict:
        # pragma: no mutate block
        """Non-balancing retry: retry empty responses with backoff.

        Args:
            cc_request: The request payload in CC format.
            grace: The request's tolerance for upstream connection trouble,
                opened once per request by :meth:`_request_with_retry`.

        Returns:
            The upstream response dict in CC format.
        """
        max_attempts = len(_EMPTY_RETRY_DELAYS) + len(_EMPTY_FINAL_DELAYS) + 1
        for attempt in range(max_attempts):
            cc_response = await self._make_upstream_request(cc_request, grace=grace)
            # A reply with content, or a D3 truncation (KBR-235), ends the ladder here.
            if self._is_non_retryable_reply(cc_response):
                return cc_response
            if attempt < len(_EMPTY_RETRY_DELAYS):
                delay = _EMPTY_RETRY_DELAYS[attempt]
                logger.warning(
                    "Empty upstream response, retrying in %.1fs (%d/%d)",
                    delay,
                    attempt + 1,
                    max_attempts,
                )
                await asyncio.sleep(delay)
            elif attempt < len(_EMPTY_RETRY_DELAYS) + len(_EMPTY_FINAL_DELAYS):
                delay = _EMPTY_FINAL_DELAYS[attempt - len(_EMPTY_RETRY_DELAYS)]
                logger.warning(
                    "Empty upstream response: final retry in %.1fs (%d/%d)",
                    delay,
                    attempt + 1,
                    max_attempts,
                )
                await asyncio.sleep(delay)
        # All retries exhausted — return the empty response
        # (translator will add fallback text)
        logger.warning("Empty upstream response after %d attempts, returning fallback", max_attempts)
        return cc_response

    async def _request_with_retry_balancing(self, cc_request: dict, grace: TransportGrace) -> dict:
        # pragma: no mutate block
        """Balancing retry: failover across backends on errors or empty responses.

        Args:
            cc_request: The request payload in CC format.
            grace: The request's tolerance for upstream connection trouble,
                shared across every backend this request tries.

        Returns:
            The upstream response dict in CC format.
        """
        assert self._backends is not None  # balancing mode only
        n_backends = len(self._backends)
        last_exc: UpstreamError | Exception | None = None
        last_response: dict | None = None
        # F4: Count consecutive 400s — if 2+ backends reject the same body
        # with 400, stop retrying (the request itself is malformed, not
        # backend-specific).  Hash avoids recomputing per attempt.
        import hashlib
        import json as _json

        body_hash = hashlib.sha256(_json.dumps(cc_request, sort_keys=True).encode()).hexdigest()[:12]
        consecutive_400_count = 0
        # KBR-5: True when the most recent attempt ended because re-compaction
        # found nothing left to send. Re-initialised per attempt below; bound here
        # only so the post-loop check is safe when the loop body never runs.
        compaction_exhausted = False
        # KBR-126: how many attempts ran, and how many of them ended because the
        # adapter refused to serialize the request for that backend's model.
        #
        # Counters rather than a flag, because both obvious flag forms are wrong
        # and wrong in opposite directions. Sticky ("any attempt ever refused")
        # lets a refusal become the verdict for a later backend's unrelated
        # transient failure. Per-attempt ("the most recent refused") is merely
        # order-dependent: the same mixed pool succeeds or fails depending on
        # which backend selection happened to try last. The question that
        # actually decides whether the final retry ladder can help is "did
        # *every* attempt refuse" — only then is there no servable backend for a
        # re-selection to find.
        attempts_run = 0
        refusals = 0
        # KBR-328: attempts that ended in the bridge's own bug. Like refusals
        # they park nothing, so when every attempt was one the final ladder's
        # 60 s of sleeps would only re-run the same bug.
        defects = 0
        # KBR-328: Claude Code's startup quota probe gets one attempt on the
        # member the arrival picked. Walking the pool for it is what let one
        # one-token request reach -- and park -- every member.
        quota_probe = _quota_probe.get()
        n_attempts = 1 if quota_probe else n_backends
        # The walk's log lines name what happens next; for the probe that is nothing.
        next_step = "the quota probe stops here" if quota_probe else "trying next"
        retry_step = "the quota probe stops here" if quota_probe else "retrying"

        # FI-8.4: warn once if the request is oversized before the first attempt.
        self._maybe_warn_oversized(cc_request)

        for attempt in range(n_attempts):
            if attempt > 0:
                try:
                    self._select_backend()
                except AllBackendsUnhealthyError:
                    logger.warning("All backends unhealthy (fast-fail), aborting retry loop")
                    break
                self._normalize_model(cc_request)
                self._active_provider.normalize_request(cc_request)

            attempts_run += 1

            # Reset per attempt: the flag must mean "the MOST RECENT attempt
            # ended in compaction exhaustion", never "one ever did". Left
            # sticky, an irreducible conversation on backend A would report as
            # the final verdict for backend B's unrelated 429 — telling the user
            # not to retry a transient failure that retrying would fix.
            #
            # Reset AFTER the `break` above, not before it: an attempt that never
            # started must not clear what the previous one established, or a
            # backend going unhealthy underneath us (from another request) would
            # turn a compaction failure back into the raw upstream error.
            compaction_exhausted = False

            try:
                cc_response = await self._make_upstream_request(cc_request, retry_rate_limit=False, grace=grace)
                # A reply with content, or a D3 truncation (KBR-235), ends the failover loop here.
                if self._is_non_retryable_reply(cc_response):
                    return cc_response
                # Empty response — try next backend
                last_response = cc_response
                logger.info(
                    "Backend attempt %d/%d returned empty response, %s",
                    attempt + 1,
                    n_attempts,
                    next_step,
                )
            except UpstreamError as exc:
                last_exc = exc
                idx = self._current_backend_idx
                # FI-8.4: oversized context-too-large → compact harder and
                # retry SAME backend once, inline.  The upstream returned a
                # legitimate error (not a transport failure), so we do NOT
                # mark unhealthy and do NOT count toward consecutive_400.
                # Gated on ``_is_oversized_request`` because compaction only
                # helps when there's actually content to shrink: a 1261/2013
                # on a small request is a spurious / hard limit error and
                # the right move is immediate failover, not a wasted retry
                # on the same backend.  If the compacted retry also fails,
                # we fall through to the standard path.
                if (
                    exc.status in (400, 413)
                    and BridgeServer._is_context_too_large_error(exc.status, exc.body)
                    and self._is_oversized_request(cc_request)
                ):
                    logger.info(
                        "Backend attempt %d/%d reported context-too-large; compacting tighter "
                        "(factor=0.5) and retrying same backend (no failover, no mark-unhealthy)",
                        attempt + 1,
                        n_attempts,
                    )
                    try:
                        self._compact_with_tighter_budget(cc_request, factor=0.5)
                    except CompactionFailedError:
                        # KBR-5: cannot shrink further for THIS backend's budget.
                        # Fail over instead of giving up: the budget is the
                        # pool's *minimum* context, so a larger-context sibling
                        # may still accept this body unchanged.
                        #
                        # Deliberately no _mark_backend_unhealthy and no
                        # consecutive_400 increment — no second upstream request
                        # was made, so there is no evidence against this backend,
                        # and cooling it down would take the pool offline for
                        # `backend_cooldown` because one conversation was
                        # corrupt. Same policy as the comment above and as
                        # _failure_kind's "oversized is a recovery trigger, not
                        # a cooldown tier".
                        logger.info(
                            "Backend attempt %d/%d: conversation cannot be compacted further; "
                            "failing over without marking the backend unhealthy",
                            attempt + 1,
                            n_attempts,
                        )
                        compaction_exhausted = True
                        continue
                    try:
                        cc_response = await self._make_upstream_request(cc_request, retry_rate_limit=False, grace=grace)
                        # A reply with content, or a D3 truncation (KBR-235), ends the ladder here.
                        if self._is_non_retryable_reply(cc_response):
                            return cc_response
                        last_response = cc_response
                        continue  # empty after compaction → standard next-backend flow
                    except UpstreamError as retry_exc:
                        last_exc = retry_exc  # second failure → fall through to mark-unhealthy
                # An unrecovered signature rejection is the bridge's history, not this backend: don't cool it (M17).
                # Read last_exc, not exc: the compaction retry above may have replaced the error.
                final = last_exc if isinstance(last_exc, UpstreamError) else exc
                if idx >= 0 and not _is_thinking_signature_error(final.status, final.body):
                    if exc.status == 429:
                        failure_kind = "rate_limit"
                    elif isinstance(exc.body, str) and self._is_cloudflare_block(exc.status, exc.body):
                        failure_kind = "cloudflare"
                    elif exc.status in _AUTH_FAILURE_STATUSES:
                        failure_kind = "auth"
                    else:
                        failure_kind = "hard"
                    # §6.1: honor the upstream Retry-After hint on rate limits —
                    # parity with the relay path's parking.
                    hint = exc.retry_after if failure_kind == "rate_limit" else None
                    if hint is not None:
                        logger.debug(
                            "Backend %s sent Retry-After: %ds — parking for the hint",
                            self._backends[idx][2].name,
                            hint,
                        )
                        self._mark_backend_unhealthy(idx, failure_kind=failure_kind, cooldown=hint)
                    else:
                        self._mark_backend_unhealthy(idx, failure_kind=failure_kind)
                # F4: After 2+ backends reject the same body with 400, stop
                # burning healthy backends.  The request itself is bad.
                if exc.status == 400:
                    consecutive_400_count += 1
                    if consecutive_400_count >= 2:
                        logger.warning(
                            "Request body %s rejected by %d backends (400) — "
                            "stopping failover, surfacing error to client",
                            body_hash,
                            consecutive_400_count,
                        )
                        raise last_exc from None
                else:
                    consecutive_400_count = 0
                logger.info(
                    "Backend attempt %d/%d failed (status %d), %s",
                    attempt + 1,
                    n_attempts,
                    exc.status,
                    retry_step,
                )
            except UnsupportedModelError as exc:
                # KBR-126: the adapter refused to build a body for this
                # backend's model. Placed above `except Exception` because it is
                # a ProviderError and would otherwise be marked "hard".
                #
                # Deliberately no _mark_backend_unhealthy — the same reasoning
                # the CompactionFailedError branch above records: no upstream
                # request was made, so there is no evidence against this backend,
                # and cooling it down would take the pool offline for
                # `backend_cooldown` because one profile names a model kitty
                # cannot serve.
                #
                # Still `continue` rather than raise: a balancing pool can mix
                # models across backends, and `_normalize_model` rewrites the
                # model for each one, so a sibling may well be servable.
                # A refusal carries strictly less information than a real
                # upstream status — no `http_status`, no `retry_after` — so it
                # must not displace one a previous attempt recorded.
                if last_exc is None:
                    last_exc = exc
                refusals += 1
                logger.warning(
                    "Backend attempt %d/%d cannot serve this model (%s), %s",
                    attempt + 1,
                    n_attempts,
                    exc,
                    next_step,
                )
            except Exception as exc:
                last_exc = exc
                idx = self._current_backend_idx
                failure_kind = self._provider_error_failure_kind(exc)
                if failure_kind == "defect":
                    defects += 1
                if idx >= 0:
                    self._mark_backend_unhealthy(
                        idx,
                        failure_kind=failure_kind,
                        cooldown=self._retry_after_from_exc(exc),
                    )
                logger.info(
                    "Backend attempt %d/%d failed (%s), %s",
                    attempt + 1,
                    n_attempts,
                    exc,
                    retry_step,
                )
                # Non-streaming twin of the four streaming sites: a
                # custom-transport dispatch failure here is the same silent
                # diagnostic (review 2026-10-29) — the body reaches the DEBUG
                # log where the walk parks the member.
                BridgeServer._log_custom_transport_failure_body(exc)

        # KBR-5: every backend has been tried and at least one found nothing
        # left to send. Raised here, above the final empty-response retries,
        # because those sleep 20s and then re-send the identical oversized body
        # — pure latency for a failure that is already deterministic.
        # KBR-126: mirrors the compaction case immediately below, and for the
        # same reason. The final loop sleeps 20s then 40s and re-sends; a model
        # name is deterministic, so those 60 seconds buy nothing and the loop's
        # own `except Exception` would mark every remaining backend unhealthy on
        # the way through — reinstating the quarantine the handler above exists
        # to prevent.
        # Skip the ladder only when nothing *but* a refusal ever happened. If
        # any attempt did something else — an empty response, a 429 — the ladder
        # may still rescue it, and stealing it is the regression this handler
        # first shipped with. The `last_exc is not None` conjunct narrows the
        # type; it is not a reachable case, since the first refusal assigns it.
        # KBR-328: bridge defects join refusals here -- neither parks, and
        # neither is cured by re-sending the same body after a sleep.
        if (refusals or defects) and refusals + defects == attempts_run and last_exc is not None:
            raise last_exc from None

        # KBR-328: the quota probe ends with its one attempt. The final ladder
        # would select (and could park) further members for it.
        if quota_probe:
            if last_exc is not None:
                raise last_exc
            if last_response is not None:
                return last_response

        if compaction_exhausted:
            # Chained so the upstream rejection that started recovery stays in
            # the traceback for operators; the client still sees only the 400.
            raise CompactionFailedError("no backend could take the compacted conversation") from last_exc

        # Final empty-response retries before fallback
        for final_idx, delay in enumerate(_EMPTY_FINAL_DELAYS, start=1):
            logger.warning(
                "Backend empty response: final retry %d/%d in %.1fs",
                final_idx,
                len(_EMPTY_FINAL_DELAYS),
                delay,
            )
            await asyncio.sleep(delay)
            try:
                self._select_backend()
            except AllBackendsUnhealthyError:
                logger.warning("All backends unhealthy (fast-fail), aborting final retry loop")
                break
            self._normalize_model(cc_request)
            self._active_provider.normalize_request(cc_request)
            try:
                cc_response = await self._make_upstream_request(cc_request, retry_rate_limit=False, grace=grace)
            except UpstreamError as exc:
                last_exc = exc
                idx = self._current_backend_idx
                # Same rule as the loop above: an unrecovered signature rejection cools no backend (M17).
                if idx >= 0 and not _is_thinking_signature_error(exc.status, exc.body):
                    if exc.status == 429:
                        failure_kind = "rate_limit"
                    elif isinstance(exc.body, str) and self._is_cloudflare_block(exc.status, exc.body):
                        failure_kind = "cloudflare"
                    elif exc.status in _AUTH_FAILURE_STATUSES:
                        failure_kind = "auth"
                    else:
                        failure_kind = "hard"
                    # §6.1: preserve a prior 429's retry hint through the final
                    # empty-response ladder instead of reverting to the default.
                    hint = exc.retry_after if failure_kind == "rate_limit" else None
                    if hint is not None:
                        logger.debug(
                            "Backend %s sent Retry-After: %ds — parking for the hint",
                            self._backends[idx][2].name,
                            hint,
                        )
                        self._mark_backend_unhealthy(idx, failure_kind=failure_kind, cooldown=hint)
                    else:
                        self._mark_backend_unhealthy(idx, failure_kind=failure_kind)
                continue
            except UnsupportedModelError as exc:
                # KBR-126: the second mark site. Same reasoning as the failover
                # loop above — nothing was sent, so there is no evidence against
                # this backend — and the ladder may still rescue a sibling that
                # returned an empty response, so this continues rather than
                # raising. As above, a refusal must not displace a real upstream
                # status: losing a 429's `retry_after` to "cannot serve this
                # model" would be a worse answer, not a different one.
                if last_exc is None:
                    last_exc = exc
                continue
            except Exception as exc:
                last_exc = exc
                idx = self._current_backend_idx
                if idx >= 0:
                    failure_kind = self._provider_error_failure_kind(exc)
                    self._mark_backend_unhealthy(
                        idx,
                        failure_kind=failure_kind,
                        cooldown=self._retry_after_from_exc(exc),
                    )
                continue

            # A reply with content, or a D3 truncation (KBR-235), ends the final-retry loop here.
            if self._is_non_retryable_reply(cc_response):
                return cc_response
            last_response = cc_response

        # All attempts exhausted — return last response (translator adds fallback) or propagate error
        if last_exc is not None:
            raise last_exc
        # All backends returned empty — return the empty response
        if last_response is None:
            # Defensive: this function is only entered under `if self._backends:`,
            # so one of last_exc/last_response is always set. Kept so the dict
            # contract every caller relies on cannot be violated silently.
            raise UpstreamError(502, "All backends failed without returning a response")
        return last_response

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        # pragma: no mutate block
        """Handle Chat Completions pass-through requests.

        No translation is needed — the agent sends CC format and the upstream
        also expects CC format.  We only apply model normalization and provider
        normalization.
        """
        exc = await self._select_backend_or_hold(request)
        if exc is not None:
            return self._all_unhealthy_response(exc, style="openai_chat")
        if _is_subscription_provider(self._active_provider):
            return self._subscription_route_rejection(style="openai_chat")
        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            logger.warning("Chat Completions request body exceeded %d bytes", _CLIENT_MAX_SIZE)
            return self._error_response(
                {"error": {"message": "Request body too large", "type": "invalid_request_error"}},
            )
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning("Malformed JSON in Chat Completions API request body: %s", exc)
            return self._error_response(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
            )

        logger.debug("═══ CHAT COMPLETIONS PASS-THROUGH REQUEST ═══")
        logger.debug("Request body: %s", json.dumps(body, indent=2, ensure_ascii=False))

        try:
            _normalize_chat_completions_request(body)
        except InvalidChatCompletionsRequest as exc:
            logger.warning("Malformed Chat Completions API request body: %s", exc)
            return self._error_response(
                {"error": {"code": "invalid_request", "message": str(exc)}},
            )

        cc_request = body
        _normalize_cc_stop(cc_request)
        self._normalize_model(cc_request)
        self._active_provider.normalize_request(cc_request)

        logger.debug("Normalized CC request: %s", json.dumps(cc_request, indent=2, ensure_ascii=False))

        # Truncate oversized tool results before compaction runs
        self._truncate_oversized_tool_results(cc_request)

        # Compact messages before size check
        try:
            self._apply_compaction(cc_request)
        except CompactionFailedError:
            return self._compaction_failed_response(style="openai_chat")

        # P4: Context size guardrail
        size_error = self._check_request_size(cc_request)
        if size_error is not None:
            return size_error

        if cc_request.get("stream"):
            return await self._stream_chat_completions(request, cc_request)

        try:
            cc_response = await self._request_with_retry(cc_request)
        except CompactionFailedError:
            # Must precede `except Exception`. This handler has no outer try, so
            # an uncaught exception would reach _access_log_middleware and become
            # a dialect-less 500.
            return self._compaction_failed_response(style="openai_chat")
        except UpstreamError as exc:
            error_msg = self._translate_upstream_error(exc.status, exc.body)
            return web.json_response(
                {"error": {"message": error_msg, "type": "upstream_error"}},
                status=exc.status,
            )
        except Exception as exc:
            error_msg = self._custom_transport_error_message(exc)
            return web.json_response(
                {"error": {"message": error_msg, "type": "internal_error"}},
                status=500,
            )

        # KBR-300 closed the four non-native cells; KBR-304 dropped the
        # `not use_native_messages` conjunct so native providers on this route
        # hit the same D4 terminal. The empty ladder already walked inside
        # _request_with_retry (its built-in walk); the exhaust of that walk is
        # a defined D4 terminal, not an empty billed turn, and no usage is
        # billed and no backend is marked healthy for a judged-empty completion.
        # The D4 body byte-mirrors KBR-287's Chat Completions streaming D4:
        # ``error.message == _NATIVE_EMPTY_REPLY_MESSAGE``, ``error.type ==
        # "empty_response"`` — verbatim CC carries ``type``, not ``reason``.
        # There is no translate_response on this route (verbatim passthrough),
        # so the gate sits here, before _log_usage and before the verbatim body
        # return. Reasoning-only trade-off (KBR-287/293/297/298) carries over
        # unchanged. Unlike its three siblings this arm does NOT call
        # ``_mark_backend_healthy`` (the CC non-streaming body returns before
        # the healthy-mark site) — recorded so the gate comment doesn't
        # imply symmetry that isn't there.
        if self._is_empty_cc_response(cc_response):
            logger.warning(
                "Chat Completions non-streaming empty response (%s), responding "
                "with the empty-response terminal",
                self._active_provider.provider_type,
            )
            return web.json_response(
                {
                    "error": {
                        "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                        "type": "empty_response",
                    },
                },
                status=502,
            )
        self._log_usage(cc_response.get("usage"))
        # KBR-228 part A: the reply's internal thinking carriage is consumed by
        # the Messages translators; a Chat Completions client gets the CC body
        # verbatim, so the key must not leave with it.  The Responses and
        # Gemini handlers rebuild their replies from known fields and drop it
        # there by construction.
        choices = cc_response.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    choice["message"].pop("_thinking_blocks", None)
        return web.json_response(cc_response)

    async def _stream_chat_completions(
        self,
        request: web.Request,
        cc_request: dict,
    ) -> web.StreamResponse:
        # pragma: no mutate block
        """Stream Chat Completions response via SSE pass-through."""
        logger.debug("═══ STREAM CHAT COMPLETIONS PASS-THROUGH START ═══")

        sr = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                **self._attribution_headers(),
            },
        )
        await sr.prepare(request)

        upstream_status = None
        last_usage: dict | None = None

        # KBR-254: transport-class dispatch loop. Mirrors `_stream_messages` (KBR-249,
        # §5.3 S8/S9 of SYSTEM_DESIGN.md). A streaming branch whose failover selects a
        # provider of the other transport class re-dispatches here so the matching
        # branch drives the response. The hop cap bounds pathological cooldown-expiry
        # ping-pong; mirroring `_stream_messages`'s `(2 * n_backends) + 1` bound.
        _crossings = 0
        _max_crossings = (2 * (len(self._backends) if self._backends else 1)) + 1
        while True:
            _cross_mode_to_custom = False
            _cross_cap_hit = False

            # Custom-transport providers return Responses API SSE but CC clients
            # expect Chat Completions SSE.  Collect, parse, and re-emit.
            if self._active_provider.use_custom_transport:
                cc_request["_resolved_key"] = self._active_key
                cc_request["_provider_config"] = self._active_provider_config
                self._log_backend_selection()

                n_backends = len(self._backends) if self._backends else 1
                # KBR-287: widen the attempt loop from `range(n_backends)` to
                # cover the empty ladder (the plain-POST twin's bound is
                # `(_MAX_RETRIES + 1) * n_backends + len(_EMPTY_FINAL_DELAYS)`
                # because that branch's transport-error ladder bakes its
                # retries into the bound; this branch's transport errors
                # ladder within `n_backends` via the exception path, so its
                # "original" budget is the failover walk and only the empty
                # ladder extends it).
                max_attempts = n_backends + len(_EMPTY_FINAL_DELAYS)
                for attempt in range(max_attempts):
                    # Final-delay prologue mirrors the plain-POST loop's
                    # (grep anchor: "Empty upstream response: final retry
                    # in"): attempts past the original `n_backends` walk
                    # sleep the route's empty-ladder tail before their
                    # upstream call.
                    if attempt >= n_backends:
                        delay = _EMPTY_FINAL_DELAYS[attempt - n_backends]
                        logger.warning(
                            "Empty upstream response on custom transport: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    raw_chunks: list[bytes] = []

                    async def _collect(chunk: bytes, _raw_chunks: list[bytes] = raw_chunks) -> None:
                        _raw_chunks.append(chunk)

                    try:
                        await self._active_provider.stream_request(cc_request, _collect)
                    except Exception as exc:
                        logger.warning("Custom-transport stream failed: %s", exc)
                        BridgeServer._log_custom_transport_failure_body(exc)
                        if self._backends and self._current_backend_idx >= 0:
                            kind = self._provider_error_failure_kind(exc)
                            self._mark_backend_unhealthy(
                                self._current_backend_idx,
                                failure_kind=kind,
                                cooldown=self._retry_after_from_exc(exc),
                            )
                            if self._any_healthy_backend(require_streaming=True) and attempt < n_backends - 1:
                                try:
                                    self._select_backend(require_streaming=True)
                                except AllBackendsUnhealthyError as all_unhealthy:
                                    logger.warning(
                                        "All streaming backends unhealthy (fast-fail), retry_after=%ds",
                                        all_unhealthy.retry_after,
                                    )
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request["_resolved_key"] = self._active_key
                                cc_request["_provider_config"] = self._active_provider_config
                                logger.info(
                                    "Custom-transport failover: attempt %d/%d (%s), switching backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                continue
                            # No custom-transport backend healthy — try cross-mode failover to standard backend
                            if self._any_healthy_backend() and attempt < n_backends - 1:
                                try:
                                    self._select_backend()
                                except AllBackendsUnhealthyError:
                                    logger.warning("Cross-mode failover: all backends unhealthy")
                                    break
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                cc_request.pop("_original_body", None)
                                logger.info(
                                    "Cross-mode failover: attempt %d/%d (%s), switching to standard backend",
                                    attempt + 1,
                                    n_backends,
                                    exc,
                                )
                                break
                        error_status, error_type = self._map_provider_error(exc)
                        upstream_status = error_status
                        error_payload = {
                            "error": {"message": str(exc), "type": error_type},
                        }
                        try:
                            await sr.write(f"data: {json.dumps(error_payload)}\n\n".encode())
                            await sr.write(b"data: [DONE]\n\n")
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before error event")
                        break
                    else:
                        raw_bytes = b"".join(raw_chunks)
                        if hasattr(self._active_provider, "parse_stream_to_cc_response"):
                            cc_response = self._active_provider.parse_stream_to_cc_response(raw_bytes)
                        else:
                            from kitty.providers.openai_subscription import OpenAISubscriptionAdapter

                            cc_response = OpenAISubscriptionAdapter._parse_sse_to_response(raw_bytes)

                        # Re-emit as Chat Completions SSE stream
                        response_id = cc_response.get("id", "chatcmpl-sub")
                        created = cc_response.get("created", 0)
                        model = cc_response.get("model", "")

                        # KBR-287: judge-first hold. The branch parses the
                        # whole upstream response before any write, so the
                        # plain-POST hold's incremental state has no unknown
                        # future to buffer against; a single up-front verdict
                        # through the shared predicate produces the same wire
                        # bytes the plain-POST hold walk does (order preserved
                        # because the branch only writes if the verdict is
                        # True). The D5 ``MAX_HELD_BYTES`` cap and the
                        # non-JSON fail-open are satisfied by construction:
                        # no synthesised line is withheld across writes, and
                        # the only held class (role/finish/``[DONE]``) is
                        # bounded by the synthesised line size — well under
                        # the 10 MiB cap. The classifier widening KBR-285
                        # owns is consumed here at the same predicate the
                        # plain-POST twin uses, so both branches move in
                        # lockstep at one call site.
                        payloads: list[dict | None] = []
                        lines: list[bytes] = []

                        def _cc_record(
                            delta: dict,
                            fin: str | None = None,
                            usage: dict | None = None,
                            _response_id: str = response_id,
                            _created: int = created,
                            _model: str = model,
                        ) -> bytes:
                            """Record one synthesised chunk (payload + line).

                            Args:
                                delta: The chunk's ``choices[0].delta``.
                                fin: The chunk's ``finish_reason``.
                                usage: The chunk's ``usage`` block, when
                                    the branch carries one.
                                _response_id: The response id captured
                                    from the parsed ``cc_response``.
                                _created: The created timestamp captured
                                    from the parsed ``cc_response``.
                                _model: The model name captured from the
                                    parsed ``cc_response``.

                            Returns:
                                The encoded ``data:`` line — the same
                                bytes the previous unconditional-write path
                                emitted.
                            """
                            payload: dict = {
                                "id": _response_id,
                                "object": "chat.completion.chunk",
                                "created": _created,
                                "model": _model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                            }
                            if usage is not None:
                                payload["usage"] = usage
                            line = f"data: {json.dumps(payload)}\n\n".encode()
                            payloads.append(payload)  # noqa: B023
                            lines.append(line)  # noqa: B023
                            return line

                        choice = (cc_response.get("choices") or [{}])[0]
                        msg = choice.get("message", {})
                        finish_reason = choice.get("finish_reason", "stop")

                        # First chunk: role + content/tool_calls start
                        first_delta: dict = {"role": "assistant", "content": None}
                        if msg.get("content"):
                            first_delta["content"] = ""
                        if msg.get("tool_calls"):
                            first_delta["tool_calls"] = [
                                {
                                    "index": i,
                                    "id": tc.get("id", f"call_{i}"),
                                    "type": "function",
                                    "function": {"name": tc["function"]["name"], "arguments": ""},
                                }
                                for i, tc in enumerate(msg["tool_calls"])
                            ]
                        _cc_record(first_delta)
                        if msg.get("content"):
                            _cc_record({"content": msg["content"]})
                        for i, tc in enumerate(msg.get("tool_calls", [])):
                            args = tc.get("function", {}).get("arguments", "")
                            if args:
                                _cc_record(
                                    {"tool_calls": [{"index": i, "function": {"arguments": args}}]},
                                )
                        _cc_record({}, fin=finish_reason, usage=cc_response.get("usage"))
                        payloads.append(None)
                        lines.append(b"data: [DONE]\n\n")

                        carries = any(
                            payload is not None and _cc_chunk_carries_content(payload) for payload in payloads
                        )
                        if carries:
                            try:
                                # ``synth_line``, not ``line``: the name
                                # ``line`` is a *str* in the plain-POST
                                # branch's SSE loops below (same function
                                # scope), and rebinding it as bytes here
                                # breaks mypy's inference for those loops.
                                for synth_line in lines:
                                    await sr.write(synth_line)
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected during custom-transport emit")
                            # Usage log-on-release: the branch parses
                            # atomically, so usage is fully known regardless
                            # of client state — and the plain-POST
                            # never-log-on-disconnect is a structural
                            # consequence of incremental arrival there, not
                            # a policy to copy.
                            self._log_usage(cc_response.get("usage"))
                            break
                        # Empty attempt: ladder. Mirrors the plain-POST
                        # empty arm (grep anchor: "Check for empty response
                        # (pass-through: no content bytes written)") — one
                        # class-agnostic
                        # ``_select_backend()``; if it lands custom, stay in
                        # this branch and re-attempt; if plain, fall through
                        # to the standard streaming path below (the
                        # custom→plain crossing is uncapped like the
                        # exception path's arm and bounded by the reverse
                        # direction's ``(2 * n_backends) + 1`` cap on
                        # plain→custom crossings). Pool-less mode falls
                        # straight to the exponential backoff retry; ladder
                        # exhaustion emits the route's ``empty_response``
                        # D4 terminal, uniform with the plain twin (the
                        # ticket's ``cross_class_exhaustion`` wording is
                        # deliberately corrected here — see SYSTEM_DESIGN §5.4
                        # for the discriminator-contract reasoning).
                        if self._backends and self._current_backend_idx >= 0:
                            if self._any_healthy_backend() and attempt < max_attempts - 1:
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                if self._active_provider.use_custom_transport:
                                    # Stay custom: refresh the custom keys
                                    # so the next attempt's stream_request
                                    # finds them.
                                    cc_request["_resolved_key"] = self._active_key
                                    cc_request["_provider_config"] = self._active_provider_config
                                    logger.info(
                                        "CC stream empty response on custom transport: "
                                        "re-selecting custom backend, attempt %d/%d",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                                # Cross to plain: the branch's fall-through
                                # idiom (the check at the bottom of this
                                # while-pass routes the plain provider into
                                # the standard streaming path).
                                cc_request.pop("_resolved_key", None)
                                cc_request.pop("_provider_config", None)
                                cc_request.pop("_original_body", None)
                                logger.info(
                                    "CC stream empty response: crossing custom → plain, attempt %d/%d",
                                    attempt + 1,
                                    max_attempts,
                                )
                                break
                        elif attempt < max_attempts - 1:
                            delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                            logger.warning(
                                "CC stream empty response on custom transport: retrying in %.1fs (%d/%d)",
                                delay,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            "CC stream empty response after %d attempts on custom transport, emitting terminal error",
                            max_attempts,
                        )
                        error_payload = {
                            "error": {
                                "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                "type": "empty_response",
                            }
                        }
                        try:
                            await sr.write(f"data: {json.dumps(error_payload)}\n\n".encode())
                            await sr.write(b"data: [DONE]\n\n")
                        except (ConnectionResetError, BrokenPipeError, OSError):
                            logger.debug("Client disconnected before empty-response exhaustion error could be sent")
                        break

                cc_request.pop("_resolved_key", None)
                cc_request.pop("_provider_config", None)
                # If cross-mode failover switched to a non-custom-transport provider,
                # fall through to the standard streaming path below.
                if not self._active_provider.use_custom_transport:
                    logger.info(
                        "Cross-mode failover: entering standard streaming path with %s",
                        type(self._active_provider).__name__,
                    )
                else:
                    try:
                        await sr.write_eof()
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        logger.debug("Client disconnected before stream EOF")
                    return sr

            try:
                url = self._build_upstream_url(cc_request)
                headers = self._build_upstream_headers(cc_request)
                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                logger.debug("Upstream POST → %s", BridgeServer._debug_url(url))

                stream_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)

                # Retry loop with backend failover for balancing mode
                n_backends = len(self._backends) if self._backends else 1
                _original_max_attempts = (_MAX_RETRIES + 1) * n_backends
                max_attempts = _original_max_attempts + len(_EMPTY_FINAL_DELAYS)
                transport_grace = TransportGrace()
                # A thinking strip gets its attempt back (KBR-238): the loop runs
                # wider by the strip budget and the ordinal is corrected below, so
                # strips never pull the empty-response schedule forward.
                strip_body: dict | None = None
                strip_count = 0
                strip_retries = 0
                # KBR-256: compact-and-retry budget — one recovery per attempt ordinal,
                # at most n_backends per request (parity with the non-streaming ladder,
                # where each backend gets one inline recovery). `last_recovery_attempt`
                # blocks a second recovery on the compacted re-POST's own attempt: a
                # second 413 there is the standard mark-unhealthy arm's input, not
                # another recovery.
                recovery_retries = 0
                last_recovery_attempt: int | None = None
                for raw_attempt in range(max_attempts + _MAX_THINKING_STRIPS + n_backends):
                    attempt = raw_attempt - strip_retries - recovery_retries
                    # The extra iterations exist only to give strips back. Without
                    # this the loop could run past the last real attempt — a
                    # `continue` that does not check `attempt` (the tool_use
                    # format fallback) would then index off the end of
                    # _EMPTY_FINAL_DELAYS. Ending here keeps the pre-strip
                    # invariant: at most `max_attempts` real attempts.
                    if attempt >= max_attempts:
                        break
                    if attempt >= _original_max_attempts:
                        delay = _EMPTY_FINAL_DELAYS[attempt - _original_max_attempts]
                        logger.warning(
                            "Empty upstream response: final retry in %.1fs (%d/%d)",
                            delay,
                            attempt + 1,
                            max_attempts,
                        )
                        await asyncio.sleep(delay)
                    # Reset stream state for each retry attempt
                    line_buffer = bytearray()  # F23+F24: byte-based buffering
                    done = False
                    stream_error = False
                    has_content = False
                    chunk_count = 0
                    # A Messages-wire upstream speaks Anthropic SSE, which no Chat
                    # Completions client can read: each line is converted before the
                    # per-line logic (KBR-232).  Re-created per attempt so a failover
                    # onto a Chat Completions-wire backend re-evaluates the gate.
                    stream_converter = self._stream_converter_for(cc_request)
                    # KBR-248: pre-emission hold, widened to the whole route by
                    # KBR-276. A first chunk that carries no content — the
                    # converter's ``message_start`` role chunk, or a raw
                    # Chat Completions upstream's own role chunk — used to set
                    # ``has_content`` and permanently disarm the empty-response
                    # ladder below; this hold buffers the role chunk, the
                    # finish chunk, and ``[DONE]`` until a content-bearing delta
                    # arrives, mirroring KBR-155's ``PreambleHold`` for the
                    # native Messages passthrough. KBR-248 gated the hold on
                    # ``stream_converter is not None`` and deliberately left the
                    # raw-CC upstreams' skeleton behaviour alone; KBR-276
                    # removed the gate, so a content-less completion — one the
                    # classifier judges content-free
                    # (``_cc_chunk_carries_content``) — from any plain-POST
                    # provider is pre-emission and the ladder fires. KBR-285
                    # widened the classifier's set to six shapes (text,
                    # multimodal list, tool calls, legacy ``function_call``,
                    # ``refusal``, reasoning); the translated routes'
                    # translators (Messages, Responses, and Gemini) carry the
                    # widened set too, and the custom-transport branch judges
                    # its synthesis through the same predicate (KBR-287).
                    # Capped at ``MAX_HELD_BYTES`` (D5): an upstream
                    # that trickles empty-content deltas forever must not grow
                    # ``held`` without limit.
                    held: list[bytes] = []
                    held_bytes = 0

                    async def _hold_or_write(
                        translated: bytes, *, carries: bool
                    ) -> None:
                        """KBR-248: write, hold, or release one translated SSE line.

                        Closes over the per-attempt state so all six write
                        sites (main and flush twin × ``[DONE]``/forward/
                        non-JSON) share one rule. The non-JSON sites run
                        ``carries=True`` so the hold fails open (D5) and the
                        held preamble flushes ahead of unknowable content
                        rather than being stranded. KBR-276 removed the
                        converter gate, so every upstream — a converted
                        Messages-wire one and a raw Chat Completions one
                        alike — holds non-content lines until the first
                        content-bearing line, flushing the held preamble
                        ahead of it so a content-bearing stream is
                        byte-identical to the pre-hold wire output. Write
                        errors propagate to the enclosing disconnect
                        handlers, as every write on this route does
                        (KBR-183/Q14(a): a write that reached the socket
                        ends the retry story).

                        Args:
                            translated: One line the per-event translator
                                yielded for this raw line, already encoded.
                            carries: ``True`` when the chunk carries content
                                (text, tool_calls, or reasoning_content).
                        """
                        # KBR-248: the closure binds ``held`` from the
                        # attempt-loop prologue so the per-attempt state stays
                        # local to one attempt. The B023 silences below are
                        # load-bearing for the same reason as the KBR-249
                        # closures (``start_events`` and friends) — the
                        # closure is re-defined every attempt, so it captures
                        # the current iteration's state, not a stale one.
                        nonlocal has_content, held_bytes
                        # Post-emission: write through.
                        if has_content:  # noqa: B023
                            has_content = True
                            await sr.write(translated)
                            return
                        # Pre-emission, content-bearing: flush the held
                        # preamble ahead of it so wire order is preserved.
                        if carries:
                            for held_line in held:  # noqa: B023
                                await sr.write(held_line)
                            held.clear()  # noqa: B023
                            has_content = True
                            await sr.write(translated)
                            return
                        # Pre-emission, non-content line: hold until first
                        # content.
                        held.append(translated)  # noqa: B023
                        held_bytes += len(translated)
                        # D5: bound the hold rather than grow it without limit.
                        # Note: unlike ``PreambleHold``, which caps the raw
                        # upstream bytes fed to ``feed()``, this cap bounds the
                        # *translated* lines the route wrote — same constant,
                        # a related but not identical quantity.
                        if held_bytes > MAX_HELD_BYTES:
                            for held_line in held:  # noqa: B023
                                await sr.write(held_line)
                            held.clear()  # noqa: B023
                            held_bytes = 0
                            has_content = True
                    upstream = await self._open_upstream_stream(
                        url, upstream_body, headers, stream_timeout, transport_grace
                    )
                    async with upstream:
                        upstream_status = upstream.status
                        logger.debug("Upstream response status: %d", upstream.status)

                        if upstream.status not in (200, 201):
                            error_body = await upstream.text()

                            # Cloudflare challenge — never retryable, abort immediately
                            if self._is_cloudflare_block(upstream.status, error_body):
                                _log_cloudflare_block(upstream.status, error_body)
                                error_msg = self._translate_upstream_error(upstream.status, error_body)
                                error_sse = (
                                    f"data: {json.dumps({'error': {'message': error_msg, 'type': 'upstream_error'}})}"
                                    "\n\n"
                                )
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before Cloudflare error event")
                                if self._backends and self._current_backend_idx >= 0:
                                    self._mark_backend_unhealthy(self._current_backend_idx, failure_kind="cloudflare")
                                break

                            logger.error("Upstream error %d: %s", upstream.status, error_body)

                            # Native-passthrough tool_use format mismatch — convert
                            # to CC and retry the same backend.
                            if (
                                _is_tool_use_format_error(upstream.status, error_body)
                                and cc_request.get("_native_messages_request")
                                and _has_tool_use_blocks(cc_request)
                            ):
                                logger.warning(
                                    "tool_use format mismatch (status %d) — converting to CC and retrying same backend",
                                    upstream.status,
                                )
                                cc_request = _convert_native_to_cc_format(cc_request)
                                cc_request["_native_messages_request"] = False
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                url = self._build_upstream_url(cc_request)
                                headers = self._build_upstream_headers(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                continue

                            # A signature the API will not verify is the bridge's history, not a sick
                            # backend: strip the broken thinking and retry the same backend
                            # (KBR-238; scope addition on KBR-232).  Strips are counted per
                            # serialized body, so a failover's rebuilt body starts over.
                            strips_done = strip_count if strip_body is upstream_body else 0
                            if (
                                attempt < max_attempts - 1
                                and _is_thinking_signature_error(upstream.status, error_body)
                                and _recover_rejected_thinking(upstream_body, error_body, strips_done)
                            ):
                                strip_body, strip_count = upstream_body, strips_done + 1
                                strip_retries = min(strip_retries + 1, _MAX_THINKING_STRIPS)
                                logger.warning(
                                    "Backend rejected a thinking signature (status %d) — stripped thinking "
                                    "and retrying the same backend (strip %d, attempt %d/%d)",
                                    upstream.status,
                                    strip_count,
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue

                            # KBR-256: an oversized 413 on a pre-byte streaming attempt
                            # recovers exactly like the non-streaming M6 path — compact
                            # tighter and retry the same backend. Streaming previously
                            # fell through to the mark-unhealthy + failover arm, cooling
                            # down a healthy backend for a conversation that is too big
                            # and never attempting the recovery the M6 row documents.
                            # The Chat Completions handler prepares ``sr`` eagerly, so
                            # the pre-byte gate is the *position* of this block (before
                            # the mark-unhealthy arm, in the status-error branch which
                            # reads no body content): any client write terminates the
                            # attempt loop (KBR-183/Q14(a)), so a 413 is structurally
                            # pre-emission. The block's position is itself part of the
                            # contract.
                            if (
                                attempt < max_attempts - 1
                                and upstream.status in (400, 413)
                                and recovery_retries < n_backends
                                and last_recovery_attempt != attempt
                                and BridgeServer._is_context_too_large_error(upstream.status, error_body)
                                and self._is_oversized_request(cc_request)
                            ):
                                logger.info(
                                    "CC stream attempt %d/%d reported context-too-large; "
                                    "compacting tighter (factor=0.5) and retrying same backend "
                                    "(no failover, no mark-unhealthy)",
                                    attempt + 1,
                                    max_attempts,
                                )
                                try:
                                    self._compact_with_tighter_budget(cc_request, factor=0.5)
                                except CompactionFailedError:
                                    # KBR-5 parity: cannot shrink further for THIS backend's
                                    # budget. Fail over without marking — no second upstream
                                    # request was made against the compacted body, so there
                                    # is no evidence against this backend, and the pool's
                                    # minimum context means a larger-context sibling may
                                    # still accept it.
                                    logger.info(
                                        "CC stream attempt %d/%d: conversation cannot be "
                                        "compacted further; failing over without marking the "
                                        "backend unhealthy",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    if (
                                        self._backends
                                        and self._current_backend_idx >= 0
                                        and self._any_healthy_backend()
                                    ):
                                        self._select_backend()
                                        self._normalize_model(cc_request)
                                        self._active_provider.normalize_request(cc_request)
                                        # KBR-249 cross-class re-dispatch — pass-through: no
                                        # translator to reset; per-attempt buffers are
                                        # re-initialised by the attempt-loop prologue.
                                        if self._active_provider.use_custom_transport:
                                            if _crossings >= _max_crossings:
                                                logger.warning(
                                                    "Re-dispatch cap reached (%d crossings, cap %d); "
                                                    "not crossing plain → custom",
                                                    _crossings, _max_crossings,
                                                )
                                                _cross_cap_hit = True
                                                break
                                            _crossings += 1
                                            logger.info(
                                                "Re-dispatching plain → custom after transport-class "
                                                "failover (attempt %d, %d crossings)",
                                                attempt + 1, _crossings,
                                            )
                                            _cross_mode_to_custom = True
                                            break
                                        url = self._build_upstream_url(cc_request)
                                        headers = self._build_upstream_headers(cc_request)
                                        upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                        continue
                                    # Nowhere to fail over to — surface the upstream error
                                    # directly. The mark-unhealthy arm below must not run: the
                                    # 413 is the conversation's fault, not the backend's (the
                                    # non-streaming fallback never marks).
                                    logger.error("Upstream error %d: %s", upstream.status, error_body)
                                    error_msg = self._translate_upstream_error(upstream.status, error_body)
                                    error_payload = {
                                        "error": {"message": error_msg, "type": "upstream_error"}
                                    }
                                    error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                    try:
                                        await sr.write(error_sse.encode())
                                    except (ConnectionResetError, BrokenPipeError, OSError):
                                        logger.debug("Client disconnected before upstream error could be sent")
                                    break
                                else:
                                    # Compaction succeeded — re-POST the same backend with the
                                    # compacted body. The counter gives the attempt back
                                    # (thinking-strip shape), so this re-POST does not consume
                                    # the failover budget. If the re-POST 413s again, the
                                    # `last_recovery_attempt` guard routes it to the standard
                                    # mark-unhealthy arm (second-413 parity with the
                                    # non-streaming path).
                                    recovery_retries = min(recovery_retries + 1, n_backends)
                                    last_recovery_attempt = attempt
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    continue

                            # In balancing mode: mark unhealthy and try next backend for ANY error —
                            # except a signature rejection recovery could not fix: that history fails
                            # on every member alike, so it surfaces without cooling a backend (M17).
                            if (
                                self._backends
                                and self._current_backend_idx >= 0
                                and not _is_thinking_signature_error(upstream.status, error_body)
                            ):
                                kind = (
                                    "auth"
                                    if upstream.status in _AUTH_FAILURE_STATUSES
                                    else ("rate_limit" if upstream.status == 429 else "hard")
                                )
                                self._mark_backend_unhealthy(self._current_backend_idx, failure_kind=kind)
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call).
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        # Pass-through: no translator to reset. Per-attempt buffers
                                        # (line_buffer/done/has_content/chunk_count/stream_converter/
                                        # held/held_bytes)
                                        # are re-initialised by the attempt-loop prologue, so a fresh
                                        # raw_attempt=0 iteration is enough.
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "CC stream failover: attempt %d/%d (status %d), switching backend",
                                        attempt + 1,
                                        max_attempts,
                                        upstream.status,
                                    )
                                    continue
                            elif self._should_retry_stream(upstream.status, error_body) and attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.debug(
                                    "Upstream %d, retrying in %.1fs (%d/%d)",
                                    upstream.status,
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue

                            # No healthy backends left or non-balancing mode — surface error to agent
                            error_msg = self._translate_upstream_error(upstream.status, error_body)
                            error_sse = (
                                f"data: {json.dumps({'error': {'message': error_msg, 'type': 'upstream_error'}})}\n\n"
                            )
                            try:
                                await sr.write(error_sse.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected before upstream error could be sent")
                            break

                        # Success path — line-buffered SSE pass-through stream
                        async for chunk_bytes in upstream.content:
                            try:
                                if done:
                                    break
                                chunk_count += 1
                                try:
                                    complete_lines = _append_sse_chunk(line_buffer, chunk_bytes)
                                except ValueError as exc:
                                    # F24: abort stream on unbounded line growth
                                    logger.error("SSE line exceeded maximum buffer size")
                                    _err = {"error": {"message": str(exc), "type": "upstream_error"}}
                                    error_sse = f"data: {json.dumps(_err)}\n\n"
                                    try:
                                        await sr.write(error_sse.encode())
                                    except (ConnectionResetError, BrokenPipeError, OSError):
                                        logger.debug("Client disconnected before overflow error could be sent")
                                    stream_error = True
                                    done = True
                                    break
                                for line in complete_lines:
                                    if not line:
                                        continue
                                    if not line.startswith("data: "):
                                        # Non-data SSE fields (event:, id:, retry:) not used by CC providers
                                        continue
                                    # KBR-232: on a Messages-wire upstream the line is an
                                    # Anthropic event; the converter's output lines re-enter
                                    # the same body below and are never re-fed to it.
                                    upstream_lines = (
                                        [
                                            converted.decode("utf-8").removesuffix("\n\n")
                                            for converted in stream_converter.feed(f"{line}\n\n".encode())
                                        ]
                                        if stream_converter is not None
                                        else [line]
                                    )
                                    for line in upstream_lines:
                                        data_str = line[6:]
                                        if data_str.strip() == "[DONE]":
                                            raw_line_bytes = f"{line}\n\n".encode()
                                            for translated in self._active_provider.translate_upstream_stream_event(
                                                raw_line_bytes
                                            ):
                                                await _hold_or_write(
                                                    translated,
                                                    carries=False,
                                                )
                                            done = True
                                            break
                                        try:
                                            chunk = json.loads(data_str)
                                        except json.JSONDecodeError:
                                            # Non-JSON data line — pass through; the
                                            # content is unknowable, so the hold
                                            # fails open (D5): release any held
                                            # preamble and count the line as content.
                                            raw_line_bytes = f"{line}\n\n".encode()
                                            for translated in self._active_provider.translate_upstream_stream_event(
                                                raw_line_bytes
                                            ):
                                                await _hold_or_write(
                                                    translated,
                                                    carries=True,
                                                )
                                            continue
                                        # Detect in-stream errors
                                        if self._is_upstream_stream_error(chunk):
                                            logger.warning("Upstream sent error in stream chunk: %s", data_str[:500])
                                            if self._backends and self._current_backend_idx >= 0:
                                                cooldown = self._get_stream_error_cooldown(self._current_backend_idx)
                                                self._mark_backend_unhealthy(
                                                    self._current_backend_idx, cooldown=cooldown
                                                )
                                            stream_error = True
                                            done = True
                                            break
                                        # Extract usage for logging
                                        if "usage" in chunk and chunk["usage"] is not None:
                                            last_usage = chunk["usage"]
                                        # Forward non-error chunk. KBR-276
                                        # widened the hold to the whole route:
                                        # a converted Messages-wire chunk and a
                                        # raw Chat Completions chunk alike defer
                                        # their role/finish/``[DONE]`` lines
                                        # until the first content-bearing one.
                                        raw_line_bytes = f"{line}\n\n".encode()
                                        for translated in self._active_provider.translate_upstream_stream_event(
                                            raw_line_bytes
                                        ):
                                            await _hold_or_write(
                                                translated,
                                                carries=_cc_chunk_carries_content(chunk),
                                            )
                                    if done:
                                        break
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected during streaming")
                                break

                        logger.debug("Upstream stream ended. chunks=%d done=%s", chunk_count, done)

                        # Flush remaining buffer (last chunk without trailing \n)
                        if not done and line_buffer:
                            line = line_buffer.decode("utf-8", errors="replace").strip()
                            if line.startswith("data: "):
                                # KBR-232: same conversion as the main loop above.
                                upstream_lines = (
                                    [
                                        converted.decode("utf-8").removesuffix("\n\n")
                                        for converted in stream_converter.feed(f"{line}\n\n".encode())
                                    ]
                                    if stream_converter is not None
                                    else [line]
                                )
                                for line in upstream_lines:
                                    data_str = line[6:]
                                    if data_str.strip() == "[DONE]":
                                        raw_line_bytes = f"{line}\n\n".encode()
                                        for translated in self._active_provider.translate_upstream_stream_event(
                                            raw_line_bytes
                                        ):
                                            await _hold_or_write(
                                                translated,
                                                carries=False,
                                            )
                                    else:
                                        try:
                                            chunk = json.loads(data_str)
                                            if not self._is_upstream_stream_error(chunk):
                                                if "usage" in chunk and chunk["usage"] is not None:
                                                    last_usage = chunk["usage"]
                                                raw_line_bytes = f"{line}\n\n".encode()
                                                for translated in self._active_provider.translate_upstream_stream_event(
                                                    raw_line_bytes
                                                ):
                                                    await _hold_or_write(
                                                        translated,
                                                        carries=_cc_chunk_carries_content(chunk),
                                                    )
                                        except json.JSONDecodeError:
                                            # Non-JSON in the flush twin — same
                                            # D5 fail-open as the main loop:
                                            # release held and write through.
                                            raw_line_bytes = f"{line}\n\n".encode()
                                            for translated in self._active_provider.translate_upstream_stream_event(
                                                raw_line_bytes
                                            ):
                                                await _hold_or_write(
                                                    translated,
                                                    carries=True,
                                                )
                            line_buffer.clear()  # Buffer consumed

                        # Handle in-stream error failover
                        if stream_error:
                            if has_content:
                                # Partial content already sent — retrying would corrupt the stream
                                logger.warning("CC stream error after content emitted; not retrying")
                                error_json = json.dumps(
                                    {
                                        "error": {
                                            "message": "Upstream stream error during response",
                                            "type": "upstream_error",
                                        }
                                    }
                                )
                                error_sse = f"data: {error_json}\n\n"
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before error could be sent")
                                break
                            if not self._backends or not self._any_healthy_backend():
                                # All backends failed or non-balancing — emit clean error and stop
                                error_payload = {
                                    "error": {
                                        "message": "All upstream providers returned errors",
                                        "type": "upstream_error",
                                    }
                                }
                                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                                try:
                                    await sr.write(error_sse.encode())
                                except (ConnectionResetError, BrokenPipeError, OSError):
                                    logger.debug("Client disconnected before upstream error could be sent")
                                break
                            if attempt < max_attempts - 1:
                                self._select_backend()
                                self._normalize_model(cc_request)
                                self._active_provider.normalize_request(cc_request)
                                # KBR-254: cross-class failover — this branch cannot drive a
                                # custom-transport provider via session.post(...). Re-dispatch into
                                # the custom-transport branch with the failover-selected provider
                                # as its initial selection (no further _select_backend call).
                                if self._active_provider.use_custom_transport:
                                    if _crossings >= _max_crossings:
                                        logger.warning(
                                            "Re-dispatch cap reached (%d crossings, cap %d); "
                                            "not crossing plain → custom",
                                            _crossings, _max_crossings,
                                            )
                                        _cross_cap_hit = True
                                        break
                                    _crossings += 1
                                    # Pass-through: no translator to reset. Per-attempt buffers
                                    # (line_buffer/done/has_content/chunk_count/stream_converter/
                                    # held/held_bytes)
                                    # are re-initialised by the attempt-loop prologue, so a fresh
                                    # raw_attempt=0 iteration is enough.
                                    logger.info(
                                        "Re-dispatching plain → custom after transport-class "
                                        "failover (attempt %d, %d crossings)",
                                        attempt + 1, _crossings,
                                        )
                                    _cross_mode_to_custom = True
                                    break
                                url = self._build_upstream_url(cc_request)
                                headers = self._build_upstream_headers(cc_request)
                                upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                logger.info(
                                    "CC stream in-stream error: attempt %d/%d, switching backend",
                                    attempt + 1,
                                    max_attempts,
                                )
                                continue
                            # Exhausted all attempts — emit error and stop
                            error_payload = {
                                "error": {
                                    "message": "All upstream providers returned errors",
                                    "type": "upstream_error",
                                }
                            }
                            error_sse = f"data: {json.dumps(error_payload)}\n\n"
                            try:
                                await sr.write(error_sse.encode())
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug("Client disconnected before upstream error could be sent")
                            break

                        # Check for empty response (pass-through: no content bytes written)
                        if not has_content:
                            if self._backends and self._current_backend_idx >= 0:
                                if self._any_healthy_backend() and attempt < max_attempts - 1:
                                    self._select_backend()
                                    self._normalize_model(cc_request)
                                    self._active_provider.normalize_request(cc_request)
                                    # KBR-254: cross-class failover — this branch cannot drive a
                                    # custom-transport provider via session.post(...). Re-dispatch into
                                    # the custom-transport branch with the failover-selected provider
                                    # as its initial selection (no further _select_backend call).
                                    if self._active_provider.use_custom_transport:
                                        if _crossings >= _max_crossings:
                                            logger.warning(
                                                "Re-dispatch cap reached (%d crossings, cap %d); "
                                                "not crossing plain → custom",
                                                _crossings, _max_crossings,
                                                )
                                            _cross_cap_hit = True
                                            break
                                        _crossings += 1
                                        # Pass-through: no translator to reset. Per-attempt buffers
                                        # (line_buffer/done/has_content/chunk_count/stream_converter/
                                        # held/held_bytes)
                                        # are re-initialised by the attempt-loop prologue, so a fresh
                                        # raw_attempt=0 iteration is enough.
                                        logger.info(
                                            "Re-dispatching plain → custom after transport-class "
                                            "failover (attempt %d, %d crossings)",
                                            attempt + 1, _crossings,
                                            )
                                        _cross_mode_to_custom = True
                                        break
                                    url = self._build_upstream_url(cc_request)
                                    headers = self._build_upstream_headers(cc_request)
                                    upstream_body = self._active_provider.translate_to_upstream(cc_request)
                                    logger.info(
                                        "CC stream empty response: attempt %d/%d, switching backend",
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    continue
                            elif attempt < max_attempts - 1:
                                delay = _BACKOFF_BASE * (2 ** (attempt % (_MAX_RETRIES + 1)))
                                logger.warning(
                                    "CC stream empty response: retrying in %.1fs (%d/%d)",
                                    delay,
                                    attempt + 1,
                                    max_attempts,
                                )
                                await asyncio.sleep(delay)
                                continue
                            # KBR-248: the ladder ran dry with nothing on the
                            # wire — every attempt came back content-less and
                            # the hold kept the converted preamble off the
                            # client. Q14 bullet 4 and the sibling routes
                            # (KBR-235/KBR-250) end exhaustion in a terminal
                            # error, not the empty stream; this route's D4
                            # discriminator is ``type`` alone (§5.4, KBR-254).
                            # The held preamble stays discarded and the backend
                            # is not marked healthy: an empty completion is the
                            # failure signal, not a clean one.
                            logger.warning(
                                "CC stream empty response after %d attempts, emitting terminal error",
                                max_attempts,
                            )
                            error_payload = {
                                "error": {
                                    "message": _NATIVE_EMPTY_REPLY_MESSAGE,
                                    "type": "empty_response",
                                }
                            }
                            try:
                                await sr.write(f"data: {json.dumps(error_payload)}\n\n".encode())
                                await sr.write(b"data: [DONE]\n\n")
                            except (ConnectionResetError, BrokenPipeError, OSError):
                                logger.debug(
                                    "Client disconnected before empty-response exhaustion error could be sent"
                                )
                            break
                        self._log_usage(last_usage)
                        # Mark backend healthy on clean stream completion
                        if self._backends and self._current_backend_idx >= 0:
                            self._mark_backend_healthy(self._current_backend_idx)
                        break  # Exit retry loop

            except asyncio.TimeoutError:
                logger.error("Upstream POST timed out after %ds for Chat Completions stream", _STREAM_READ_TIMEOUT)
                error_payload = {
                    "error": {
                        "message": f"Upstream provider timed out ({_STREAM_READ_TIMEOUT}s)",
                        "type": "timeout_error",
                    }
                }
                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                try:
                    await sr.write(error_sse.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before timeout error could be sent")
            except (ConnectionResetError, BrokenPipeError, OSError):
                logger.debug("Client disconnected during Chat Completions streaming")
            except Exception as exc:
                logger.exception("Exception in _stream_chat_completions: %s", exc)
                error_sse = f"data: {json.dumps({'error': {'message': str(exc), 'type': 'internal_error'}})}\n\n"
                try:
                    await sr.write(error_sse.encode())
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before error could be sent")


            # Dispatch-loop routing (KBR-254). Every plain-POST crossing site
            # ran pre-emission, so a re-dispatch here starts the matching branch
            # on a fresh attempt of the same request.
            if _cross_mode_to_custom:
                continue
            if _cross_cap_hit:
                logger.warning(
                    "Re-dispatch cap reached (%d crossings, cap %d); surfacing "
                    "cross-class exhaustion",
                    _crossings,
                    _max_crossings,
                )
                error_payload = {
                    "error": {
                        "message": (
                            "Upstream backends exhausted (the bridge could not "
                            "land on a usable backend on this request)"
                        ),
                        "type": "cross_class_exhaustion",
                    }
                }
                error_sse = f"data: {json.dumps(error_payload)}\n\n"
                try:
                    await sr.write(error_sse.encode())
                    await sr.write(b"data: [DONE]\n\n")
                except (ConnectionResetError, BrokenPipeError, OSError):
                    logger.debug("Client disconnected before cap-hit error could be sent")
                break
            break
        logger.info("Chat Completions stream completed (upstream_status=%s)", upstream_status)
        try:
            await sr.write_eof()
        except (ConnectionResetError, BrokenPipeError, OSError):
            logger.debug("Client disconnected before stream EOF")
        return sr

    # ── Upstream HTTP ─────────────────────────────────────────────────────

    def _normalize_model(self, cc_request: dict) -> None:
        """Override the model name with the profile model, then normalize.

        When the bridge is given a profile model, it replaces whatever model
        the agent sent with the profile model.  This ensures the upstream
        provider always receives the correct model name, regardless of which
        model the agent (e.g. Claude Code) selected internally.
        """
        if self._active_model is not None:
            original = cc_request.get("model")
            cc_request["model"] = self._active_model
            if original != self._active_model:
                logger.debug("Overrode model: %s -> %s", original, self._active_model)

        model = cc_request.get("model")
        if model:
            normalized = self._active_provider.normalize_model_name(model)
            if normalized != model:
                logger.debug("Normalized model: %s -> %s", model, normalized)
            cc_request["model"] = normalized

    def _validate_tool_call_pairing(self, messages: list[dict]) -> list[dict]:
        """Drop tool results whose id has no matching ``tool_use``.

        The upstream rejects requests with code 2013 ("tool call result does
        not follow tool call" / "tool result's tool id ... not found") when a
        tool result references an id that no preceding tool_use declares. This
        can happen when an upstream SSE stream returns an empty/malformed body
        for a tool result, or — for native-passthrough providers — when a
        corrupt conversation contains an orphan tool_result whose tool_use was
        dropped. The atomic-block grouping in ``_compact_messages`` keeps pairs
        together, but a corrupt input can still contain orphans.

        Handles both request formats:
        - Chat Completions: ``assistant(tool_calls)`` + ``role == "tool"``
          messages with ``tool_call_id``.
        - Anthropic native: ``assistant`` content blocks of type ``tool_use``
          + ``user`` messages with ``tool_result`` content blocks carrying
          ``tool_use_id``.

        For a native ``user`` message that mixes a text/image block with an
        orphan ``tool_result``, only the orphan block is stripped and the
        message (with its surviving blocks) is kept; a message left with no
        blocks is dropped entirely. Non-tool messages are otherwise never
        modified or reordered.

        Args:
            messages: Conversation messages to validate.

        Returns:
            Cleaned messages list with orphans removed.
        """
        seen_tool_use_ids: set[str] = set()
        cleaned: list[dict] = []
        dropped: list[str] = []

        for msg in messages:
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict) and tc.get("id"):
                        seen_tool_use_ids.add(tc["id"])
                # Native: tool_use ids live as content blocks.
                seen_tool_use_ids.update(_assistant_native_tool_use_ids(msg))
                cleaned.append(msg)
                continue

            if msg.get("role") == "tool":
                tool_call_id = msg.get("tool_call_id")
                if tool_call_id and tool_call_id in seen_tool_use_ids:
                    cleaned.append(msg)
                else:
                    dropped.append(str(tool_call_id))
                continue

            # Native: a user message may carry tool_result content blocks.
            # Keep matching ones, strip orphans, preserve text/image/etc.
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                content = msg["content"]
                if not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                    cleaned.append(msg)
                    continue
                rebuilt: list[dict] = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tid = block.get("tool_use_id")
                        if tid and tid in seen_tool_use_ids:
                            rebuilt.append(block)
                        else:
                            dropped.append(str(tid))
                    else:
                        rebuilt.append(block)  # text, image, etc. preserved
                if rebuilt:
                    cleaned.append({**msg, "content": rebuilt})
                else:
                    # Every block was an orphan tool_result — drop the message.
                    pass
                continue

            # system and any other role pass through
            cleaned.append(msg)

        if dropped:
            logger.warning(
                "Tool-call pairing: dropped %d orphan tool result(s) with "
                "id(s) not matching any preceding tool_use: %s",
                len(dropped),
                dropped,
            )

        return cleaned

    def _compact_messages(self, messages: list[dict], max_messages_chars: int | None = None) -> list[dict]:
        """Compact message history to prevent upstream context window overflow.

        Applies three strategies in order:
        1. Tool result truncation: Replace large tool outputs with a size notice.
        2. Head+Tail pruning: Keep system prompt + initial messages (head)
           and the most recent messages (tail), dropping the middle.
           Tool-call/result pairs are kept atomic (never split).
        3. Guaranteed-fit fallback: If the result still exceeds the safe budget,
           iteratively drop oldest blocks (head first, then tail front) until
           it fits. System message and at least one tail block are always preserved.

        Args:
            messages: The conversation to compact.
            max_messages_chars: Model-derived budget for the messages list, or
                ``None`` to use the static thresholds.

        Returns:
            The (possibly compacted) messages list.

        Raises:
            CompactionFailedError: When no non-system message survives. Because
                step 3 always keeps a tail block, this happens only when pairing
                validation removes an unpaired tool result — never merely
                because the system prompt is large.
        """
        if not messages:
            return messages

        # F33: Helper to safely serialize messages — returns -1 on TypeError.
        def _safe_size(msgs: list[dict]) -> int:
            try:
                return len(json.dumps(msgs, ensure_ascii=False))
            except (TypeError, ValueError):
                return -1

        original_size = _safe_size(messages)
        if original_size < 0:
            # F33: Non-serializable content — cannot compact, return as-is.
            logger.error(
                "Context compaction: json.dumps failed on original messages (%d msgs) — "
                "returning uncompacted messages. Upstream may reject if too large.",
                len(messages),
            )
            return messages

        compaction_threshold = _COMPACTION_CHAR_THRESHOLD if max_messages_chars is None else max_messages_chars
        guaranteed_max = _COMPACTION_GUARANTEED_MESSAGES_MAX if max_messages_chars is None else max_messages_chars
        if original_size <= compaction_threshold:
            return messages

        # ── Step 1: Truncate large tool results ──────────────────────────
        compacted = []
        for msg in messages:
            # M4 is CC-shape only: the ``role == "tool"`` guard scopes this
            # step to Chat Completions messages; native ``tool_result`` blocks
            # inside a ``role == "user"`` message list are M3's exclusive
            # concern — the unconditional pre-pass that already ran.
            if msg.get("role") == "tool":
                content_len = _tool_result_content_size(msg.get("content"))
                if content_len > _TOOL_RESULT_TRUNCATION_LIMIT:
                    compacted.append(
                        {
                            **msg,
                            "content": f"[Tool output truncated — original size: {content_len:,} chars]",
                        }
                    )
                else:
                    compacted.append(msg)
            else:
                compacted.append(msg)

        size_after_truncation = _safe_size(compacted)
        if size_after_truncation < 0:
            # F33: Non-serializable content in compacted form.
            logger.error(
                "Context compaction: json.dumps failed after tool truncation (%d msgs) — returning original messages.",
                len(compacted),
            )
            return messages
        if size_after_truncation <= compaction_threshold:
            logger.info(
                "Context compaction: tool result truncation reduced size from %d to %d chars (%d messages)",
                original_size,
                size_after_truncation,
                len(compacted),
            )
            return compacted

        # ── Step 2: Group messages into atomic blocks ────────────────────
        # A block is a single message, or:
        #   - CC format:     assistant(tool_calls) + all immediately following
        #                    role=="tool"(result) messages.
        #   - Anthropic      assistant with a tool_use content block + the ONE
        #     native:        immediately following user message that carries the
        #                    matching tool_result block(s). Anthropic puts every
        #                    tool_result for a turn in a single user message, so
        #                    absorbing it keeps the pair atomic and prevents
        #                    head/tail pruning from orphaning a tool_result.
        #     Mutually exclusive with the CC branch: native grouping triggers
        #     only when content is a list containing tool_use blocks; CC
        #     assistants never have such content (they use tool_calls).
        blocks: list[tuple[list[dict], int]] = []  # (messages, total_chars)
        i = 0
        while i < len(compacted):
            block_msgs = [compacted[i]]
            if compacted[i].get("role") == "assistant" and compacted[i].get("tool_calls"):
                # Include all following tool results as one atomic block
                j = i + 1
                while j < len(compacted) and compacted[j].get("role") == "tool":
                    block_msgs.append(compacted[j])
                    j += 1
            elif compacted[i].get("role") == "assistant" and _assistant_native_tool_use_ids(compacted[i]):
                # Native: absorb the single following user(tool_result) message.
                # Do NOT greedily absorb further user messages — a malformed
                # multi-message split is caught by _validate_tool_call_pairing.
                j = i + 1
                if j < len(compacted) and compacted[j].get("role") == "user" and _user_has_tool_result(compacted[j]):
                    block_msgs.append(compacted[j])
            # F33: safely compute block size
            block_size = _safe_size(block_msgs)
            if block_size < 0:
                block_size = sum(len(str(m)) for m in block_msgs)
            blocks.append((block_msgs, block_size))
            i += len(block_msgs)

        # ── Step 3: Identify system blocks (always preserved) ────────────
        system_blocks: list[tuple[list[dict], int]] = []
        remaining_blocks: list[tuple[list[dict], int]] = []
        for block in blocks:
            if not system_blocks and block[0][0].get("role") == "system":
                system_blocks.append(block)
            else:
                remaining_blocks.append(block)

        system_messages = [m for msgs, _ in system_blocks for m in msgs]

        # ── Step 4: Head+Tail pruning on remaining blocks ────────────────
        system_size = sum(s for _, s in system_blocks)
        head_budget = max(0, int(compaction_threshold * 0.2) - system_size)
        tail_budget = compaction_threshold * 0.8

        # Build head: initial context after system messages
        head_blocks: list[tuple[list[dict], int]] = []
        head_size = 0
        for block_msgs, block_size in remaining_blocks:
            if head_size + block_size <= head_budget:
                head_blocks.append((block_msgs, block_size))
                head_size += block_size
            else:
                break

        # Build tail: most recent blocks (respecting min count)
        head_block_ids = {id(msgs) for msgs, _ in head_blocks}
        tail_blocks: list[tuple[list[dict], int]] = []
        tail_size = 0
        min_tail = max(_COMPACTION_TAIL_COUNT, 1)
        for block_msgs, block_size in reversed(remaining_blocks):
            if id(block_msgs) in head_block_ids:
                break
            if len(tail_blocks) >= min_tail and tail_size + block_size > tail_budget:
                break
            tail_blocks.insert(0, (block_msgs, block_size))  # prepend
            tail_size += block_size

        result = list(system_messages)
        for block_msgs, _ in head_blocks:
            result.extend(block_msgs)
        for block_msgs, _ in tail_blocks:
            result.extend(block_msgs)

        result_size = _safe_size(result)
        if result_size < 0:
            result_size = sum(len(str(m)) for m in result)

        # ── Step 5: Guaranteed-fit fallback ──────────────────────────────
        # If still too large, iteratively drop oldest blocks until under budget.
        # Drop head blocks first, then oldest tail blocks (keeping at least 1).
        head_dropped = 0
        tail_dropped = 0
        while result_size > guaranteed_max:
            if head_blocks:
                _, popped_size = head_blocks.pop(0)
                head_dropped += 1
                result_size -= popped_size
            elif len(tail_blocks) > 1:
                _, popped_size = tail_blocks.pop(0)  # drop oldest tail
                tail_dropped += 1
                result_size -= popped_size
            else:
                # Cannot shrink further without losing system or the last tail block
                break

        # Rebuild result from surviving blocks
        result = list(system_messages)
        for block_msgs, _ in head_blocks:
            result.extend(block_msgs)
        for block_msgs, _ in tail_blocks:
            result.extend(block_msgs)

        if head_dropped or tail_dropped:
            budget_met = result_size <= guaranteed_max
            logger.info(
                "Context compaction: guaranteed-fit fallback dropped %d head and %d tail blocks, "
                "reducing messages from %d to %d and size from %d to %d chars (budget %s)",
                head_dropped,
                tail_dropped,
                len(compacted),
                len(result),
                original_size,
                result_size,
                "met" if budget_met else "NOT met — cannot shrink further",
            )
        else:
            logger.info(
                "Context compaction: head+tail pruning reduced messages from %d to %d and size from %d to %d chars",
                len(compacted),
                len(result),
                original_size,
                result_size,
            )

        # Post-condition: every tool result must reference a kept tool_use.
        # Atomic-block grouping keeps pairs together, but a corrupt input
        # can still contain orphans (e.g. an upstream-empty SSE response
        # that the bridge faithfully recorded as a complete tool message).
        result = self._validate_tool_call_pairing(result)

        # F25 + F26: Post-condition — at least one non-system message must
        # survive.  The guaranteed-fit fallback can leave only the system
        # message if all other blocks were dropped and the last remaining
        # tail block (a tool result) was removed by pairing validation.
        # An oversized system message (F26) also triggers this check.
        # Only refuse a conversation THIS METHOD emptied. A request that arrived
        # with nothing but a system message (or nothing at all) was never
        # sendable, and the provider's own rejection is the honest answer —
        # refusing it here would blame the bridge for the agent's malformed
        # request, and would reject `messages: []`, which callers do send.
        non_system = [m for m in result if m.get("role") != "system"]
        if not non_system and any(m.get("role") != "system" for m in messages):
            logger.error(
                "Context compaction: post-condition failed — no non-system message survives "
                "(%d chars). Usually an unpaired tool result was the last surviving turn.",
                result_size,
            )
            # KBR-5: raise rather than substituting a message. Substituting sent
            # the product's name to the provider, which is the one thing the
            # bridge exists not to do. The handler renders a 400 downstream.
            raise CompactionFailedError("compaction left no non-system message")

        return result

    def _get_max_context_chars(self) -> int:
        """Compute the max request size in chars based on model context window.

        For balancing profiles, uses the smallest context across all backends.
        For single backends, uses the model's context window.
        Falls back to _MAX_REQUEST_CHARS when no model info is available.
        The result is capped at _MAX_REQUEST_CHARS (absolute safety limit).
        """
        if self._backends:
            backend_tuples: list[tuple[str, str, dict | None]] = [
                (b[0].provider_type, b[2].model, b[2].provider_config) for b in self._backends
            ]
            context_tokens = get_balancing_min_context_tokens(backend_tuples)
            return min(tokens_to_chars(context_tokens), _MAX_REQUEST_CHARS)

        if self._active_model:
            provider_type = self._active_provider.provider_type
            context_tokens = get_model_context_tokens(
                provider_type,
                self._active_model,
                self._active_provider_config,
            )
            return min(tokens_to_chars(context_tokens), _MAX_REQUEST_CHARS)

        return _MAX_REQUEST_CHARS

    def _truncate_oversized_tool_results(self, cc_request: dict) -> int:
        """Shrink any single oversized tool result in ``cc_request``.

        Runs **before** :meth:`_apply_compaction`, unconditionally. The
        full-request compactor (``_compact_messages``) short-circuits below
        ``_COMPACTION_CHAR_THRESHOLD``, so its internal 50K tool-result
        truncation never fires for large-but-under-threshold requests
        (the exact shape that bloats a resumed conversation to ~280K
        tokens). This pre-pass ensures a single huge old tool result is
        always reduced, in both Chat-Completions
        (``role=="tool"`` string content) and Anthropic-native
        (``role=="user"`` message with ``content`` list of
        ``tool_result`` blocks) formats.

        Args:
            cc_request: The Chat-Completions-shaped request to mutate in place.

        Returns:
            The number of oversized tool results truncated.
        """
        count = 0
        messages = cc_request.get("messages")
        if not messages:
            return 0

        for msg in messages:
            # Chat-Completions: ``role == "tool"`` with string or list-form
            # content. The shared ``_tool_result_content_size`` extractor
            # (KBR-223) measures both shapes.
            if msg.get("role") == "tool":
                content = msg.get("content")
                content_len = _tool_result_content_size(content)
                if content_len > _TOOL_RESULT_TRUNCATION_LIMIT:
                    msg["content"] = (
                        f"[Tool output truncated — original size: {content_len:,} chars]"
                    )
                    count += 1
                continue

            # Anthropic-native: role == "user" with list content carrying
            # ``tool_result`` blocks. Truncate those whose content (string or
            # list of parts) exceeds the limit; non-string (structured)
            # content is measured too via KBR-223's shared extractor, so an
            # oversized structured payload no longer ships untruncated.
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                        continue
                    block_size = _tool_result_content_size(block.get("content"))
                    if block_size > _TOOL_RESULT_TRUNCATION_LIMIT:
                        block["content"] = (
                            f"[Tool output truncated — original size: {block_size:,} chars]"
                        )
                        count += 1

        return count

    def _truncate_oversized_responses_outputs(self, body: dict) -> int:
        # pragma: no mutate block
        """Shrink any oversized ``function_call_output`` string in a Responses body.

        The Responses-route twin of :meth:`_truncate_oversized_tool_results`
        (register row **M3**): on ``openai_subscription`` the adapter builds the
        shipped body from the raw inbound Responses body, so the CC-shape pass
        truncates a copy that never leaves the machine there (KBR-169). Same
        limit, same notice text.

        String and list-form outputs are truncated (KBR-223's shared
        ``_tool_result_content_size`` measure); non-output items
        (``message``, ``reasoning``) are left untouched.

        Args:
            body: The normalized Responses request, mutated in place.

        Returns:
            The number of oversized outputs truncated.
        """
        count = 0
        for item in body.get("input") or []:
            if not (isinstance(item, dict) and item.get("type") == "function_call_output"):
                continue
            output_size = _tool_result_content_size(item.get("output"))
            if output_size > _TOOL_RESULT_TRUNCATION_LIMIT:
                item["output"] = f"[Tool output truncated — original size: {output_size:,} chars]"
                count += 1
        return count

    def _drop_orphan_responses_tool_outputs(self, body: dict) -> int:
        # pragma: no mutate block
        """Drop ``function_call_output`` items whose call was never declared.

        The Responses-route twin of :meth:`_validate_tool_call_pairing`
        (register row **M7**): an orphan output triggers upstream error 2013,
        and on ``openai_subscription`` the CC-shape pass validates a copy that
        never ships (KBR-169). The rule lives in
        :func:`_drop_orphan_response_outputs`; this wrapper applies it to the
        request body and logs what it dropped, as the CC-shape pass does.

        Args:
            body: The normalized Responses request, mutated in place.

        Returns:
            The number of orphan outputs dropped.
        """
        items = body.get("input")
        if not items:
            return 0
        kept, dropped = _drop_orphan_response_outputs(items)
        if dropped:
            body["input"] = kept
            logger.warning(
                "Responses tool-call pairing: dropped %d orphan tool output(s) with "
                "call id(s) not matching any preceding function_call: %s",
                len(dropped),
                dropped,
            )
        return len(dropped)

    def _prune_compacted_responses_input(
        self,
        body: dict,
        pre_compaction_messages: list[dict],
        compacted_messages: list[dict],
        translator: ResponsesTranslator,
    ) -> int:
        # pragma: no mutate block
        """Prune a Responses body's ``input`` to the conversation compaction kept.

        The Responses-route arm of register row **M5** (KBR-169): on
        ``openai_subscription`` the shipped body is built from the raw inbound
        Responses body, so ``_apply_compaction``'s decision must be carried
        back onto it or the wire ships the un-compacted conversation.

        The decision itself is never re-made here — this method consumes the
        compaction that already ran. Survival is matched by message **identity**
        against the pre-compaction snapshot, never by position, so an edited
        message matches nothing and its items are dropped: the failure mode is
        over-compaction, never an unprotected oversized body. Two pieces of
        selection policy do live here, because they exist nowhere else:

        * **Riding items** (``reasoning`` and types the translation skips) are
          owned by the next assistant message,
          :meth:`ResponsesTranslator.walk_input_items` reports the ownership.
        * **Wire-group atomicity**: a run of riding items plus the run of
          ``function_call`` items after it plus the run of
          ``function_call_output`` items after that moves as one group. The
          CC-shape grouper translates each call to its own assistant message
          and can split one wire hop across the pruning boundary; shipping a
          call without its riding reasoning (or leaving a reasoning item
          stranded after its group) is a hard 400 from the Responses API, in
          both directions.

        A final idempotent sweep of the orphan rule drops outputs whose
        declaring call was pruned from an earlier wire group.

        Args:
            body: The normalized Responses request, whose ``input`` is pruned
                in place.
            pre_compaction_messages: The translated message list as it was
                before compaction, shared dicts with ``compacted_messages``.
            compacted_messages: The post-compaction message list.
            translator: The translator that produced the CC request from
                ``body``; its walk supplies the item ownership.

        Returns:
            The number of input items removed.
        """
        items = body.get("input")
        if not items or len(compacted_messages) >= len(pre_compaction_messages):
            return 0

        _, owners = translator.walk_input_items(body)

        def _kind(item: object) -> str:
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "function_call":
                    return "call"
                if item_type == "function_call_output":
                    return "output"
                if item_type == "reasoning" or "role" not in item:
                    return "riding"
            return "message"

        # A message survived iff its exact object is in the compacted list;
        # an item survives iff the message carrying it did.
        survived = {id(m) for m in compacted_messages}
        keep: list[bool] = []
        for owner in owners:
            keep.append(owner is not None and id(pre_compaction_messages[owner]) in survived)

        # Wire-group atomicity: any survivor keeps its whole group.
        def _absorb_hop(start: int) -> int:
            end = start
            while end < len(items) and _kind(items[end]) == "call":
                end += 1
            while end < len(items) and _kind(items[end]) == "output":
                end += 1
            return end

        i = 0
        while i < len(items):
            start_kind = _kind(items[i])
            end = i + 1
            if start_kind == "riding":
                while end < len(items) and _kind(items[end]) == "riding":
                    end += 1
                if end < len(items) and _kind(items[end]) == "call":
                    end = _absorb_hop(end)
            elif start_kind == "call":
                end = _absorb_hop(i)
            if any(keep[g] for g in range(i, end)):
                for g in range(i, end):
                    keep[g] = True
            i = end

        # Final pairing sweep: an output whose call was pruned from an earlier
        # group must not ship either.
        kept, _dropped = _drop_orphan_response_outputs(
            [item for item, kept_flag in zip(items, keep, strict=True) if kept_flag]
        )
        if len(kept) < len(items):
            body["input"] = kept
            logger.info(
                "Responses input pruned to match compaction: %d -> %d items",
                len(items),
                len(kept),
            )
        return len(items) - len(kept)

    @staticmethod
    def _is_oversized_request(cc_request: dict) -> bool:
        # pragma: no mutate block
        """Return True if the request's messages exceed the oversized threshold.

        A soft heuristic (~180K tokens): above this, a high-reasoning /
        long-context request is likely to be truncated or rejected by
        upstreams. Used to emit a preemptive WARNING **and** as the third gate
        on the on-failure auto-compaction retry, alongside the status check and
        ``_is_context_too_large_error`` — see ``_request_with_retry_balancing``.
        Compaction only helps when there is content to shrink, so a
        context-too-large error on a small request fails over instead.

        Args:
            cc_request: The Chat-Completions request to measure. Only its
                ``messages`` are counted; a request without them is never
                oversized.

        Returns:
            ``True`` when the serialized messages exceed
            ``_OVERSIZED_INPUT_THRESHOLD``, ``False`` otherwise — including when
            they cannot be serialized at all.
        """
        messages = cc_request.get("messages")
        if not messages:
            return False
        try:
            return len(json.dumps(messages, ensure_ascii=False)) > _OVERSIZED_INPUT_THRESHOLD
        except (TypeError, ValueError):
            return False

    def _compact_with_tighter_budget(self, cc_request: dict, factor: float = 0.5) -> None:
        """Re-run compaction at a fraction of the model-aware budget.

        Called by the on-failure oversized-recovery path after an upstream
        reports the request is too large. ``factor`` shrinks the normal
        messages budget so the second attempt is materially smaller than
        the first.

        Args:
            cc_request: The Chat-Completions request to compact in place.
            factor: Fraction of the model-aware budget to target (0 < f < 1).

        Raises:
            CompactionFailedError: When the tighter budget leaves no non-system
                message. The caller fails over to the next backend rather than
                retrying this one — see :meth:`_request_with_retry_balancing`.
                Note this method does **not** re-run pairing validation, so it
                relies on ``_compact_messages`` raising for itself.
        """
        if "messages" not in cc_request or factor <= 0:
            return
        non_msg = {k: v for k, v in cc_request.items() if k != "messages"}
        try:
            overhead = len(json.dumps(non_msg, ensure_ascii=False))
        except (TypeError, ValueError):
            overhead = 0
        max_chars = self._get_max_context_chars()
        messages_budget = max(0, int((max_chars - overhead - 10_000) * factor))
        cc_request["messages"] = self._compact_messages(
            cc_request["messages"],
            max_messages_chars=messages_budget,
        )

    def _maybe_warn_oversized(self, cc_request: dict) -> None:
        # pragma: no mutate block
        """Emit a one-time-per-request WARNING if the request is oversized."""
        if self._is_oversized_request(cc_request):
            provider_names = (
                [type(b[0]).__name__ for b in self._backends]
                if self._backends
                else [type(self._active_provider).__name__]
            )
            try:
                size = len(json.dumps(cc_request, ensure_ascii=False))
            except (TypeError, ValueError):
                size = -1
            logger.warning(
                "Request is large (~%d chars) for high-reasoning/long-context providers %s "
                "— may truncate or be rejected; recovery (compaction) will engage if needed",
                size,
                provider_names,
            )

    def _apply_compaction(self, cc_request: dict) -> None:
        """Compact request messages in place before applying request-size guardrails.

        If the request contains a ``messages`` list, this method compacts it
        using ``_compact_messages()``. The compaction budget is reduced to
        account for non-message payload (tools, model, metadata) so that the
        full request fits within ``_MAX_REQUEST_CHARS``.

        Requests without messages are left unchanged.

        ``_compact_messages`` groups ``tool_use``/``tool_result`` pairs
        atomically in BOTH Chat-Completions and Anthropic-native formats, so
        native-passthrough providers (``use_native_messages=True``) no longer
        orphan a ``tool_result`` from its ``tool_use`` during head/tail
        pruning. We emit an INFO signal when a native request is actually
        compacted (the previously-broken path) so operators can confirm the
        native-aware grouping is exercised in production. The static
        ``_COMPACTION_CHAR_THRESHOLD`` is intentionally NOT used as the
        trigger here — real compaction fires on the model-derived
        ``messages_budget`` (often ~600K), well below that 2.8M cap.

        Args:
            cc_request: The Chat-Completions request, compacted in place.

        Raises:
            CompactionFailedError: When compaction, or the final pairing pass,
                removes the last non-system message. Note this is raised *after*
                ``cc_request["messages"]`` has already been replaced, so the
                guarantee it carries is "no upstream request is made", not "the
                request is left untouched". Every caller returns an error
                response immediately.
        """
        if "messages" not in cc_request:
            return

        native = self._active_provider.use_native_messages

        # Snapshot before compaction to detect whether it actually ran.
        pre_messages = cc_request["messages"]
        pre_len = len(pre_messages)

        # Compute the size of the non-message payload (tools, model, etc.)
        # so that messages + overhead stays within _MAX_REQUEST_CHARS.
        non_msg = {k: v for k, v in cc_request.items() if k != "messages"}
        overhead = len(json.dumps(non_msg, ensure_ascii=False))
        # Budget for messages = max request size - overhead (with safety margin)
        max_chars = self._get_max_context_chars()
        messages_budget = max(0, max_chars - overhead - 10_000)  # 10K margin for JSON punctuation

        cc_request["messages"] = self._compact_messages(
            cc_request["messages"],
            max_messages_chars=messages_budget,
        )

        # INFO signal: a native body was actually compacted. The grouping is
        # tool_use/tool_result-aware for both formats, so this no longer
        # orphans pairs — the signal confirms the previously-broken path ran
        # and was handled. The authoritative orphan warning (if any future
        # edge case reintroduces one) comes from _validate_tool_call_pairing.
        if native and len(cc_request["messages"]) != pre_len:
            logger.info(
                "Native passthrough provider (%s) request compacted (%d → %d messages); "
                "tool_use/tool_result pairing preserved by native-aware grouping.",
                type(self._active_provider).__name__,
                pre_len,
                len(cc_request["messages"]),
            )

        # Final safety net: drop any orphan tool_result blocks whose id has no
        # matching tool_use (both CC ``tool`` messages and native ``user``
        # ``tool_result`` content blocks). Compaction's atomic-block grouping
        # keeps well-formed pairs together, but a corrupt input can still slip
        # through. Without this pass the next request would trigger upstream
        # code 2013 ("tool result's tool id ... not found").
        # KBR-5: enforce the post-condition here too. Below the compaction
        # threshold `_compact_messages` short-circuits, so its own check never
        # runs — and the pairing pass below can still empty the conversation.
        # Without this a system-only body would reach the provider.
        had_non_system = any(m.get("role") != "system" for m in cc_request["messages"])
        cc_request["messages"] = self._validate_tool_call_pairing(cc_request["messages"])

        # Scoped to what pairing validation REMOVED, for the same reason as the
        # check in `_compact_messages`: a request that arrived unsendable is the
        # provider's to reject, not the bridge's.
        if had_non_system and not any(m.get("role") != "system" for m in cc_request["messages"]):
            logger.error(
                "Context compaction: pairing validation left no non-system message; "
                "the conversation cannot be sent."
            )
            raise CompactionFailedError("pairing validation left no non-system message")

    def _check_request_size(self, cc_request: dict) -> web.Response | None:
        # pragma: no mutate block
        """Return a 400 error if the translated request exceeds the safe size limit.

        Returns None if the request is within limits, or a json_response to return
        immediately if it's too large.
        """
        request_size = len(json.dumps(cc_request, ensure_ascii=False))
        max_chars = self._get_max_context_chars()
        if request_size > max_chars:
            logger.warning(
                "Request body size %d chars exceeds safe limit (%d) — rejecting",
                request_size,
                max_chars,
            )
            return self._error_response(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            f"Request too large ({request_size / 1024:.0f} KB). "
                            "The conversation context has grown beyond what the upstream provider can handle, "
                            "even after automatic compaction. "
                            "Use /clear to reset the conversation context."
                        ),
                    },
                },
            )
        return None

    def _build_client_session(self, *, proxied: bool) -> aiohttp.ClientSession:
        # pragma: no mutate block
        """Construct an upstream HTTP session.

        Args:
            proxied: Whether the session routes through the egress proxy.

        Returns:
            A configured :class:`aiohttp.ClientSession`.
        """
        # LLM calls can be very long (large context, extended thinking).
        # Remove the total timeout so streaming responses are never cut short.
        # Keep a connect timeout to fail fast on network issues.
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
        # F29: Explicit connection pool limit to avoid aiohttp's default of 100.
        # Configurable via KITTY_BRIDGE_CONN_LIMIT env var.  force_close=True
        # prevents port exhaustion when many short-lived connections are made.
        conn_limit = int(os.environ.get("KITTY_BRIDGE_CONN_LIMIT", "500"))
        connector = aiohttp.TCPConnector(limit=conn_limit, force_close=True)
        kwargs: dict = {"timeout": timeout, "connector": connector}
        if proxied and self._egress is not None:
            # Session-level proxy, so a future call site cannot forget it.
            kwargs["proxy"] = self._egress.proxy_url
            kwargs["proxy_auth"] = self._egress.auth
        return aiohttp.ClientSession(**kwargs)

    async def _session_for(self, url: str) -> aiohttp.ClientSession:
        # pragma: no mutate block
        """Return the session that must be used to reach a destination.

        Two sessions are kept rather than one, because aiohttp resolves a
        request's proxy as ``if proxy is None: proxy = self._default_proxy`` —
        a request cannot opt out of its session's proxy. Loopback and private
        destinations therefore need a session of their own, or a local Ollama
        would be tunnelled to a remote proxy that cannot reach it.

        Args:
            url: Destination URL for the request about to be made.

        Returns:
            The proxied session for public destinations when egress is
            configured, the direct session otherwise.
        """
        if self._egress is None or should_bypass(url):
            return await self._get_session()

        if self._proxy_session is None or self._proxy_session.closed:
            self._proxy_session = self._build_client_session(proxied=True)
        return self._proxy_session

    async def _get_session(self) -> aiohttp.ClientSession:
        # pragma: no mutate block
        """Return the direct (unproxied) upstream session.

        Used for loopback and private destinations, and for everything when no
        egress proxy is configured. Public destinations under egress go through
        :meth:`_session_for` instead.

        Returns:
            The cached direct session, creating it if needed.
        """
        if self._session is None or self._session.closed:
            self._session = self._build_client_session(proxied=False)
        return self._session

    @staticmethod
    def _is_rate_limit_error(status: int, body: object) -> bool:
        # pragma: no mutate block
        """Return True if the upstream error indicates rate limiting or quota exhaustion.

        Detects known error codes (e.g. 1310) and message patterns regardless
        of HTTP status code.  Returns False for context-too-large or auth errors.
        """
        if status == 401 or status == 403:
            return False
        code, message = BridgeServer._extract_error_fields(body)
        if code in _RATE_LIMIT_CODES:
            return True
        searchable = f"{code} {message}".lower()
        return any(p in searchable for p in _RATE_LIMIT_PATTERNS)

    _is_cloudflare_block = staticmethod(is_cloudflare_block)

    @staticmethod
    def _should_retry_stream(status: int, error_body: str) -> bool:
        # pragma: no mutate block
        """Return True if a streaming error should trigger a retry / backend switch."""
        if BridgeServer._is_cloudflare_block(status, error_body):
            return False
        if BridgeServer._is_non_retryable_error_code(status, error_body):
            return False
        if status in _RETRYABLE_STATUSES:
            return True
        return BridgeServer._is_rate_limit_error(status, error_body)

    @staticmethod
    def _is_non_retryable_error_code(status: int, body: object) -> bool:
        # pragma: no mutate block
        """Return True if the upstream error body contains a non-retryable error code.

        Some providers return permanent-failure error codes with 5xx HTTP status
        (e.g. Z.AI returns code 1211 "Unknown Model" on HTTP 500).  These should
        not be retried because the same request will always fail.

        Handles both structured JSON bodies (``{"error": {"code": "1211"}}``) and
        plain-text bracket-format errors (``[1211][Unknown Model][request_id]``)
        returned by some Anthropic-protocol endpoints.
        """
        code, _message = BridgeServer._extract_error_fields(body)
        if code and code in _NON_RETRYABLE_ERROR_CODES:
            return True
        # Z.AI Anthropic endpoint returns errors as plain text in the format
        # ``[code][message][request_id]``, which _extract_error_fields cannot parse.
        if isinstance(body, str):
            for non_retryable_code in _NON_RETRYABLE_ERROR_CODES:
                if f"[{non_retryable_code}]" in body:
                    return True
        return False

    @staticmethod
    def _extract_error_fields(body: object) -> tuple[str, str]:
        # pragma: no mutate block
        """Extract (code, message) from an upstream error body.

        Handles both dict bodies (from non-streaming path) and raw JSON
        strings (from streaming path). Also handles double-nested errors
        where the `message` field itself contains a JSON string with an
        inner `error` object (e.g. Minimax).
        """
        error_obj: dict | None = None
        if isinstance(body, dict):
            error_obj = body.get("error")
        elif isinstance(body, str):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    error_obj = parsed.get("error")
            except json.JSONDecodeError:
                pass

        code = ""
        message = ""
        if isinstance(error_obj, dict):
            if error_obj.get("code") is not None:
                code = str(error_obj.get("code"))
            if error_obj.get("message") is not None:
                message = str(error_obj.get("message"))

        # If no code was found at the top level, try parsing nested JSON
        # from the message field (e.g. Minimax wraps errors this way).
        if not code and isinstance(message, str) and message.startswith("{"):
            try:
                nested = json.loads(message)
                if isinstance(nested, dict):
                    inner_error = nested.get("error")
                    if isinstance(inner_error, dict):
                        if inner_error.get("code") is not None:
                            code = str(inner_error.get("code"))
                        # Append inner message for searchability
                        inner_msg = inner_error.get("message")
                        if inner_msg:
                            message = f"{message} {inner_msg}"
            except json.JSONDecodeError:
                pass

        return code, message

    @staticmethod
    def _is_context_too_large_error(status: int, body: object) -> bool:
        # pragma: no mutate block
        """Return True if an upstream body indicates a context-too-large error.

        Distinct from auth/entitlement (the request would succeed with a
        smaller context, not with a different key or plan). Code ``1261``
        is Z.AI's dedicated code; code ``2013`` is overloaded on Minimax
        (also used for tool-call-pairing failures) so we additionally
        require a context-window substring in the body — the
        ``tool call result does not follow tool call`` wording does NOT
        trigger this predicate, preserving the existing tool-call-validation
        failure path.

        The status is *not* gated here — the upstream-error-translation
        path uses this on any status (1261/2013 can arrive on 429/500/502
        with the /clear message expected). Callers that need a narrower
        check (e.g. the FI-8.4 retry path) should additionally verify
        ``status in (400, 413)``.

        Args:
            status: The upstream HTTP status code.
            body: The error body (dict, str, or None).

        Returns:
            True when the body carries code 1261, an HTTP-413-style
            payload-too-large status, or one of the context-window
            substrings.
        """
        # HTTP 413 "Payload Too Large" unambiguously means the request body
        # is too large — compaction may recover it, so always classify as
        # oversized regardless of body content.
        if status == 413:
            return True

        # Extract code + message using the same parser the error-translation
        # path uses (handles dict, JSON string, and double-nested error
        # wrappers).
        code, message = BridgeServer._extract_error_fields(body)
        searchable = f"{code or ''}\n{message or ''}".lower()
        if code == "1261":
            return True
        for needle in (
            "exceeds max length",
            "prompt exceeds",
            "context length",
            "context window exceeds",
            "exceeds context",
            "maximum context",
        ):
            if needle in searchable:
                return True

        # Z.AI Anthropic endpoint may return errors as plain text in the
        # format ``[code][message][request_id]``; check that directly.
        if isinstance(body, str):
            lower = body.lower()
            for needle in (
                "exceeds max length",
                "prompt exceeds",
                "context length",
                "context window exceeds",
                "exceeds context",
                "maximum context",
            ):
                if needle in lower:
                    return True

        return False

    @staticmethod
    def _translate_upstream_error_text(
        status: int,
        body: object,
        custom_url: str | None = None,
        appended_path: str | None = None,
    ) -> str:
        # pragma: no mutate block
        """Translate an upstream HTTP error into a user-friendly message.

        For auth errors (401/403), returns a clear message indicating the
        API key issue.

        Args:
            status: The upstream HTTP status code.
            body: The upstream error body, as a dict or a raw string.
            custom_url: The URL the bridge requested, already redacted, when the
                profile supplied it.  ``None`` for fixed-endpoint providers,
                which disables the 404 branch — advising those users to check a
                base URL they never set would be wrong.
            appended_path: The endpoint path the bridge appended to the
                configured base URL, named in the 404 message so a doubled path
                is self-evident.

        Returns:
            The message shown to the agent.
        """
        if isinstance(body, dict):
            details = json.dumps(body, ensure_ascii=False)
        elif body is None:
            details = ""
        else:
            details = str(body)

        if status == 403 and isinstance(body, str) and BridgeServer._is_cloudflare_block(status, body):
            return (
                "Cloudflare bot detection blocked the upstream request. "
                "This may be transient — a retry after a short delay may resolve it. "
                "This is not an API key problem."
            )

        if status in (401, 403):
            return (
                f"Upstream authentication failed (HTTP {status}): "
                "API key is invalid, expired, or lacks permission. "
                "Update your API key with 'kitty setup'."
            )

        code, error_message = BridgeServer._extract_error_fields(body)

        # Z.AI code 1261: prompt exceeds model context window
        # Minimax code 2013: context window exceeds limit
        code, error_message = BridgeServer._extract_error_fields(body)
        searchable = f"{details}\n{error_message}".lower()
        is_context_too_large = BridgeServer._is_context_too_large_error(status, body)
        if is_context_too_large:
            return (
                "The conversation context has grown too large for the upstream model's context window. "
                "Use /clear to reset the conversation context."
            )

        # Minimax code 2013 reused for tool-call validation:
        # "tool call result does not follow tool call". This is a client-side
        # conversation-state error — the request body has a tool_result
        # block whose tool_use_id has no matching tool_use. The conversation
        # needs to be reset before the request can succeed against the
        # same backend.
        is_tool_call_validation = "tool call result" in searchable or "does not follow tool call" in searchable
        if is_tool_call_validation:
            return (
                "The conversation history has a broken tool_use/tool_result pairing "
                "(upstream returned: tool call result does not follow tool call). "
                "Use /clear to reset the conversation context."
            )

        if status == 500:
            is_provider_network_failure = code == "1234" or "network failure" in searchable
            if is_provider_network_failure:
                prefix = "Upstream provider temporary network/internal failure (HTTP 500). Please retry shortly."
            else:
                prefix = "Upstream provider temporary internal failure (HTTP 500). Please retry shortly."
            return f"{prefix} Details: {details}" if details else prefix

        # KBR-134: the profile supplied this address, so a 404 is as likely to be
        # the URL as the model. Sits below the branches above deliberately -- a
        # 404 carrying a context-window or tool-pairing body has more actionable
        # advice than "check your base URL".
        if status == 404 and custom_url and appended_path:
            prefix = (
                f"Upstream returned HTTP 404 for {custom_url}. Either the model is not available "
                f"at that endpoint, or this profile's base URL is wrong: Kitty appends "
                f'"{appended_path}" to the base URL itself, so the base URL must end at the API root.'
            )
            return f"{prefix} Details: {details}" if details else prefix

        return details

    def _translate_upstream_error(self, status: int, body: object) -> str:
        # pragma: no mutate block
        """Translate an upstream error, supplying this request's endpoint context.

        An instance method rather than a static one so that every existing call
        site — all twelve already call it on ``self`` — gains the 404 context
        without being edited.  The static core remains available for unit tests
        that have no server.

        Args:
            status: The upstream HTTP status code.
            body: The upstream error body.

        Returns:
            The message shown to the agent.
        """
        # Only a provider whose URL the user configured can have a wrong one, and
        # only a 404 reads it. Narrow on both counts because `build_base_url` is a
        # documented raiser: rebuilding the URL while *formatting* an error would
        # let a bad base_url replace an upstream error with an unhandled one.
        provider = self._active_provider
        custom_url: str | None = None
        path: str | None = None
        if (
            status == 404
            and provider.requires_custom_url
            # KBR-153: only rebuild the URL when the route is model-independent.
            # Azure requires a custom URL *and* routes on the model (P20), and
            # the branch has no request in scope, so quoting a URL would name
            # an endpoint the request never used.  Identity-checked against the
            # base-class method so an adapter that delegates to `super()` is
            # excluded for the same reason — per-model delegation is exactly
            # the shape that motivates the override.
            and type(provider).get_upstream_path is ProviderAdapter.get_upstream_path
        ):
            # No request is in scope here -- this formats an error for twelve
            # call sites, most of which have none -- and the narrowed branch
            # only enters for adapters whose `get_upstream_path` ignores the
            # model. So the reported route is model-independent, and saying so
            # with an empty request is honest where reaching for `_active_model`
            # would reintroduce KBR-127 in the error path.  The narrower
            # invariant lives in `test_an_offender_combining_custom_url_and_per_model_routing_is_explicitly_narrowed`.
            model_independent: dict = {}
            # `redact_url_for_display`, not the userinfo-only `_redact_userinfo` this
            # superseded: a query now composes correctly, and a query is where a
            # gateway keeps its credentials (KBR-143).
            custom_url = provider.redact_url_for_display(self._build_upstream_url(model_independent))
            path = provider.get_upstream_path(_route_model(model_independent))
        return self._translate_upstream_error_text(status, body, custom_url=custom_url, appended_path=path)

    @staticmethod
    def _map_provider_error(exc: Exception) -> tuple[int, str]:
        # pragma: no mutate block
        """Map a custom-transport exception to (http_status, error_type).

        Uses ProviderError.http_status when available; falls back to 502
        for unknown exceptions.  Returns an Anthropic-compatible error type
        string for the Messages API.
        """
        status = exc.http_status if isinstance(exc, ProviderError) and exc.http_status else 502

        if status == 429:
            return status, "rate_limit_error"
        if status == 403 and isinstance(exc, ProviderError) and is_entitlement_error(403, str(exc)):
            return status, "entitlement_error"
        if status in (401, 403):
            return status, "authentication_error"
        return status, "api_error"

    @staticmethod
    def _provider_error_failure_kind(exc: Exception) -> str:
        # pragma: no mutate block
        """Determine the correct failure_kind for _mark_backend_unhealthy.

        Uses ProviderError.http_status to pick the right classification so
        balancing profiles get proper cooldown and failover behavior.

        Precedence: ``cloudflare`` > ``entitlement`` > ``rate_limit`` (429) >
        ``oversized`` (400/413 context-too-large) > ``auth`` (401/403) >
        ``transport`` > ``defect`` > ``hard``. ``defect`` is a programming
        error raised inside the bridge (``_BRIDGE_DEFECT_TYPES``);
        :meth:`_mark_backend_unhealthy` never parks it (KBR-328). Entitlement outranks auth because the
        message is what makes the request non-retryable: a 403 with a
        "requires a subscription" body will never succeed for the same
        profile until the user upgrades, so it gets a 24 h cooldown and a
        distinct failure kind instead of cycling every 15 minutes.
        ``oversized`` (context-too-large) is a recovery trigger, not a
        cooldown tier: the on-failure retry path compacts and retries the
        same backend instead of failing over (see FI-8.4).
        """
        if isinstance(exc, ProviderError):
            if exc.is_cloudflare:
                return "cloudflare"
            if exc.http_status == 429:
                return "rate_limit"
            if exc.http_status == 403 and is_entitlement_error(403, str(exc)):
                return "entitlement"
            if exc.http_status in (400, 413) and BridgeServer._is_context_too_large_error(
                exc.http_status, str(exc)
            ):
                return "oversized"
            if exc.http_status in (401, 403):
                return "auth"
        if _is_transport_error(exc):
            return "transport"
        # KBR-328: the bridge's own bug. Not evidence against the member.
        if isinstance(exc, _BRIDGE_DEFECT_TYPES) and not isinstance(exc, ProviderError):
            return "defect"
        return "hard"

    @staticmethod
    def _retry_after_from_exc(exc: Exception) -> int | None:
        # pragma: no mutate block
        """Extract a retry-after cooldown from a ProviderError, if present."""
        if isinstance(exc, ProviderError):
            return getattr(exc, "retry_after", None)
        return None

    @staticmethod
    def _log_custom_transport_failure_body(exc: Exception) -> None:
        # pragma: no mutate block
        """Log a custom-transport failure's bounded upstream body at DEBUG.

        The warning line folds the exception text only, and a provider whose
        ``message`` field is empty renders it bare (2026-10-29: ``OpenAI
        subscription error 400: `` with nothing after the colon). The
        structured body rides the error as ``upstream_body``; it reaches the
        DEBUG log — not the warning — because a 400 body can echo request
        material that must not print in default configurations.

        Args:
            exc: The failure; a body-less error or a foreign type logs nothing.
        """
        body_text = getattr(exc, "upstream_body", None)
        if body_text:
            logger.debug("Custom-transport failure body: %s", body_text)

    def _custom_transport_error_message(self, exc: Exception) -> str:
        # pragma: no mutate block
        """Build an actionable error message for custom-transport failures.

        For auth failures, includes the backend profile name and re-login
        command. Non-auth errors pass through unchanged.
        """
        msg = str(exc)
        if self._provider_error_failure_kind(exc) != "auth":
            return msg
        profile_name = self._profile_name
        if self._backends and 0 <= self._current_backend_idx < len(self._backends):
            profile_name = self._backends[self._current_backend_idx][2].name
        provider = self._active_provider
        auth_command = getattr(provider, "auth_command", None) or "kitty auth openai"
        return (
            f"Authentication failed for profile '{profile_name}'. Please re-login with: {auth_command}. Details: {msg}"
        )

    def _build_upstream_url(self, cc_request: dict) -> str:
        # pragma: no mutate block
        """Build the upstream endpoint URL for the request about to be sent.

        The path is resolved from :func:`_route_model`, which is where the rule
        and its reasoning live — the body, the auth scheme and the thinking
        carrier read the same answer, and KBR-127 was what happened when this
        one read a different one.

        The base URL and that path are **composed**, not concatenated: a base URL
        carrying a query string used to push the endpoint path behind the query and
        address something the profile never named (KBR-143).  The ``rstrip`` that
        used to sit here moved into the helper, which owns the whole rule.

        Args:
            cc_request: The request, already normalized by
                :meth:`_normalize_model` for the currently selected backend.

        Returns:
            The absolute upstream URL.
        """
        base = self._active_provider.build_base_url(self._active_provider_config)
        model = _route_model(cc_request)
        path = self._active_provider.get_upstream_path(model)
        return self._active_provider.compose_upstream_url(base, path)

    def _serves_messages_wire(self, cc_request: dict) -> bool:
        # pragma: no mutate block
        """Return whether the selected backend's upstream speaks Anthropic Messages for this request.

        A ``/v1/messages`` stream from such an upstream is already in the
        client's protocol, so the handler forwards it rather than translating it.
        Native passthrough adapters qualify, and so do translated ones —
        ``anthropic``, ``minimax_token`` by default, ``opencode_go`` for its
        Messages-routed models — whose streams the Chat Completions chunk
        translator used to discard entirely (KBR-227).  Every branch that
        decides how a Messages-wire stream is handled must ask this one method,
        so a change to the rule cannot reach one site and miss another.

        Args:
            cc_request: The request, normalized for the selected backend; its
                model is read through :func:`_route_model`.

        Returns:
            True when the upstream's reply is an Anthropic Messages stream.
        """
        provider = self._active_provider
        return provider.use_native_messages or provider.upstream_wire_shape_for_model(
            _route_model(cc_request)
        ) is WireShape.MESSAGES

    def _upstream_body_for(self, cc_request: dict) -> dict:
        # pragma: no mutate block
        """Serialize ``cc_request`` for the backend currently selected.

        Wraps :meth:`ProviderAdapter.translate_to_upstream` with the per-backend
        shaping the bridge owns: a backend that has already rejected this
        session's transcript for a thinking round-trip mismatch gets the carrier
        added before the request goes out, instead of rediscovering the mismatch
        at the cost of one rejected round-trip per turn (issue #32). A backend
        that refused ``redacted_thinking`` gets those blocks omitted for the same
        reason (``SYSTEM_DESIGN.md`` section 18).

        Every re-serialization inside a handler must go through here, because
        the shaping is a property of the *selected backend*: a failover that
        re-serializes with ``translate_to_upstream`` directly would carry the
        previous backend's carrier to a sibling that never asked for it.

        The carrier's dialect is read per model, from ``cc_request`` itself
        rather than from ``_active_model`` — the adapter routes on that same
        key, and only that key is normalized (KBR-7).  KBR-127 moved
        :meth:`_build_upstream_url` and :meth:`_build_upstream_headers` onto the
        same key, so the body, the path and the auth scheme now all resolve from
        one string.  This depends on every failover site rebuilding the body from
        the ``cc_request`` it has just re-normalized; a site that reused a stale
        body would pair it with a fresh model.

        Args:
            cc_request: The normalized request. Never modified — the carrier is
                written to the returned body only.

        Returns:
            The dict to send as the upstream JSON body.
        """
        upstream_body = self._active_provider.translate_to_upstream(cc_request)
        # Ahead of the repair, so a turn the strip leaves bare can still get its carrier.
        if self._current_backend_idx in self._redacted_thinking_strip_backends:
            _strip_redacted_thinking_blocks(upstream_body)
        if self._current_backend_idx in self._thinking_repair_backends:
            _repair_thinking_roundtrip(
                upstream_body,
                wire_shape=self._active_provider.upstream_wire_shape_for_model(_route_model(cc_request)),
            )
        return upstream_body

    def _stream_converter_for(
        self, cc_request: dict
    ) -> AnthropicCCStreamConverter | OpenCodeGoResponsesCCStreamConverter | None:
        # pragma: no mutate block
        """Return the stateful SSE→CC converter for this request, or None.

        Each streaming handler creates one converter per attempt and feeds it
        each ``data:`` line before its own per-line logic (KBR-232).  The
        converter is needed when the upstream speaks a wire the per-byte
        helper :meth:`ProviderAdapter.translate_upstream_stream_event` cannot
        represent — which today is the two routed dialects,
        :attr:`WireShape.MESSAGES` (anthropic's per-event stream) and
        :attr:`WireShape.RESPONSES` (openai's per-event stream).  Other
        dialects (CC, Ollama ``/api/chat``, Converse) pass through the bare
        helper and need no converter.

        Args:
            cc_request: The request, normalized for the selected backend; its
                model is read through :func:`_route_model`.

        Returns:
            An :class:`AnthropicCCStreamConverter` for a Messages upstream,
            an :class:`OpenCodeGoResponsesCCStreamConverter` for an OpenCode
            Go Responses upstream, else ``None``.
        """
        if self._serves_messages_wire(cc_request):
            return AnthropicCCStreamConverter()
        provider = self._active_provider
        if provider.upstream_wire_shape_for_model(_route_model(cc_request)) is WireShape.RESPONSES:
            return OpenCodeGoResponsesCCStreamConverter()
        return None

    def _build_upstream_headers(self, cc_request: dict) -> dict[str, str]:
        # pragma: no mutate block
        """Build the upstream auth headers for the request about to be sent.

        The auth scheme is resolved from :func:`_route_model`, for the reason
        recorded there and by the same defect: an OpenCode Go profile carrying
        a provider prefix sent a Messages body under ``Authorization: Bearer``
        instead of ``x-api-key``.  A request can be correctly shaped, correctly
        addressed, and still rejected on the third answer alone.

        Args:
            cc_request: The request, already normalized by
                :meth:`_normalize_model` for the currently selected backend.

        Returns:
            The headers to send upstream.
        """
        # Every adapter answers this; the default ignores the model and returns
        # what `build_upstream_headers` does, so only adapters that route auth
        # per model (OpenCode Go) override it.
        headers = self._active_provider.build_upstream_headers_for_model(self._active_key, _route_model(cc_request))
        # A native Claude-compatible endpoint receives another model's MCP blocks verbatim (§16).
        if self._active_provider.declares_mcp_replay_beta and _has_mcp_blocks(cc_request):
            headers = _declare_mcp_replay_beta(headers, [])
        return headers

    async def _wait_out_transport_blip(self, exc: Exception, grace: TransportGrace) -> bool:
        # pragma: no mutate block
        """Sleep out a connection blip, or report that the grace period is over.

        The single place that decides whether a failure on the wire to the
        provider is still worth another try on the same backend (issue #38).
        Callers use the answer to choose between retrying and treating the
        failure as a provider fault; they must not consult ``grace``
        themselves, so the budget is spent in exactly one place.

        Args:
            exc: The failure being considered.
            grace: The request's remaining tolerance for connection trouble.

        Returns:
            True when the caller should retry the same backend, False when the
            failure has to be surfaced or charged to the backend's health.
        """
        if not _is_transport_error(exc):
            return False
        delay = grace.next_delay()
        if delay is None:
            return False
        logger.warning(
            "Upstream connection blip (%s) on %s; retrying the same backend in %.1fs",
            type(exc).__name__,
            self._backend_label(),
            delay,
        )
        await asyncio.sleep(delay)
        return True

    async def _open_upstream_stream(
        self,
        url: str,
        upstream_body: dict,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
        grace: TransportGrace,
    ) -> aiohttp.ClientResponse:
        # pragma: no mutate block
        """Open an upstream SSE response, riding out connection blips.

        Connecting is the one part of a streamed request that can be retried
        with no risk of duplicating output, because nothing has been read from
        the provider yet.  A reset here is charged to ``grace`` and retried on
        the same backend instead of being surfaced as a failure (issue #38).

        Args:
            url: The upstream endpoint.
            upstream_body: The JSON body to POST.
            headers: The upstream request headers.
            timeout: The streaming timeout policy.
            grace: The request's remaining tolerance for connection trouble.

        Returns:
            The open :class:`aiohttp.ClientResponse`; the caller owns closing it.

        Raises:
            Exception: The last connection error, once the grace period is spent.
        """
        while True:
            session = await self._session_for(url)
            try:
                return await session.post(url, json=upstream_body, headers=headers, timeout=timeout)
            except Exception as exc:
                if not await self._wait_out_transport_blip(exc, grace):
                    raise

    async def _make_upstream_request(
        self, cc_request: dict, *, retry_rate_limit: bool = True, grace: TransportGrace | None = None
    ) -> dict:
        # pragma: no mutate block
        """Send a non-streaming request upstream.

        For providers with ``use_custom_transport=True``, delegates to the
        provider's ``make_request()`` method (e.g. boto3 for Bedrock).
        Otherwise uses aiohttp with retry/backoff.

        Args:
            cc_request: The request payload in CC format. It must already have
                been through :meth:`_normalize_model` for the currently selected
                backend: since KBR-127 the URL and the auth headers resolve from
                ``cc_request["model"]``, so an un-normalized request here routes
                to the wrong endpoint rather than merely naming the wrong model.
                ``_request_with_retry_balancing`` re-normalizes after each
                ``_select_backend()``; ``_request_with_retry_single`` does not
                re-select, and relies on its caller having normalized once.
            retry_rate_limit: When False, 429 is not retried on this backend
                (the caller handles failover instead).
            grace: The request's tolerance for upstream connection trouble,
                supplied by the caller so a request that tries several backends
                shares one window instead of opening a fresh one per backend.
                A new window is opened when omitted.

        Returns the upstream response dict (in CC format) on success.
        Raises UpstreamError(status, body) on non-retryable or exhausted failures.
        """
        if self._active_provider.use_custom_transport:
            cc_request["_resolved_key"] = self._active_key
            cc_request["_provider_config"] = self._active_provider_config
            self._log_backend_selection()
            return await self._active_provider.make_request(cc_request)

        url = self._build_upstream_url(cc_request)
        headers = self._build_upstream_headers(cc_request)
        upstream_body = self._upstream_body_for(cc_request)

        request_timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=_STREAM_READ_TIMEOUT)

        last_status = 0
        last_body: object = {}
        # Connection blips get their own budget so they cannot eat the
        # status-retry attempts, and vice versa (issue #38).
        attempt = 0
        thinking_strips = 0
        transport_grace = TransportGrace() if grace is None else grace
        while True:
            session = await self._session_for(url)
            try:
                async with session.post(url, json=upstream_body, headers=headers, timeout=request_timeout) as resp:
                    last_status = resp.status
                    try:
                        last_body = await resp.json()
                    except Exception:
                        last_body = await resp.text()

                    # KBR-328: an error the provider put inside a 2xx body (MiniMax's
                    # `base_resp`) takes the error path its real status implies.
                    if last_status < 400:
                        embedded_status = self._active_provider.embedded_error_status(last_body)
                        if embedded_status is not None:
                            logger.warning(
                                "Backend %s answered HTTP %d with an embedded error; treating it as HTTP %d",
                                self._backend_label(),
                                last_status,
                                embedded_status,
                            )
                            last_status = embedded_status

                    if last_status < 400:
                        # Only Claude Code's native request takes a Messages body as-is: every other
                        # inbound protocol needs it translated. `_native_messages_request` is set only by
                        # _handle_messages' native branch and never ships (_INTERNAL_KEYS) (KBR-237).
                        if (
                            cc_request.get("_native_messages_request")
                            and isinstance(last_body, dict)
                            and last_body.get("type") == "message"
                        ):
                            # The translator logs a non-conforming `content`; a native reply
                            # skips it, so log here rather than let it empty silently (KBR-328).
                            native_content = last_body.get("content")
                            if native_content is not None and not isinstance(native_content, (list, str)):
                                logger.warning(NON_LIST_CONTENT_WARNING, type(native_content).__name__)
                            return last_body
                        return self._active_provider.translate_from_upstream(cast(dict, last_body))

                    # This backend has no `redacted_thinking` variant: same backend, without the block.
                    # A second strip of the same body finds nothing, so this cannot loop (section 18).
                    if self._recover_unsupported_redacted_thinking(last_status, last_body, upstream_body):
                        continue

                    # The bridge's history failed signature checks: strip the broken thinking and
                    # retry this backend, before any path can blame it (KBR-238).  The count bounds
                    # the loop outright rather than trusting each strip to report a change.
                    if _is_thinking_signature_error(last_status, last_body) and _recover_rejected_thinking(
                        upstream_body, last_body, thinking_strips
                    ):
                        thinking_strips += 1
                        self._record_thinking_stripped()
                        logger.warning(
                            "Backend rejected a thinking signature (status %d) — stripped, retrying (strip %d)",
                            last_status,
                            thinking_strips,
                        )
                        continue

                    # In balancing mode (retry_rate_limit=False), raise 429 immediately
                    # so the caller can fail over to another backend. The retry hint
                    # rides along so the parking site can honor it (§6.1).
                    if last_status == 429 and not retry_rate_limit:
                        raise UpstreamError(
                            last_status,
                            last_body,
                            retry_after=parse_retry_after_seconds(resp.headers.get("Retry-After")),
                        )

                    if self._is_non_retryable_error_code(last_status, last_body):
                        raise UpstreamError(last_status, last_body)

                    if last_status in _RETRYABLE_STATUSES and attempt < _MAX_RETRIES:
                        delay = _BACKOFF_BASE * (2**attempt)
                        logger.debug(
                            "Upstream %d, retrying in %.1fs (%d/%d)",
                            last_status,
                            delay,
                            attempt + 1,
                            _MAX_RETRIES,
                        )
                        await asyncio.sleep(delay)
                        attempt += 1
                        continue

                    raise UpstreamError(last_status, last_body)
            except UpstreamError:
                raise
            except Exception as exc:
                # A dropped connection to the provider is not yet a provider
                # fault: retry it here rather than let the caller quarantine
                # the backend on the strength of one blip.
                if not await self._wait_out_transport_blip(exc, transport_grace):
                    raise
