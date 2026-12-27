"""OpenAI ChatGPT subscription provider — Codex backend via OAuth.

This provider authenticates via OpenAI's Codex OAuth flow, which produces
an access_token JWT that works against the Codex backend at
chatgpt.com/backend-api/codex/responses (Responses API format).

The access_token JWT is NOT a valid Bearer token for api.openai.com — it
only works with the ChatGPT backend.  The token exchange (id_token → API key)
is attempted but treated as best-effort; for org accounts without a Platform
API org mapping, the exchange fails and we fall back to using the access_token
directly against the Codex backend.

Token lifecycle (refresh, re-exchange) is handled by OAuthSession in
kitty.auth.oauth_session.

Transport: curl_cffi (AsyncSession) for Codex backend requests.  curl_cffi
uses libcurl under the hood with HTTP/2 and a Chrome TLS fingerprint
(impersonate="chrome136") that Cloudflare accepts, matching the legitimate-
client behavior of the real Codex CLI (reqwest + rustls).  A long-lived
session automatically persists Cloudflare cookies across requests.  The
OAuth token refresh rides that same session (KBR-161): a provider that sees
an impersonated Codex CLI fetching completions and an anonymous Python
client refreshing the same account's token, on a different TLS fingerprint,
has a one-line rule for bridge traffic.  The interactive login leg in
`kitty.auth.openai_oauth` still uses aiohttp -- it has no adapter to borrow
a session from; see TEST_SUITE.md 4.5.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Protocol

import curl_cffi.requests
from curl_cffi import CurlOpt

from kitty import codex_identity
from kitty.auth.oauth_session import OAuthRefreshFailed, OAuthSession
from kitty.auth.token_transport import CurlTokenTransport
from kitty.cloudflare import get_cloudflare_signature, is_cloudflare_block
from kitty.egress import get_egress
from kitty.providers.base import ProviderError, WireShape, parse_retry_after_seconds

# Avoid circular import — only need the parent class methods
from kitty.providers.openai import OpenAIAdapter

__all__ = ["OpenAISubscriptionAdapter"]

logger = logging.getLogger(__name__)

# The model a body falls back to when ``cc_request`` carries none. Dead today
# (``_normalize_model`` always sets it from the required ``Profile.model``), but
# if that ever regressed it must name a model the ChatGPT sign-in path serves,
# not a retired literal. A literal rather than an import of the wizards'
# ``SUBSCRIPTION_DEFAULT_MODELS``: the bridge imports this module and may not
# reach ``kitty.profiles`` (import-linter). ``tests/test_subscription_default_models.py``
# holds the two equal (KBR-322).
_FALLBACK_MODEL = "gpt-6.2-sol"


class _CurlResponse(Protocol):
    """The part of a ``curl_cffi`` response this adapter relies on.

    curl_cffi publishes no type stubs, so its response object is untyped.
    Declaring the handful of members actually used keeps the rest of this
    module type-checked instead of silently opting out of it.
    """

    status_code: int
    text: str
    content: bytes

    def aiter_content(self) -> AsyncIterator[bytes]:
        """Stream the response body.

        Returns:
            An async iterator over the body chunks.
        """
        ...


# Codex backend endpoint for ChatGPT subscription access
_CODEX_BACKEND_URL = "https://chatgpt.com/backend-api/codex/responses"
# Timeout: (connect_seconds, read_seconds) — matches Codex CLI reqwest defaults
_CODEX_TIMEOUT = (30, 300)
_STREAM_RECV_ERROR_RETRIES = 2
# Codex CLI retry policy — matches model-provider-info/src/lib.rs:248-252 and retry.rs.
_CODEX_RETRY_MAX_ATTEMPTS = 4  # 5 total tries (0..=4)
_CODEX_RETRY_BASE_DELAY_MS = 200


def _codex_backoff(attempt: int) -> float:
    """Exponential backoff with jitter matching Codex CLI's retry.rs.

    Returns delay in seconds.  ``attempt`` is 1-indexed (first retry = 1).
    Formula: ``base_ms * 2^attempt * jitter(0.9..1.1)``.
    """
    exp = 2 ** (attempt - 1)
    millis = _CODEX_RETRY_BASE_DELAY_MS * exp
    jitter = random.uniform(0.9, 1.1)  # noqa: S311
    return float((millis * jitter) / 1000.0)


# curl_cffi TLS impersonation target — matches the browser-like TLS fingerprint
# that Codex CLI's reqwest+rustls produces.  Without impersonate=, curl_cffi
# uses libcurl's default fingerprint which Cloudflare flags as a bot.
_CODEX_IMPERSONATE = "chrome136"

# Custom CA certificate env vars — matches Codex CLI's custom_ca.rs.
# CODEX_CA_CERTIFICATE takes precedence over SSL_CERT_FILE.
# Empty values are treated as unset.
_CODEX_CA_CERT_ENV = "CODEX_CA_CERTIFICATE"
_SSL_CERT_FILE_ENV = "SSL_CERT_FILE"


def _resolve_ca_cert_path() -> str | None:
    """Resolve custom CA certificate path from environment variables.

    Matches Codex CLI's precedence: ``CODEX_CA_CERTIFICATE`` wins over
    ``SSL_CERT_FILE``.  Empty values are treated as unset.
    """
    path = os.environ.get(_CODEX_CA_CERT_ENV, "").strip()
    if path:
        return path
    path = os.environ.get(_SSL_CERT_FILE_ENV, "").strip()
    if path:
        return path
    return None


# Cloudflare cookie allowlist — matches Codex CLI's chatgpt_cloudflare_cookies.rs.
# Only these cookie names are preserved for ChatGPT hosts; all others are stripped
# to avoid triggering Cloudflare bot detection with stale or unrelated cookies.
_CF_COOKIE_ALLOWLIST = frozenset(
    {
        "__cf_bm",
        "__cflb",
        "__cfruid",
        "__cfseq",
        "__cfwaitingroom",
        "_cfuvid",
        "cf_clearance",
        "cf_ob_info",
        "cf_use_ob",
    }
)
_CF_COOKIE_PREFIX = "cf_chl_"
# ChatGPT hosts for CF cookie filtering — matches Codex CLI's chatgpt_hosts.rs.
# Exact matches + subdomain suffixes for chatgpt.com and chatgpt-staging.com.
_CF_COOKIE_EXACT_HOSTS = frozenset({"chatgpt.com", "chat.openai.com", "chatgpt-staging.com"})
_CF_COOKIE_SUBDOMAIN_SUFFIXES = (".chatgpt.com", ".chatgpt-staging.com")


def _is_chatgpt_host(domain: str) -> bool:
    """Check if a cookie domain is a ChatGPT host (Codex CLI parity).

    Matches Codex CLI's ``is_allowed_chatgpt_host`` in ``chatgpt_hosts.rs``:
    exact match against ``chatgpt.com``, ``chat.openai.com``, ``chatgpt-staging.com``,
    or subdomain suffix match for ``.chatgpt.com`` / ``.chatgpt-staging.com``.
    """
    lower = domain.lower()
    if lower in _CF_COOKIE_EXACT_HOSTS:
        return True
    return any(lower.endswith(suffix) for suffix in _CF_COOKIE_SUBDOMAIN_SUFFIXES)


def _convert_content_types(items: list) -> list:
    """Ensure content types match the role in Responses API format.

    The Codex backend validates content types strictly:
    - User messages must use ``input_text``
    - Assistant messages must use ``output_text``
    """
    converted = []
    for item in items:
        if not isinstance(item, dict):
            converted.append(item)
            continue
        new_item = dict(item)
        role = new_item.get("role", "")
        content = new_item.get("content")
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict):
                    part_type = part.get("type", "")
                    if role == "assistant" and part_type == "input_text":
                        new_parts.append({**part, "type": "output_text"})
                    elif role == "user" and part_type == "output_text":
                        new_parts.append({**part, "type": "input_text"})
                    else:
                        new_parts.append(part)
                else:
                    new_parts.append(part)
            new_item["content"] = new_parts
        converted.append(new_item)
    return converted


def _responses_tool_choice(cc_tool_choice: object) -> object:
    """Rewrite a Chat Completions named ``tool_choice`` into the Responses form.

    Chat Completions nests the name -- ``{"type": "function", "function":
    {"name": x}}`` -- while Responses' ``ToolChoiceFunction`` is flat:
    ``{"type": "function", "name": x}``.  The three string modes are spelled
    the same in both APIs, and every other value keeps the verbatim copy this
    builder always made, because the Messages ingress cannot produce one and
    translating Chat Completions' allowed-tools and custom forms is not
    KBR-214's to decide.

    Args:
        cc_tool_choice: The request's ``tool_choice`` value.

    Returns:
        The value to put on the Responses body.
    """
    if (
        isinstance(cc_tool_choice, dict)
        and cc_tool_choice.get("type") == "function"
        and isinstance(cc_tool_choice.get("function"), dict)
        and isinstance(cc_tool_choice["function"].get("name"), str)
    ):
        return {"type": "function", "name": cc_tool_choice["function"]["name"]}
    return cc_tool_choice


class OpenAISubscriptionAdapter(OpenAIAdapter):
    """OpenAI ChatGPT subscription adapter using the Codex backend.

    Uses OAuth (Codex PKCE flow) to obtain an access_token JWT.  Routes
    requests to chatgpt.com/backend-api/codex/responses (Responses API).

    Transport uses curl_cffi AsyncSession to match the real Codex CLI's
    HTTP behavior (reqwest + rustls, HTTP/2, Chrome TLS fingerprint).
    """

    provider_type = "openai_subscription"

    @property
    def upstream_wire_shape(self) -> WireShape:
        """:attr:`WireShape.RESPONSES` — the Codex backend serves OpenAI Responses.

        KBR-80 / T-G4 surfaces this.  The inherited default
        (``CHAT_COMPLETIONS``) described ``translate_to_upstream``'s
        output, which is never invoked on the request path —
        ``_cc_to_responses`` (CC-origin) and ``_prepare_responses_body``
        (Responses-origin) build the Responses body inside the curl_cffi
        transport (P13–P17).  The shipped body is Responses for every
        request, and the declaration now matches.

        No consumer impact: all four ``server.py`` sites that read
        ``upstream_wire_shape_for_model`` are unreachable for
        custom-transport adapters.  The thinking round-trip repair
        (``~5075``, inside ``_stream_messages``'s plain-transport
        branch) and the pre-write thinking carrier in
        ``_upstream_body_for`` (``9817``) both sit behind the
        ``use_custom_transport`` dispatch (``4674`` / ``9973``);
        ``_serves_messages_wire`` (``9777``) returns False for this
        adapter under either value (``use_native_messages`` is False and
        ``RESPONSES != MESSAGES``); and the streaming-converter
        selection (``9849``) is consulted only from the three
        plain-transport branches (``3784`` / ``6423`` / ``7716``) — under
        RESPONSES it would return a converter if reached, but the
        custom-transport branches (``3585`` / ``6272`` / ``7493``)
        dispatch to ``stream_request`` without consulting it.
        """
        return WireShape.RESPONSES

    def __init__(self) -> None:
        self._curl_session_instance: curl_cffi.requests.AsyncSession | None = None
        self._oauth_curl_session_instance: curl_cffi.requests.AsyncSession | None = None
        self._oauth_session_cache: dict[str, tuple[int, int, OAuthSession]] = {}

    @property
    def requires_oauth(self) -> bool:
        return True

    @property
    def default_base_url(self) -> str:
        # NOTE: This is the *upstream* URL for the Codex backend, not
        # api.openai.com.  The JWT from Codex OAuth only works here.
        return _CODEX_BACKEND_URL

    @property
    def use_custom_transport(self) -> bool:
        return True

    @property
    def _curl_session(self) -> curl_cffi.requests.AsyncSession:
        """Long-lived curl_cffi session for Codex backend requests.

        Lazily created, and closed by :meth:`aclose` when the bridge stops
        (KBR-190).  Still not built with ``async with``, which would close it
        while an SSE stream was still running — the shape curl_cffi issue #675
        reported as a segfault.  Closing at teardown is a different moment:
        ``BridgeServer.stop_async`` closes adapters only after aiohttp's runner
        has drained the in-flight handlers, and #675 was closed upstream as no
        longer reproducible.  **Measured, not guaranteed:** that was read on
        0.16.3, the version resolved here, and ``pyproject.toml`` bounds the
        range at ``>=0.15,<0.17`` (KBR-283) — drift *within* the bounded
        families stays possible, as ``tests/test_curl_cffi_transport_contract.py``
        records.  A future resolution could pick up a version where the
        lifecycle work still open under #751 bites, which is why a failed drain
        skips the close entirely.

        Automatically persists Cloudflare cookies across requests.
        """
        if self._curl_session_instance is None:
            ca_path = _resolve_ca_cert_path()
            self._curl_session_instance = self._new_curl_session(ca_path)
            logger.debug(
                "Created curl_cffi session with impersonate=%s, ca_path=%s",
                _CODEX_IMPERSONATE,
                ca_path,
            )
            # Defensive: strip any non-CF cookies at session init
            self._filter_cloudflare_cookies(self._curl_session_instance.cookies)
        return self._curl_session_instance

    @staticmethod
    def _new_curl_session(ca_path: str | None) -> curl_cffi.requests.AsyncSession:
        """Build a session impersonating the Codex CLI, contained by egress.

        Shared by the API leg and the OAuth token leg so the two cannot drift
        apart on the properties that make them the same client (KBR-161): the
        TLS impersonation target, the CA bundle, and the egress mapping.

        Args:
            ca_path: Custom CA bundle to verify against, or ``None`` for the
                default.

        Returns:
            A new ``curl_cffi`` session. Not cached here -- each caller owns its
            own, and :meth:`_reset_curl_session` rebuilds the API leg's through
            this path when Cloudflare blocks it.
        """
        kwargs: dict = {"impersonate": _CODEX_IMPERSONATE}
        if ca_path:
            kwargs["verify"] = ca_path

        # Egress must be applied at construction: _reset_curl_session() rebuilds
        # the API session mid-request when Cloudflare blocks us, and the rebuild
        # comes back through here.
        _egress = get_egress()
        if _egress is not None:
            kwargs["proxies"] = _egress.proxies_dict()
            # curl_cffi reads the ambient proxy environment; aiohttp does not.
            # A user's NO_PROXY matching the upstream host silently defeats
            # `proxies=` and sends provider traffic -- prompts on the API leg,
            # refresh tokens and API keys on the OAuth leg -- straight past a
            # configured gateway, with no error and no log line. Setting
            # CURLOPT_NOPROXY explicitly wins over the environment, which is the
            # only way to make the mapping mean what invariant I3 says it means.
            # Measured against curl_cffi 0.16.3; pinned by the dependency
            # contract in tests/test_curl_cffi_transport_contract.py.
            kwargs["curl_options"] = {CurlOpt.NOPROXY: ""}

        return curl_cffi.requests.AsyncSession(**kwargs)

    @property
    def _oauth_curl_session(self) -> curl_cffi.requests.AsyncSession:
        """Long-lived curl_cffi session for OAuth token requests.

        Separate from :attr:`_curl_session` even though both impersonate the
        same client, for two reasons that have nothing to do with identity:

        * an ``AsyncSession`` owns a bounded pool of curl handles, and a
          streaming completion holds its handle for the life of the stream, so a
          refresh sharing the pool would queue behind in-flight completions --
          while holding the session's refresh lock, blocking every other request
          for that account;
        * cookies are host-scoped, and this leg addresses ``auth.openai.com``
          while the API leg addresses ``chatgpt.com``, so one jar would hold
          both hosts' cookies for the bridge's lifetime and replay the auth
          host's across every account the bridge serves.

        Sharing would buy nothing observable: the two legs never share a
        connection or a cookie, only a fingerprint, which they get from
        :meth:`_new_curl_session` either way.
        """
        if self._oauth_curl_session_instance is None:
            self._oauth_curl_session_instance = self._new_curl_session(_resolve_ca_cert_path())
            logger.debug("Created curl_cffi OAuth session with impersonate=%s", _CODEX_IMPERSONATE)
        return self._oauth_curl_session_instance

    async def aclose(self) -> None:
        """Close both curl sessions this adapter owns.

        The serving leg and the OAuth refresh leg hold separate handle pools and
        separate cookie jars (see :attr:`_oauth_curl_session`), so both are
        released, and each is released independently of the other: a process
        that only ever logged in has built the second and not the first.

        Both attributes are detached **before** either session is closed.  The
        builders above test for absence only and consult no ``closed`` flag, so a
        session left in place after a failed close would be handed back for the
        rest of the process's life — and ``stop_async`` contains that failure, so
        it would be silent as well as permanent.

        Raises:
            Exception: Whatever a session's ``close()`` raises, after both have
                been attempted.  Propagated rather than swallowed here: the
                containment decision belongs to
                :meth:`~kitty.bridge.server.BridgeServer.stop_async`, which owns
                the shutdown, not to the adapter.
        """
        # Detached first, so neither a failure nor an early return can strand a
        # dead session on the adapter.
        serving, self._curl_session_instance = self._curl_session_instance, None
        oauth, self._oauth_curl_session_instance = self._oauth_curl_session_instance, None
        # The OAuth leg closes in a `finally`: the two legs own separate handle
        # pools, so a serving-leg failure must not strand the other one detached
        # and unclosed, which is unreachable by any later call.
        try:
            if serving is not None:
                await serving.close()
        finally:
            if oauth is not None:
                await oauth.close()

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_account_id(id_token: str) -> str | None:
        """Extract chatgpt_account_id from the JWT payload (no sig verify)."""
        try:
            payload_b64 = id_token.split(".")[1]
            # Add padding (modulo to avoid over-padding when already aligned)
            missing = (4 - len(payload_b64) % 4) % 4
            payload_b64 += "=" * missing
            payload = json.loads(__import__("base64").urlsafe_b64decode(payload_b64))
            auth_ns = payload.get("https://api.openai.com/auth", {})
            account_id = auth_ns.get("chatgpt_account_id")
            return str(account_id) if account_id is not None else None
        except Exception:
            return None

    @staticmethod
    def _build_user_agent() -> str:
        """Build a User-Agent string matching the Codex CLI format.

        Codex CLI format: ``codex_cli_rs/<version> (<os_type> <os_version>; <arch>)``

        Matches ``get_codex_user_agent()`` in
        ``codex-rs/login/src/auth/default_client.rs``.

        Returns:
            The impersonated Codex CLI user-agent, from
            :func:`kitty.codex_identity.build_codex_user_agent` -- the same
            source :meth:`_build_codex_headers` reads the ``version`` header
            from, and the same one the OAuth token leg presents (KBR-161).

        The version is deliberately **not** ``kitty.__version__`` (KBR-8), and
        deliberately not a copy held here: it lives in
        :mod:`kitty.codex_identity` because :mod:`kitty.auth` presents it too,
        and two sources is the defect itself.  See
        ``.system_design/TEST_SUITE.md`` finding F1 and 4.3 C1.
        """
        return codex_identity.build_codex_user_agent()

    def _build_codex_headers(self, access_token: str, id_token: str) -> dict[str, str]:
        """Build headers matching the Codex CLI (reqwest + rustls).

        Matches the headers sent by the real Codex CLI binary:
        - User-Agent: codex_cli_rs format (not a browser)
        - Accept: text/event-stream (Codex backend requires streaming)
        - No Origin/Referer (not a browser request)
        - Authorization: Bearer (from OAuth)
        - ChatGPT-Account-Id: from JWT (if present)

        NOTE: Do NOT set ``originator: codex_cli_rs`` **on this body**.  The
        Codex *backend* (``api.openai.com/v1/responses``) triggers strict tool
        validation when ``originator`` is present and only accepts Codex CLI's
        built-in tools, so the API leg deliberately omits it.  The **auth
        host** (``auth.openai.com``) was probed on 2026-09-15 and is
        indifferent -- ``kitty.auth.oauth_session.token_request_headers``
        sends ``originator`` on the four OAuth token POSTs.  See
        ``.system_design/TEST_SUITE.md`` §4.5 C4a for the decision and the
        probe evidence.
        """
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {access_token}",
            "User-Agent": self._build_user_agent(),
            "version": codex_identity.CODEX_CLI_VERSION,
        }
        account_id = self._extract_account_id(id_token)
        if account_id:
            headers["ChatGPT-Account-Id"] = account_id
        return headers

    def _load_session(self, cc_request: dict) -> OAuthSession:
        """Load the OAuthSession from the resolved key file path."""
        key = cc_request.get("_resolved_key")
        if not key:
            raise ProviderError("Missing OAuth session file path (_resolved_key)")
        session_file = Path(key)
        if not session_file.exists():
            raise ProviderError(f"OAuth session file not found: {session_file}")

        stat = session_file.stat()
        cache_key = str(session_file.resolve())
        cached = self._oauth_session_cache.get(cache_key)
        if cached is not None:
            cached_mtime_ns, cached_size, cached_session = cached
            if cached_mtime_ns == stat.st_mtime_ns and cached_size == stat.st_size:
                return cached_session

        session = OAuthSession.load(session_file)
        self._oauth_session_cache[cache_key] = (stat.st_mtime_ns, stat.st_size, session)
        return session

    def _update_session_cache_stat(self, session: OAuthSession) -> None:
        """Refresh cache metadata after a session writes rotated tokens."""
        if not session._file_path:
            return
        session_file = Path(session._file_path)
        with contextlib.suppress(OSError):
            stat = session_file.stat()
            cache_key = str(session_file.resolve())
            self._oauth_session_cache[cache_key] = (stat.st_mtime_ns, stat.st_size, session)

    def _invalidate_session_cache(self, cc_request: dict) -> None:
        """Remove the cached session entry so next _load_session reads from disk."""
        key = cc_request.get("_resolved_key")
        if not key:
            return
        cache_key = str(Path(key).resolve())
        self._oauth_session_cache.pop(cache_key, None)

    def _reset_curl_session(self) -> None:
        """Discard the current curl session so a fresh one is created on next use."""
        self._curl_session_instance = None

    @staticmethod
    def _handle_curl_error(exc: Exception) -> ProviderError:
        """Map curl_cffi transport exceptions to ProviderError."""
        exc_msg = str(exc).lower()
        if "timed out" in exc_msg or "timeout" in exc_msg:
            return ProviderError(f"Codex backend request timed out: {exc}")
        if "connection" in exc_msg:
            return ProviderError(f"Codex backend connection failed: {exc}")
        return ProviderError(f"Codex backend request failed: {exc}")

    @staticmethod
    def _is_transient_stream_error(exc: Exception) -> bool:
        """Check if a stream error is transient and worth retrying.

        curl error 56 (RECV_ERROR / "Connection closed abruptly") is the
        most common transient error for SSE streams — the server resets the
        connection mid-stream, often due to idle timeouts or load balancer
        teardown.  The Codex CLI (reqwest) retries these automatically.
        """
        msg = str(exc).lower()
        return "curl: (56)" in msg or "connection closed" in msg or "recv error" in msg

    @staticmethod
    def _filter_cloudflare_cookies(cookies: curl_cffi.requests.Cookies) -> int:
        """Remove non-Cloudflare cookies for ChatGPT hosts from the cookie jar.

        Codex CLI uses a strict allowlist of known Cloudflare cookie names
        (``__cf_bm``, ``cf_clearance``, etc.) and discards everything else
        for ``chatgpt.com``, ``chat.openai.com``, ``chatgpt-staging.com``,
        and their subdomains.  This prevents stale session or auth cookies
        from triggering Cloudflare bot detection.

        Args:
            cookies: The ``curl_cffi`` Cookies object (wraps ``http.cookiejar.CookieJar``).

        Returns:
            Number of cookies removed.
        """
        jar = cookies.jar
        to_remove = []
        for cookie in jar:
            if not _is_chatgpt_host(cookie.domain):
                continue
            if cookie.name in _CF_COOKIE_ALLOWLIST or cookie.name.startswith(_CF_COOKIE_PREFIX):
                continue
            to_remove.append(cookie)

        for cookie in to_remove:
            jar.clear(cookie.domain, cookie.path, cookie.name)

        if to_remove:
            logger.debug(
                "Filtered %d non-CF cookies from chatgpt hosts: %s",
                len(to_remove),
                [c.name for c in to_remove],
            )

        return len(to_remove)

    @staticmethod
    def _log_cf_cookies(cookies: curl_cffi.requests.Cookies) -> None:
        """Log which Cloudflare cookies are present for ChatGPT hosts."""
        jar = cookies.jar
        cf_cookies = [
            f"{c.name}={(c.value or '')[:8]}..." if len(c.value or "") > 8 else f"{c.name}={c.value or ''}"
            for c in jar
            if _is_chatgpt_host(c.domain) and (c.name in _CF_COOKIE_ALLOWLIST or c.name.startswith(_CF_COOKIE_PREFIX))
        ]
        if cf_cookies:
            logger.debug("CF cookies present for chatgpt hosts (%d): %s", len(cf_cookies), cf_cookies)
        else:
            logger.debug("No CF cookies present for chatgpt hosts")

    _ALLOWED_RESPONSES_PARAMS = frozenset(
        {
            "model",
            "stream",
            "store",
            "instructions",
            "input",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "include",
            "reasoning",
        }
    )

    @staticmethod
    def _prepare_responses_body(cc_request: dict, original_body: dict) -> dict:
        """Clean a Responses API request for the Codex backend.

        The Codex backend uses strict parameter validation — it rejects
        any parameter not in the Codex CLI's allowlist (e.g.
        ``max_output_tokens``, ``temperature``, ``strict`` on tools).
        This method builds a clean body from only the allowed fields.

        The **model** is the one exception to "only the allowed fields of
        ``original_body``".  It is read from ``cc_request``, which
        :meth:`~kitty.bridge.server.BridgeServer._normalize_model` has already
        replaced with the profile's model and provider-normalised.  Reading it
        from ``original_body`` instead shipped whatever model the agent asked
        for and silently discarded the profile's, which is the product's whole
        purpose (KBR-160).  The expression deliberately matches
        :meth:`_cc_to_responses` exactly, so this adapter's two body builders
        cannot drift apart again.

        ``.get`` with a default, not ``or``, and the difference is deliberate:
        ``.get`` substitutes only for an **absent** key, so a present-but-falsy
        model would pass straight through rather than become ``_FALLBACK_MODEL``.
        Neither state is reachable, so the two spellings agree — but only
        because of an invariant held elsewhere:
        :meth:`~kitty.bridge.server.BridgeServer._normalize_model` overwrites
        ``cc_request["model"]`` whenever the profile sets one, and
        ``Profile.model`` is a required field that rejects empty and
        whitespace-only values.  The key is therefore always present and always
        truthy here, and both the default and the falsy branch are dead.

        The inbound translator is **not** what guarantees this:
        ``ResponsesTranslator.translate_request`` reads
        ``responses_request.get("model", "")``, so a body with no ``model``
        reaches this method as ``""`` and would ship as ``""`` if the profile
        invariant were ever removed.  Measured, not assumed.

        Args:
            cc_request: The normalized request.  Only its ``model`` is read;
                every other field of the shipped body comes from the agent's own
                body, and the internal keys this dict carries must not leak.
            original_body: The agent's inbound Responses API body, verbatim.

        Returns:
            A body carrying only the parameters the Codex backend accepts.
        """
        # Log dropped parameters so users understand why settings don't apply
        dropped = set(original_body) - OpenAISubscriptionAdapter._ALLOWED_RESPONSES_PARAMS
        if dropped:
            logger.debug("Codex backend unsupported parameters (dropped): %s", sorted(dropped))

        # Only pass parameters that the Codex backend accepts.
        # Additional parameters cause 400 "Unsupported parameter: X".
        body: dict = {
            "model": cc_request.get("model", _FALLBACK_MODEL),
            "stream": True,
            "store": False,
        }

        if original_body.get("instructions"):
            body["instructions"] = original_body["instructions"]
        if original_body.get("input"):
            # Convert input_text → output_text in content parts
            # (Codex backend only supports output_text and refusal)
            body["input"] = _convert_content_types(original_body["input"])
        if original_body.get("tools"):
            # Strip ``strict`` — the Codex backend rejects it on tools
            tools = []
            for tool in original_body["tools"]:
                t = {k: v for k, v in tool.items() if k != "strict"}
                tools.append(t)
            body["tools"] = tools
        if original_body.get("tool_choice"):
            body["tool_choice"] = original_body["tool_choice"]
        if original_body.get("parallel_tool_calls") is not None:
            body["parallel_tool_calls"] = original_body["parallel_tool_calls"]
        if original_body.get("include"):
            body["include"] = original_body["include"]

        # Reasoning effort: pass through from original body or inject from metadata
        if original_body.get("reasoning"):
            body["reasoning"] = original_body["reasoning"]
        elif original_body.get("_reasoning_effort") and original_body["_reasoning_effort"] != "none":
            body["reasoning"] = {"effort": original_body["_reasoning_effort"]}

        return body

    # ── Custom transport ──────────────────────────────────────────────────

    async def make_request(self, cc_request: dict) -> dict:
        """Handle a non-streaming request via the Codex backend.

        The Codex backend requires streaming — ``stream: false`` is rejected
        with ``"Stream must be set to true"``.  We always send with
        ``stream: true`` and collect all SSE events into a single response.

        401 auth recovery matches Codex CLI's ``UnauthorizedRecovery``:
        1. Reload session from disk and retry
        2. Force-refresh OAuth token and retry
        3. If still 401, raise ``ProviderError``
        """
        original_body = cc_request.get("_original_body")
        if original_body:
            resp_body = self._prepare_responses_body(cc_request, original_body)
            if "reasoning" not in resp_body:
                effort = cc_request.get("_reasoning_effort")
                if effort and effort != "none":
                    resp_body["reasoning"] = {"effort": effort}
        else:
            resp_body = self._cc_to_responses(cc_request)

        # Codex backend requires streaming
        resp_body["stream"] = True

        # Auth recovery loop (Codex CLI: UnauthorizedRecovery state machine).
        # Step 0: initial attempt, Step 1: reload from disk, Step 2: force-refresh.
        resp: _CurlResponse | None = None
        got_401 = False
        for _auth_step in range(3):
            resp = None
            session = self._load_session(cc_request)

            force_refresh = _auth_step == 2
            try:
                access_token = await session.get_valid_api_key(
                    CurlTokenTransport(self._oauth_curl_session),
                    force_refresh=force_refresh,
                )
            except OAuthRefreshFailed as exc:
                err = ProviderError(
                    f"Authentication refresh failed. "
                    f"Please re-authenticate with 'kitty auth openai'. Details: {exc}"
                )
                err.http_status = 401
                raise err from exc

            self._update_session_cache_stat(session)
            headers = self._build_codex_headers(access_token, session.id_token)
            self._filter_cloudflare_cookies(self._curl_session.cookies)
            self._log_cf_cookies(self._curl_session.cookies)

            got_401 = False
            # General retry loop (5xx, CF 403, transport errors)
            for _attempt in range(_CODEX_RETRY_MAX_ATTEMPTS + 1):
                try:
                    resp = await self._curl_session.post(
                        _CODEX_BACKEND_URL,
                        json=resp_body,
                        headers=headers,
                        timeout=_CODEX_TIMEOUT,
                    )
                except Exception as exc:
                    if _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                        logger.debug(
                            "Codex backend transport error (attempt %d/%d): %s",
                            _attempt + 1,
                            _CODEX_RETRY_MAX_ATTEMPTS + 1,
                            exc,
                        )
                        await asyncio.sleep(_codex_backoff(_attempt + 1))
                        continue
                    raise self._handle_curl_error(exc) from exc

                if resp.status_code >= 400:
                    raw = resp.text

                    # Cloudflare block — retry with specialized handling
                    if self._is_cloudflare_block(resp.status_code, raw):
                        cf_sig = get_cloudflare_signature(raw)
                        logger.debug(
                            "CF block detected in make_request: signature=%s, body_len=%d",
                            cf_sig,
                            len(raw),
                        )
                        if _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                            if _attempt == 0:
                                logger.info(
                                    "CF block: refreshing session and curl connection before retry",
                                )
                                with contextlib.suppress(Exception):
                                    self._invalidate_session_cache(cc_request)
                                    self._reset_curl_session()
                                    session = self._load_session(cc_request)
                                    self._update_session_cache_stat(session)
                            logger.warning(
                                "Codex backend blocked by Cloudflare challenge (signature=%s), retrying",
                                cf_sig,
                            )
                            await asyncio.sleep(_codex_backoff(_attempt + 1))
                            continue
                        logger.warning("Codex backend blocked by Cloudflare challenge after retries")
                        raise self.map_error(resp.status_code, {"error": {"message": raw}})

                    # 5xx server error — retry if attempts remain
                    if resp.status_code >= 500 and _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                        logger.debug(
                            "Codex backend %d error (attempt %d/%d), retrying",
                            resp.status_code,
                            _attempt + 1,
                            _CODEX_RETRY_MAX_ATTEMPTS + 1,
                        )
                        await asyncio.sleep(_codex_backoff(_attempt + 1))
                        continue

                    # 401 — auth recovery (break retry loop, advance recovery)
                    if resp.status_code == 401:
                        got_401 = True
                        break

                    # Non-retryable error (4xx except CF/401) — raise immediately
                    body = {}
                    with contextlib.suppress(Exception):
                        body = json.loads(raw)
                    if not body:
                        body = {"error": {"message": raw}}
                    err = self.map_error(resp.status_code, body)
                    self._attach_retry_after(err, resp)
                    raise err
                break  # success — exit retry loop

            if not got_401:
                break  # success or non-401 error already raised

            # Log recovery step
            if _auth_step == 0:
                logger.warning("Codex backend 401: reloading session from disk")
            elif _auth_step == 1:
                logger.warning("Codex backend 401: forcing token refresh")

        # Auth recovery exhausted — still 401
        if resp is None:
            raise ProviderError("Codex backend returned no response")
        if got_401:
            logger.warning("Codex backend 401: auth recovery exhausted")
            raw = resp.text
            body = {}
            with contextlib.suppress(Exception):
                body = json.loads(raw)
            if not body:
                body = {"error": {"message": raw}}
            raise self.map_error(401, body)

        # Read the full streamed response.  Do NOT call resp.close() —
        # curl_cffi's internal cleanup callback releases the handle back to
        # the session pool.  Calling close() frees the curl handle, causing a
        # TypeError when the cleanup callback subsequently tries to release it.
        raw = resp.content
        if not raw:
            raise ProviderError("Codex backend returned an empty response body")
        return self._parse_sse_to_response(raw)

    async def stream_request(
        self,
        cc_request: dict,
        write: Callable[[bytes], Awaitable[None]],
    ) -> None:
        """Handle a streaming request via the Codex backend.

        If ``_original_body`` is present (Responses API path), forwards the
        Responses API request directly and passes SSE events through.
        Otherwise converts from CC to Responses API format.

        401 auth recovery matches Codex CLI's ``UnauthorizedRecovery``:
        1. Reload session from disk and retry
        2. Force-refresh OAuth token and retry
        3. If still 401, raise ``ProviderError``
        """
        original_body = cc_request.get("_original_body")
        if original_body:
            resp_body = self._prepare_responses_body(cc_request, original_body)
            if "reasoning" not in resp_body:
                effort = cc_request.get("_reasoning_effort")
                if effort and effort != "none":
                    resp_body["reasoning"] = {"effort": effort}
        else:
            resp_body = self._cc_to_responses(cc_request)

        # Debug: log the full request body for diagnosis
        logger.debug(
            "Codex backend request: %s",
            json.dumps(resp_body, indent=2, ensure_ascii=False)[:3000],
        )

        # Auth recovery loop (Codex CLI: UnauthorizedRecovery state machine).
        # Step 0: initial attempt, Step 1: reload from disk, Step 2: force-refresh.
        got_401 = False
        resp: _CurlResponse | None = None
        for _auth_step in range(3):
            resp = None
            session = self._load_session(cc_request)

            force_refresh = _auth_step == 2
            try:
                access_token = await session.get_valid_api_key(
                    CurlTokenTransport(self._oauth_curl_session),
                    force_refresh=force_refresh,
                )
            except OAuthRefreshFailed as exc:
                err = ProviderError(
                    f"Authentication refresh failed. "
                    f"Please re-authenticate with 'kitty auth openai'. Details: {exc}"
                )
                err.http_status = 401
                raise err from exc

            self._update_session_cache_stat(session)
            headers = self._build_codex_headers(access_token, session.id_token)
            self._filter_cloudflare_cookies(self._curl_session.cookies)
            self._log_cf_cookies(self._curl_session.cookies)

            got_401 = False
            last_exc: Exception | None = None
            _stream_attempt = 0
            # General retry loop (5xx, CF 403, transport errors)
            for _attempt in range(_CODEX_RETRY_MAX_ATTEMPTS + 1):
                try:
                    resp = await self._curl_session.post(
                        _CODEX_BACKEND_URL,
                        json=resp_body,
                        headers=headers,
                        timeout=_CODEX_TIMEOUT,
                        stream=True,
                    )
                except Exception as exc:
                    if _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                        logger.debug(
                            "Codex backend transport error (attempt %d/%d): %s",
                            _attempt + 1,
                            _CODEX_RETRY_MAX_ATTEMPTS + 1,
                            exc,
                        )
                        await asyncio.sleep(_codex_backoff(_attempt + 1))
                        continue
                    raise self._handle_curl_error(exc) from exc

                if resp.status_code >= 400:
                    raw = resp.text

                    # Cloudflare block — retry with specialized handling
                    if self._is_cloudflare_block(resp.status_code, raw):
                        cf_sig = get_cloudflare_signature(raw)
                        logger.debug(
                            "CF block detected in stream_request: signature=%s, body_len=%d",
                            cf_sig,
                            len(raw),
                        )
                        if _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                            if _attempt == 0:
                                logger.info(
                                    "CF block: refreshing session and curl connection before retry",
                                )
                                with contextlib.suppress(Exception):
                                    self._invalidate_session_cache(cc_request)
                                    self._reset_curl_session()
                                    session = self._load_session(cc_request)
                                    self._update_session_cache_stat(session)
                            logger.warning(
                                "Codex backend blocked by Cloudflare challenge (signature=%s), retrying",
                                cf_sig,
                            )
                            await asyncio.sleep(_codex_backoff(_attempt + 1))
                            continue
                        logger.warning("Codex backend blocked by Cloudflare challenge after retries")
                        raise self.map_error(resp.status_code, {"error": {"message": raw}})

                    # 5xx server error — retry if attempts remain
                    if resp.status_code >= 500 and _attempt < _CODEX_RETRY_MAX_ATTEMPTS:
                        logger.debug(
                            "Codex backend %d error (attempt %d/%d), retrying",
                            resp.status_code,
                            _attempt + 1,
                            _CODEX_RETRY_MAX_ATTEMPTS + 1,
                        )
                        await asyncio.sleep(_codex_backoff(_attempt + 1))
                        continue

                    # 401 — auth recovery (break retry loop, advance recovery)
                    if resp.status_code == 401:
                        got_401 = True
                        break

                    # Non-retryable error — raise immediately
                    body = {}
                    with contextlib.suppress(Exception):
                        body = json.loads(raw)
                    logger.debug("Codex backend error %d: %s", resp.status_code, raw[:500])
                    if not body:
                        body = {"error": {"message": raw}}
                    err = self.map_error(resp.status_code, body)
                    self._attach_retry_after(err, resp)
                    raise err

                # Stream SSE chunks to the downstream client.  Do NOT call
                # resp.close() — curl_cffi's internal cleanup callback releases
                # the handle back to the session pool when the stream task completes.
                wrote = False
                try:
                    async for chunk in resp.aiter_content():
                        if chunk:
                            # Strip UTF-8 BOM that some responses include
                            cleaned = chunk.replace(b"\xef\xbb\xbf", b"")
                            if cleaned:
                                wrote = True
                                await write(cleaned)
                    # Stream completed successfully
                    return
                except Exception as exc:
                    # Written bytes may already be on the client's stream; a retry would append
                    # its attempt after them (KBR-183, §11 Q14(a)), so only a clean reset is retried.
                    if (
                        not wrote
                        and self._is_transient_stream_error(exc)
                        and _stream_attempt < _STREAM_RECV_ERROR_RETRIES
                    ):
                        _stream_attempt += 1
                        logger.info(
                            "Codex backend stream reset (attempt %d/%d), retrying: %s",
                            _stream_attempt,
                            _STREAM_RECV_ERROR_RETRIES + 1,
                            exc,
                        )
                        last_exc = exc
                        continue
                    # Non-transient or retries exhausted — surface the error
                    raise self._handle_curl_error(exc) from exc

            if not got_401:
                break  # success or non-401 error already raised

            # Log recovery step
            if _auth_step == 0:
                logger.warning("Codex backend 401: reloading session from disk")
            elif _auth_step == 1:
                logger.warning("Codex backend 401: forcing token refresh")

        # Auth recovery exhausted — still 401
        if resp is None:
            raise ProviderError("Codex backend returned no response")
        if got_401:
            logger.warning("Codex backend 401: auth recovery exhausted")
            raw = resp.text
            body = {}
            with contextlib.suppress(Exception):
                body = json.loads(raw)
            if not body:
                body = {"error": {"message": raw}}
            raise self.map_error(401, body)

        # Should not reach here, but guard against it
        if last_exc:
            raise self._handle_curl_error(last_exc) from last_exc

    def _cc_to_responses(self, cc_request: dict) -> dict:
        """Convert a CC (Chat Completions) request to Responses API format.

        This is used when the client sends a Chat Completions request
        (e.g. via /v1/chat/completions) to an openai_subscription profile.
        """
        # CC params that have no Responses API equivalent
        _cc_only_params = frozenset(
            {
                "temperature",
                "top_p",
                "max_tokens",
                "max_completion_tokens",
                "frequency_penalty",
                "presence_penalty",
                "logprobs",
                "top_logprobs",
                "response_format",
                "stop",
                "n",
                "stream_options",
                "seed",
                "logit_bias",
            }
        )
        dropped = set(cc_request) & _cc_only_params
        if dropped:
            logger.debug("CC parameters with no Codex equivalent (dropped): %s", sorted(dropped))

        messages = cc_request.get("messages", [])
        instructions = ""
        input_items = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                instructions += (content + "\n") if instructions else content

            elif role == "assistant":
                # Assistant message — may contain text and/or tool_calls
                item: dict = {
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                }
                if content:
                    item["content"].append({"type": "output_text", "text": str(content)})
                for tc in msg.get("tool_calls", []):
                    func = tc.get("function", {})
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.get("id", ""),
                            "name": func.get("name", ""),
                            "arguments": func.get("arguments", ""),
                        }
                    )
                if item["content"]:
                    input_items.append(item)

            elif role == "user":
                # KBR-222: a list-form content flattens to its text parts --
                # str() would put a Python repr of the parts list into the
                # prompt. An image-only list flattens to empty text and is
                # then dropped by the truthiness check (G28-shaped residue).
                text = (
                    content
                    if isinstance(content, str)
                    else "\n".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                )
                if text:
                    input_items.append(
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": text}],
                        }
                    )

            elif role == "tool":
                # Tool result → function_call_output
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.get("tool_call_id", ""),
                        "output": str(content),
                    }
                )

        body: dict = {
            "model": cc_request.get("model", _FALLBACK_MODEL),
            "input": input_items,
            "stream": True,
            "store": False,
        }
        if instructions:
            body["instructions"] = instructions.strip()

        # Map tools from CC format to Responses API format
        cc_tools = cc_request.get("tools", [])
        if cc_tools:
            resp_tools = []
            for tool in cc_tools:
                func = tool.get("function", {})
                resp_tools.append(
                    {
                        "type": "function",
                        "name": func.get("name", ""),
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {}),
                    }
                )
            body["tools"] = resp_tools

        if cc_request.get("tool_choice"):
            body["tool_choice"] = _responses_tool_choice(cc_request["tool_choice"])
        # KBR-214: the Messages ingress now produces this knob, and the Codex
        # allowlist accepts it -- `_prepare_responses_body` already forwards it.
        if cc_request.get("parallel_tool_calls") is not None:
            body["parallel_tool_calls"] = cc_request["parallel_tool_calls"]

        # Inject reasoning effort from normalized metadata
        effort = cc_request.get("_reasoning_effort")
        if effort and effort != "none":
            body["reasoning"] = {"effort": effort}

        # NOTE: Do NOT include max_output_tokens or temperature —
        # the Codex backend rejects them with 400 "Unsupported parameter".

        return body

    @staticmethod
    def _parse_sse_to_response(raw: bytes) -> dict:
        """Parse a full SSE stream from the Codex backend into a CC response.

        Extracts text content, tool calls, usage, and model info from the
        Responses API SSE events.
        """
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        tool_args: dict[str, str] = {}  # call_id → accumulated args
        model = ""
        finish_reason = "stop"
        usage: dict = {}

        for line in raw.decode("utf-8", errors="replace").split("\n"):
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            if event_type == "response.output_text.delta":
                delta = event.get("delta", "")
                if delta:
                    text_parts.append(delta)

            elif event_type == "response.function_call_arguments.delta":
                call_id = event.get("call_id", "")
                delta = event.get("delta", "")
                tool_args[call_id] = tool_args.get(call_id, "") + delta

            elif event_type == "response.function_call_arguments.done":
                # Some backends send the complete arguments in a done event
                call_id = event.get("call_id", "")
                args = event.get("arguments", "")
                if call_id and args and not tool_args.get(call_id):
                    tool_args[call_id] = args

            elif event_type == "response.output_item.added":
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    idx = len(tool_calls)
                    tool_calls.append(
                        {
                            "index": idx,
                            "id": item.get("call_id", f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": item.get("name", ""),
                                "arguments": "",
                            },
                        }
                    )

            elif event_type == "response.output_item.done":
                # Some backends include full item data in the done event
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    call_id = item.get("call_id", "")
                    # Check if we already registered this call from .added
                    existing = next((tc for tc in tool_calls if tc["id"] == call_id), None)
                    if existing is None:
                        idx = len(tool_calls)
                        tool_calls.append(
                            {
                                "index": idx,
                                "id": call_id or f"call_{idx}",
                                "type": "function",
                                "function": {
                                    "name": item.get("name", ""),
                                    "arguments": item.get("arguments", ""),
                                },
                            }
                        )
                        if call_id and item.get("arguments"):
                            tool_args[call_id] = item["arguments"]
                    elif call_id and item.get("arguments") and not tool_args.get(call_id):
                        # Update args if not yet captured via delta events
                        tool_args[call_id] = item["arguments"]

            elif event_type == "response.completed":
                resp_data = event.get("response", {})
                model = resp_data.get("model", model)
                resp_usage = resp_data.get("usage", {})
                if resp_usage:
                    usage = resp_usage
                status = resp_data.get("status", "completed")
                if status == "incomplete":
                    finish_reason = "length"

                # Check for tool calls embedded in completed output items
                for item in resp_data.get("output", []):
                    if item.get("type") == "function_call":
                        call_id = item.get("call_id", "")
                        existing = next((tc for tc in tool_calls if tc["id"] == call_id), None)
                        if existing is None:
                            idx = len(tool_calls)
                            tool_calls.append(
                                {
                                    "index": idx,
                                    "id": call_id or f"call_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name", ""),
                                        "arguments": item.get("arguments", ""),
                                    },
                                }
                            )
                            if call_id and item.get("arguments"):
                                tool_args[call_id] = item["arguments"]
                        elif call_id and item.get("arguments") and not tool_args.get(call_id):
                            tool_args[call_id] = item["arguments"]

            else:
                # Log unknown event types for debugging
                logger.debug("Unknown Codex SSE event type: %s", event_type)

        # Finalize tool call arguments
        for tc in tool_calls:
            call_id = tc["id"]
            tc["function"]["arguments"] = tool_args.get(call_id, "")

        # Debug: warn if tool calls have empty arguments (helps diagnose parsing issues)
        if tool_calls:
            for tc in tool_calls:
                if not tc["function"]["arguments"]:
                    logger.warning(
                        "Tool call '%s' (id=%s) has empty arguments after SSE parsing",
                        tc["function"]["name"],
                        tc["id"],
                    )
                    # Dump raw SSE for diagnosis
                    import tempfile

                    try:
                        dump_path = Path(tempfile.gettempdir()) / "kitty_codex_sse_dump.txt"
                        dump_path.write_bytes(raw)
                        logger.warning("Raw SSE dumped to %s", dump_path)
                    except Exception:
                        pass

        content = "".join(text_parts)
        message: dict = {"role": "assistant", "content": content or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:29]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }

    # ── Cloudflare detection ───────────────────────────────────────────────

    # Delegate to shared utility; keep thin wrapper for backward compat
    _is_cloudflare_block = staticmethod(is_cloudflare_block)

    @staticmethod
    def _parse_retry_after(value: object) -> int | None:
        """Parse a ``Retry-After`` hint, delegating to the shared rule.

        Args:
            value: The raw header value.

        Returns:
            Whole seconds, or ``None`` when the value carries no usable hint.
        """
        return parse_retry_after_seconds(value)

    def _attach_retry_after(self, err: Exception, resp: _CurlResponse) -> None:
        if not isinstance(err, ProviderError) or err.http_status != 429:
            return
        headers = getattr(resp, "headers", None) or {}
        retry_after = self._parse_retry_after(headers.get("Retry-After") or headers.get("retry-after"))
        if retry_after is not None:
            err.retry_after = retry_after
            logger.info("OpenAI subscription rate limited; retry_after=%ds", retry_after)

    def map_error(self, status_code: int, body: dict) -> ProviderError:
        """Translate an upstream status into a provider error.

        The exception text folds the upstream ``message`` field only, so an
        empty one renders bare (the 2026-10-29 incident); the bounded body
        rides along as ``upstream_body`` for the bridge's DEBUG diagnostic.

        Args:
            status_code: The upstream HTTP status.
            body: The parsed upstream body.

        Returns:
            The provider error carrying status text and bounded body.
        """
        err = self._map_error_by_status(status_code, body)
        err.upstream_body = self._bounded_upstream_body(body)
        return err

    def _map_error_by_status(self, status_code: int, body: dict) -> ProviderError:
        # pragma: no mutate block
        """Build the status-specific provider error.

        Args:
            status_code: The upstream HTTP status.
            body: The parsed upstream body.

        Returns:
            The provider error with its branch-specific wording.
        """
        error_obj = body.get("error", body)
        msg = error_obj.get("message", str(error_obj)) if isinstance(error_obj, dict) else str(error_obj)
        if status_code == 401:
            err = ProviderError(
                f"OpenAI subscription auth failed. Please re-authenticate with 'kitty auth openai'. Details: {msg}"
            )
            err.http_status = 401
            return err
        if status_code == 429:
            err = ProviderError(f"OpenAI subscription rate limited: {msg}")
            err.http_status = 429
            return err
        if status_code == 403:
            if is_cloudflare_block(403, msg):
                err = ProviderError(
                    "Cloudflare bot detection blocked the Codex backend request. "
                    "This may be transient — a retry after a short delay may resolve it. "
                    "This is not an API key problem."
                )
                err.is_cloudflare = True
                err.http_status = 403
                return err
            err = ProviderError(f"OpenAI subscription access denied: {msg}")
            err.http_status = 403
            return err
        if status_code >= 500:
            err = ProviderError(f"OpenAI subscription server error {status_code}: {msg}")
            err.http_status = status_code
            return err
        err = ProviderError(f"OpenAI subscription error {status_code}: {msg}")
        err.http_status = status_code
        return err
