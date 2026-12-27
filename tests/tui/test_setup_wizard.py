"""Tests for setup wizard — first-run profile creation."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from itertools import cycle
from unittest.mock import AsyncMock, patch

import pytest

from kitty.auth.oauth_session import OAuthSession
from kitty.cli.setup_cmd import run_setup_wizard
from kitty.credentials.file_backend import FileBackend
from kitty.credentials.store import CredentialError, CredentialStore
from kitty.profiles.schema import PROVIDER_LABELS, Profile
from kitty.profiles.store import ProfileStore

# Patch targets for setup_cmd (it imports directly)
_MOD = "kitty.cli.setup_cmd"


@contextmanager
def _mock_tty():
    """Context manager presenting both standard streams as terminals.

    Both since KBR-204: the interactivity guard now requires stdout as well as
    stdin. KBR-218 added a sibling patch on ``_handle_attached`` so the
    "simulated interactivity" semantics survive the Windows branch of
    ``can_interact``.
    """
    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("sys.stdout.isatty", return_value=True),
        # KBR-218: Windows reads `_handle_attached`, not isatty.
        # create=True because the attribute does not exist at the test commit.
        patch(
            "kitty.tui.prompts._handle_attached",
            side_effect=cycle([True, True]),
            create=True,
        ),
    ):
        yield


@pytest.fixture()
def store(tmp_path: object) -> ProfileStore:
    return ProfileStore(path=tmp_path / "profiles.json")  # type: ignore[arg-type]


@pytest.fixture()
def cred_store(tmp_path: object) -> CredentialStore:
    return CredentialStore(backends=[FileBackend(path=tmp_path / "creds.json")])  # type: ignore[arg-type]


class TestRunSetupWizard:
    def test_non_tty_raises(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Setup wizard rejects non-TTY with deterministic error."""
        with (
            patch("sys.stdin.isatty", return_value=False),
            # KBR-218: Windows reads `_handle_attached`, not isatty, and a real
            # console on a developer's machine would otherwise decide this test.
            patch("kitty.tui.prompts._handle_attached", return_value=False, create=True),
            pytest.raises(Exception, match="interactive"),
        ):
            run_setup_wizard(store, cred_store)

    def test_wizard_completes_all_steps(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Wizard completes all steps and returns a saved Profile."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-test-api-key-12345"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "myprofile"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[True, False]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        assert profile.name == "myprofile"
        assert profile.provider == "zai_regular"
        assert profile.model == "gpt-4o"
        assert profile.is_default is True

        # Verify saved to store
        loaded = store.get("myprofile")
        assert loaded is not None
        assert loaded.name == "myprofile"

        # Verify credential saved
        key = cred_store.get(profile.auth_ref)
        assert key == "sk-test-api-key-12345"

    def test_default_profile_name_suggestion(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """When user enters empty profile name, defaults to provider name."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["novita"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["model-x", ""]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, False]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        assert profile.name == "novita"
        assert profile.provider == "novita"

    def test_profile_name_rejects_reserved(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Wizard rejects reserved names and retries."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "setup", "goodname"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[True, False]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        assert profile.name == "goodname"

    def test_profile_name_rejects_invalid_format(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Wizard rejects invalid name format and retries."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "BAD NAME!", "valid-name"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[True, False]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        assert profile.name == "valid-name"

    def test_connectivity_check_failure_warns(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Connectivity check failure warns but allows proceeding."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "test"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[True, True]),
            patch(f"{_MOD}._check_connectivity", return_value=False),
            patch(f"{_MOD}.print_warning") as mock_warn,
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        mock_warn.assert_called()

    def test_connectivity_check_success(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """Connectivity check success prints status."""
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "test"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[True, True]),
            patch(f"{_MOD}._check_connectivity", return_value=True),
            patch(f"{_MOD}.print_status") as mock_status,
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile is not None
        mock_status.assert_called()

    def test_wizard_reuses_existing_key(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """T22: wizard offers key reuse when same-provider profile exists; accepted → shared auth_ref."""
        import uuid as _uuid

        existing_ref = str(_uuid.uuid4())

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["minimax"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=existing_ref),
            patch(
                f"{_MOD}.prompt_confirm", side_effect=[True, True, False, False]
            ),  # reuse=True, default=True, backup=False, no conn.check
            patch(f"{_MOD}.prompt_secret") as mock_secret,
            patch(f"{_MOD}.prompt_text", side_effect=["moonshot-v1", "myprofile"]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile.auth_ref == existing_ref
        mock_secret.assert_not_called()

    def test_wizard_cancelled_at_provider_step_raises(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """T23: Cancelling provider selection raises NonTTYError."""
        from kitty.tui.prompts import NonTTYError

        with _mock_tty(), patch(f"{_MOD}.SelectionMenu.show", return_value=None), pytest.raises(NonTTYError):
            run_setup_wizard(store, cred_store)


# ---------------------------------------------------------------------------
# OAuth provider path in setup wizard
# ---------------------------------------------------------------------------


def _make_oauth_session() -> OAuthSession:
    return OAuthSession(
        client_id="app_test",
        access_token="at_test",
        refresh_token="rt_test",
        id_token="id_test",
        api_key="sk-test-oauth-key",
        access_token_expires_at=9999999999.0,
        api_key_expires_at=9999999999.0,
        _file_path=None,
    )


def _mock_run_oauth_for_provider(session: OAuthSession):
    """Create an async mock for run_oauth_for_provider."""

    async def _fake(profile_store, cred_store, provider):
        auth_ref = str(uuid.uuid4())
        config_dir = profile_store._path.parent
        persisted = OAuthSession.create_session_file(session, auth_ref, config_dir)
        cred_store.set(auth_ref, str(persisted._file_path))
        return auth_ref, str(persisted._file_path)

    return AsyncMock(side_effect=_fake)


class TestSetupWizardOAuth:
    def test_anthropic_subscription_checks_local_session_not_key_prompt(
        self,
        store: ProfileStore,
        cred_store: CredentialStore,
    ) -> None:
        """Create a tokenless profile from a validated Claude Code session."""
        from kitty.auth.claude_subscription import ClaudeSubscriptionStatus

        with (
            _mock_tty(),
            patch(
                f"{_MOD}.SelectionMenu.show",
                return_value=PROVIDER_LABELS["anthropic_subscription"],
            ),
            patch(
                "kitty.auth.claude_subscription.read_claude_subscription_status",
                return_value=ClaudeSubscriptionStatus(True, "pilot@example.test", "max", None),
            ) as status_reader,
            patch(f"{_MOD}.prompt_text", side_effect=["claude-opus", "anthropic-subscription"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, False]),
            patch(f"{_MOD}.prompt_secret") as prompt_secret,
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile.provider == "anthropic_subscription"
        assert cred_store.get(profile.auth_ref) is None
        status_reader.assert_called_once_with()
        prompt_secret.assert_not_called()

    def test_oauth_provider_launches_browser_not_key_prompt(
        self,
        store: ProfileStore,
        cred_store: CredentialStore,
    ) -> None:
        """When openai_subscription is selected, OAuth flow runs instead of API key prompt."""
        session = _make_oauth_session()

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["openai_subscription"]),
            patch("kitty.cli.auth_cmd.run_oauth_for_provider", _mock_run_oauth_for_provider(session)),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-6-sol", "my-openai"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, False]),  # backup=False, no conn check
            patch(f"{_MOD}.prompt_secret") as mock_secret,
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile.provider == "openai_subscription"
        assert profile.model == "gpt-6-sol"
        assert profile.name == "my-openai"
        mock_secret.assert_not_called()  # no API key prompt

    def test_oauth_provider_uses_default_model(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """OAuth provider uses default model when user enters empty string."""
        session = _make_oauth_session()

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["openai_subscription"]),
            patch("kitty.cli.auth_cmd.run_oauth_for_provider", _mock_run_oauth_for_provider(session)),
            patch(f"{_MOD}.prompt_text", side_effect=["", "openai-prof"]) as mock_text,
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, False]),  # backup=False, no conn check
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile.model == "gpt-6.2-sol"
        # KBR-322: the prompt advertises the value an empty answer produces.
        assert mock_text.call_args_list[0].args[0] == "Model (default: gpt-6.2-sol): "

    def test_anthropic_subscription_uses_default_model(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        """The subscription prompt offers a Claude default, not the OpenRouter example."""
        from kitty.auth.claude_subscription import ClaudeSubscriptionStatus

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["anthropic_subscription"]),
            patch(
                "kitty.auth.claude_subscription.read_claude_subscription_status",
                return_value=ClaudeSubscriptionStatus(True, "pilot@example.test", "max", None),
            ),
            patch(f"{_MOD}.prompt_text", side_effect=["", "anthropic-subscription"]),
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, False]),
        ):
            profile = run_setup_wizard(store, cred_store)

        assert profile.model == "claude-sonnet-5-6"


class TestSetupWizardBackupStep:
    """R9: wizard step 6 asks for the backup flag, defaulting to No."""

    def _run(self, store: ProfileStore, cred_store: CredentialStore, *, backup_answer: bool):
        # Seed a profile so the wizard is not on its first-profile path, where
        # "Set as default?" is skipped and the prompt order shifts.
        store.save(
            Profile(
                name="seed",
                provider="minimax",
                model="m",
                auth_ref=str(uuid.uuid4()),
            )
        )
        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-test-api-key-12345"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "myprofile"]),
            # set_default=False, backup=<answer>, connectivity=False. The
            # distinct set_default answer proves the values land on the
            # intended prompts rather than merely filling the list.
            patch(f"{_MOD}.prompt_confirm", side_effect=[False, backup_answer, False]) as mock_confirm,
        ):
            return run_setup_wizard(store, cred_store), mock_confirm

    def test_answering_yes_persists_backup_true(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        profile, _ = self._run(store, cred_store, backup_answer=True)

        assert profile.backup is True
        assert profile.is_default is False, "answers landed on the wrong prompts"

        saved = store.get("myprofile")
        assert saved is not None and saved.backup is True

    def test_answering_no_persists_backup_false(self, store: ProfileStore, cred_store: CredentialStore) -> None:
        profile, _ = self._run(store, cred_store, backup_answer=False)

        assert profile.backup is False
        assert profile.is_default is False

    def test_backup_question_is_asked_once_and_defaults_to_no(
        self, store: ProfileStore, cred_store: CredentialStore
    ) -> None:
        from kitty.cli.profile_cmd import BACKUP_PROMPT

        _profile, mock_confirm = self._run(store, cred_store, backup_answer=False)

        backup_calls = [c for c in mock_confirm.call_args_list if c.args and c.args[0] == BACKUP_PROMPT]
        assert len(backup_calls) == 1
        assert backup_calls[0].kwargs["default"] is False


class TestCredentialErrorOnSet:
    """KBR-291 round-4 pin: the wizard's `cred_store.set` wrappers.

    A backup-failed `CredentialError` from `FileBackend._read_raw_for_write`
    must surface as a clean `print_error` + SystemExit(1) at the wizard,
    not a raw traceback. Without the wrapper the recovery command itself
    dies — the KBR-154 diagnostic family this contract exists to prevent.
    """

    def test_new_key_branch_raises_systemexit_cleanly(self, store, cred_store, monkeypatch) -> None:
        def _boom(ref: str, value: str) -> None:
            raise CredentialError("simulated damage + failed backup")

        monkeypatch.setattr(cred_store, "set", _boom)

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=None),
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "someprofile"]),
            patch(f"{_MOD}.print_error") as mock_err,
            pytest.raises(SystemExit) as excinfo,
        ):
            run_setup_wizard(store, cred_store)

        assert excinfo.value.code == 1
        mock_err.assert_called_once()
        assert "simulated damage + failed backup" in str(mock_err.call_args)

    def test_reuse_rejection_branch_also_wrapped(self, store, cred_store, monkeypatch) -> None:
        """The reuse-declined branch has its own `cred_store.set` call
        with its own wrapper — both branches of the wizard key flow
        carry the contract."""
        existing_ref = str(uuid.uuid4())

        def _boom(ref: str, value: str) -> None:
            raise CredentialError("simulated damage + failed backup")

        monkeypatch.setattr(cred_store, "set", _boom)

        with (
            _mock_tty(),
            patch(f"{_MOD}.SelectionMenu.show", return_value=PROVIDER_LABELS["zai_regular"]),
            patch(f"{_MOD}._find_reusable_auth_ref", return_value=existing_ref),
            patch(f"{_MOD}.prompt_confirm", side_effect=[False]),  # decline reuse
            patch(f"{_MOD}.prompt_secret", return_value="sk-key"),
            patch(f"{_MOD}.prompt_text", side_effect=["gpt-4o", "someprofile"]),
            patch(f"{_MOD}.print_error") as mock_err,
            pytest.raises(SystemExit) as excinfo,
        ):
            run_setup_wizard(store, cred_store)

        assert excinfo.value.code == 1
        mock_err.assert_called_once()
        assert "simulated damage + failed backup" in str(mock_err.call_args)
