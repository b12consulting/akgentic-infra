"""Tests for ServerSettings and CommunitySettings models."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import pytest
from akgentic.catalog import ENV_VAR as CATALOG_PREFIXES_ENV_VAR
from akgentic.team.models import DeleteMode
from pydantic import ValidationError

from akgentic.infra.adapters.shared.channel_parser_registry import ChannelConfig
from akgentic.infra.server.settings import CommunitySettings, ServerSettings


class TestServerSettingsDefaults:
    """ServerSettings provides tier-agnostic configuration with defaults."""

    def test_default_host(self) -> None:
        """The server answers this machine only unless told otherwise."""
        settings = ServerSettings()
        assert settings.host == "127.0.0.1"

    def test_default_port(self) -> None:
        """Default port is 8000."""
        settings = ServerSettings()
        assert settings.port == 8000

    def test_no_workspaces_root_on_base(self) -> None:
        """ServerSettings does not have workspaces_root (community-specific)."""
        assert "workspaces_root" not in ServerSettings.model_fields

    def test_admin_list_all_teams_defaults_false(self) -> None:
        assert ServerSettings().admin_list_all_teams is False

    def test_description_settings_default_to_the_shared_constants(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both description fields default to DEFAULT_LLM_PROVIDER / DEFAULT_LLM_MODEL."""
        from akgentic.infra.server.settings import DEFAULT_LLM_MODEL, DEFAULT_LLM_PROVIDER

        monkeypatch.delenv("AKGENTIC_DESCRIPTION_PROVIDER", raising=False)
        monkeypatch.delenv("AKGENTIC_DESCRIPTION_MODEL", raising=False)
        settings = ServerSettings()
        assert (DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL) == ("openai", "gpt-6-luna")
        assert settings.description_provider == DEFAULT_LLM_PROVIDER
        assert settings.description_model == DEFAULT_LLM_MODEL


class TestServerSettingsEnvOverride:
    """ServerSettings loads from AKGENTIC_ prefixed env vars."""

    def test_host_from_env(self) -> None:
        """AKGENTIC_HOST overrides host field."""
        os.environ["AKGENTIC_HOST"] = "127.0.0.1"
        try:
            settings = ServerSettings()
            assert settings.host == "127.0.0.1"
        finally:
            del os.environ["AKGENTIC_HOST"]

    def test_port_from_env(self) -> None:
        """AKGENTIC_PORT overrides port field."""
        os.environ["AKGENTIC_PORT"] = "9000"
        try:
            settings = ServerSettings()
            assert settings.port == 9000
        finally:
            del os.environ["AKGENTIC_PORT"]

    def test_admin_list_all_teams_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AKGENTIC_ADMIN_LIST_ALL_TEAMS", "true")

        assert ServerSettings().admin_list_all_teams is True

    def test_description_settings_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AKGENTIC_DESCRIPTION_PROVIDER / _MODEL bind the two description fields."""
        monkeypatch.setenv("AKGENTIC_DESCRIPTION_PROVIDER", "openai-chat")
        monkeypatch.setenv("AKGENTIC_DESCRIPTION_MODEL", "gpt-4o-mini")

        settings = ServerSettings()

        assert settings.description_provider == "openai-chat"
        assert settings.description_model == "gpt-4o-mini"

    def test_stray_frontend_adapter_env_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A leftover AKGENTIC_FRONTEND_ADAPTER env var can never break boot.

        The frontend-adapter plugin system is removed. pydantic-settings
        ignores unknown env keys by default (``extra="ignore"``), so an
        operator's stale variable must neither reject construction nor
        surface as an attribute — on the base settings or the community
        subclass. This pins that a future ``extra="forbid"`` hardening
        cannot silently break operators' environments.
        """
        monkeypatch.setenv("AKGENTIC_FRONTEND_ADAPTER", "my.adapter.Class")
        for settings in (ServerSettings(), CommunitySettings()):
            assert not hasattr(settings, "frontend_adapter")


class TestServerSettingsLogLevel:
    """ServerSettings log_level field — validation and env override."""

    def test_default_log_level(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default log_level is INFO."""
        monkeypatch.delenv("AKGENTIC_LOG_LEVEL", raising=False)
        settings = ServerSettings()
        assert settings.log_level == "INFO"

    def test_log_level_from_env(self) -> None:
        """AKGENTIC_LOG_LEVEL overrides log_level field."""
        os.environ["AKGENTIC_LOG_LEVEL"] = "DEBUG"
        try:
            settings = ServerSettings()
            assert settings.log_level == "DEBUG"
        finally:
            del os.environ["AKGENTIC_LOG_LEVEL"]

    def test_log_level_case_insensitive(self) -> None:
        """AKGENTIC_LOG_LEVEL is normalized to uppercase."""
        os.environ["AKGENTIC_LOG_LEVEL"] = "debug"
        try:
            settings = ServerSettings()
            assert settings.log_level == "DEBUG"
        finally:
            del os.environ["AKGENTIC_LOG_LEVEL"]

    def test_invalid_log_level_falls_back(self) -> None:
        """Invalid AKGENTIC_LOG_LEVEL falls back to INFO with a warning."""

        os.environ["AKGENTIC_LOG_LEVEL"] = "TRACE"
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                settings = ServerSettings()
                assert settings.log_level == "INFO"
                assert len(w) == 1
                assert "TRACE" in str(w[0].message)
        finally:
            del os.environ["AKGENTIC_LOG_LEVEL"]


class TestServerSettingsModel:
    """ServerSettings extends BaseSettings."""

    def test_is_base_settings_subclass(self) -> None:
        """ServerSettings is a pydantic_settings BaseSettings subclass."""
        from pydantic_settings import BaseSettings

        assert issubclass(ServerSettings, BaseSettings)

    def test_field_descriptions_present(self) -> None:
        """All fields have descriptions."""
        for name, field_info in ServerSettings.model_fields.items():
            assert field_info.description is not None, f"Field {name} missing description"


# ---------------------------------------------------------------------------
# Reclassified from integration/test_adr003_tier_agnostic.py — TestSettingsHierarchy
# Pure model field inspection; no real app needed.
# ---------------------------------------------------------------------------


class TestSettingsHierarchy:
    """Verify ServerSettings / CommunitySettings hierarchy."""

    def test_server_settings_has_only_tier_agnostic_fields(self) -> None:
        """ServerSettings has only tier-agnostic fields.

        The exact field set, kept an equality. The two description fields are
        the generator's only configuration; they are listed here deliberately
        rather than by widening the check.
        """
        server_fields = set(ServerSettings.model_fields.keys())
        expected = {
            "host",
            "port",
            "log_level",
            "cors_origins",
            "allowed_hosts",
            "shutdown_drain_timeout",
            "shutdown_pre_drain_delay",
            "ws_reader_pool_size",
            "channels",
            "admin_list_all_teams",
            "catalog_model_type_prefixes",
            "description_provider",
            "description_model",
            "team_delete_mode",
            "workspace_delete_mode",
            "library_enabled",
        }
        assert server_fields == expected, (
            f"ServerSettings fields mismatch: got {server_fields}, expected {expected}"
        )

    def test_community_settings_extends_server_settings(self) -> None:
        """CommunitySettings is a subclass of ServerSettings."""
        assert issubclass(CommunitySettings, ServerSettings)
        community_own_fields = set(CommunitySettings.model_fields.keys()) - set(
            ServerSettings.model_fields.keys()
        )
        assert "workspaces_root" in community_own_fields
        assert "event_store_path" in community_own_fields
        assert "catalog_path" in community_own_fields
        assert "library_path" in community_own_fields

    def test_community_settings_no_literal_fields(self) -> None:
        """No Literal['yaml'] fields on either settings class."""
        import typing

        for cls in (ServerSettings, CommunitySettings):
            for field_name, field_info in cls.model_fields.items():
                annotation = field_info.annotation
                origin = typing.get_origin(annotation)
                if origin is typing.Literal:
                    args = typing.get_args(annotation)
                    assert "yaml" not in args, f"{cls.__name__}.{field_name} has Literal['yaml']"

    def test_community_settings_wires_functional_app(self, tmp_path: Path) -> None:
        """End-to-end: CommunitySettings -> wire -> create_app -> team works."""
        from akgentic.infra.server.app import create_app
        from akgentic.infra.wiring import wire_community

        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        # Seed a minimal catalog
        _seed_minimal_catalog(settings.catalog_path)
        services = wire_community(settings)
        try:
            from fastapi.testclient import TestClient

            app = create_app(services, settings)
            client = TestClient(app, base_url="http://localhost")

            resp = client.get("/teams/")
            assert resp.status_code == 200
            assert "teams" in resp.json()
        finally:
            services.actor_system.shutdown()


def _seed_minimal_catalog(catalog_root: Path) -> None:
    """Seed minimal catalog for settings hierarchy test."""
    import yaml

    def _write_yaml(path: Path, data: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.dump(data, default_flow_style=False))

    _write_yaml(
        catalog_root / "agents" / "human-proxy.yaml",
        {
            "id": "human-proxy",
            "tool_ids": [],
            "card": {
                "role": "Human",
                "description": "Human user interface",
                "skills": [],
                "agent_class": "akgentic.agent.HumanProxy",
                "config": {"name": "@Human", "role": "Human"},
            },
        },
    )
    _write_yaml(
        catalog_root / "agents" / "manager.yaml",
        {
            "id": "manager",
            "tool_ids": [],
            "card": {
                "role": "Manager",
                "description": "Test manager",
                "skills": ["coordination"],
                "agent_class": "akgentic.agent.BaseAgent",
                "config": {"name": "@Manager", "role": "Manager"},
            },
        },
    )
    _write_yaml(
        catalog_root / "teams" / "test-team.yaml",
        {
            "id": "test-team",
            "name": "Test Team",
            "entry_point": "human-proxy",
            "message_types": ["akgentic.core.messages.UserMessage"],
            "members": [
                {"agent_id": "human-proxy"},
                {"agent_id": "manager"},
            ],
            "profiles": [],
        },
    )
    (catalog_root / "templates").mkdir(parents=True, exist_ok=True)
    (catalog_root / "tools").mkdir(parents=True, exist_ok=True)


class TestCommunitySettingsDefaults:
    """CommunitySettings extends ServerSettings with community-specific fields."""

    def test_inherits_server_settings(self) -> None:
        """CommunitySettings is a subclass of ServerSettings."""
        assert issubclass(CommunitySettings, ServerSettings)

    def test_default_workspaces_root(self) -> None:
        """Default workspaces_root is Path('workspaces')."""
        settings = CommunitySettings()
        assert settings.workspaces_root == Path("workspaces")

    def test_default_event_store_path(self) -> None:
        """Default event_store_path is Path('data/event_store')."""
        settings = CommunitySettings()
        assert settings.event_store_path == Path("data/event_store")

    def test_default_catalog_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default catalog_path is Path('data/catalog')."""
        monkeypatch.delenv("AKGENTIC_CATALOG_PATH", raising=False)
        settings = CommunitySettings()
        assert settings.catalog_path == Path("data/catalog")

    def test_inherits_base_fields(self) -> None:
        """CommunitySettings inherits host, port, cors_origins, shutdown fields."""
        settings = CommunitySettings()
        assert settings.host == "127.0.0.1"
        assert settings.port == 8000
        assert settings.cors_origins == ["http://localhost:4200"]
        assert settings.shutdown_drain_timeout == 30
        assert settings.shutdown_pre_drain_delay == 0

    def test_event_store_path_from_env(self) -> None:
        """AKGENTIC_EVENT_STORE_PATH overrides event_store_path field."""
        os.environ["AKGENTIC_EVENT_STORE_PATH"] = "/tmp/events"
        try:
            settings = CommunitySettings()
            assert settings.event_store_path == Path("/tmp/events")
        finally:
            del os.environ["AKGENTIC_EVENT_STORE_PATH"]

    def test_catalog_path_from_env(self) -> None:
        """AKGENTIC_CATALOG_PATH overrides catalog_path field."""
        os.environ["AKGENTIC_CATALOG_PATH"] = "/tmp/catalog"
        try:
            settings = CommunitySettings()
            assert settings.catalog_path == Path("/tmp/catalog")
        finally:
            del os.environ["AKGENTIC_CATALOG_PATH"]

    def test_workspaces_root_from_env(self) -> None:
        """AKGENTIC_WORKSPACES_ROOT overrides workspaces_root field."""
        os.environ["AKGENTIC_WORKSPACES_ROOT"] = "/tmp/ws"
        try:
            settings = CommunitySettings()
            assert settings.workspaces_root == Path("/tmp/ws")
        finally:
            del os.environ["AKGENTIC_WORKSPACES_ROOT"]

    def test_default_channel_registry_path(self) -> None:
        """Default channel_registry_path is None."""
        settings = CommunitySettings()
        assert settings.channel_registry_path is None

    def test_channel_registry_path_from_env(self) -> None:
        """AKGENTIC_CHANNEL_REGISTRY_PATH overrides channel_registry_path field."""
        os.environ["AKGENTIC_CHANNEL_REGISTRY_PATH"] = "/tmp/reg.yaml"
        try:
            settings = CommunitySettings()
            assert settings.channel_registry_path == Path("/tmp/reg.yaml")
        finally:
            del os.environ["AKGENTIC_CHANNEL_REGISTRY_PATH"]

    def test_field_descriptions_present(self) -> None:
        """All CommunitySettings fields have descriptions."""
        for name, field_info in CommunitySettings.model_fields.items():
            assert field_info.description is not None, f"Field {name} missing description"


class TestCommunityAuthStrategySetting:
    """CommunitySettings.auth_strategy selector (Story 39b.2)."""

    def test_default_auth_strategy_is_noauth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default auth_strategy is 'noauth' (byte-identical community default)."""
        monkeypatch.delenv("AKGENTIC_AUTH_STRATEGY", raising=False)
        assert CommunitySettings().auth_strategy == "noauth"

    def test_auth_strategy_from_env(self) -> None:
        """AKGENTIC_AUTH_STRATEGY overrides the auth_strategy field."""
        os.environ["AKGENTIC_AUTH_STRATEGY"] = "my-plugin"
        try:
            assert CommunitySettings().auth_strategy == "my-plugin"
        finally:
            del os.environ["AKGENTIC_AUTH_STRATEGY"]

    def test_auth_strategy_is_plain_str_field(self) -> None:
        """The selector is a plain serializable str (no runtime types)."""
        field = CommunitySettings.model_fields["auth_strategy"]
        assert field.annotation is str
        assert field.description is not None

    def test_auth_strategy_is_community_only(self) -> None:
        """auth_strategy is a CommunitySettings field, not a base ServerSettings one."""
        assert "auth_strategy" not in ServerSettings.model_fields
        assert "auth_strategy" in CommunitySettings.model_fields


class TestShutdownSettings:
    """Tests for shutdown_drain_timeout and shutdown_pre_drain_delay fields."""

    def test_default_shutdown_drain_timeout(self) -> None:
        """Default shutdown_drain_timeout is 30."""
        settings = ServerSettings()
        assert settings.shutdown_drain_timeout == 30

    def test_default_shutdown_pre_drain_delay(self) -> None:
        """Default shutdown_pre_drain_delay is 0."""
        settings = ServerSettings()
        assert settings.shutdown_pre_drain_delay == 0

    def test_shutdown_drain_timeout_from_env(self) -> None:
        """AKGENTIC_SHUTDOWN_DRAIN_TIMEOUT overrides shutdown_drain_timeout field."""
        os.environ["AKGENTIC_SHUTDOWN_DRAIN_TIMEOUT"] = "60"
        try:
            settings = ServerSettings()
            assert settings.shutdown_drain_timeout == 60
        finally:
            del os.environ["AKGENTIC_SHUTDOWN_DRAIN_TIMEOUT"]

    def test_shutdown_pre_drain_delay_from_env(self) -> None:
        """AKGENTIC_SHUTDOWN_PRE_DRAIN_DELAY overrides shutdown_pre_drain_delay field."""
        os.environ["AKGENTIC_SHUTDOWN_PRE_DRAIN_DELAY"] = "5"
        try:
            settings = ServerSettings()
            assert settings.shutdown_pre_drain_delay == 5
        finally:
            del os.environ["AKGENTIC_SHUTDOWN_PRE_DRAIN_DELAY"]

    def test_shutdown_fields_have_descriptions(self) -> None:
        """Both shutdown fields have non-None descriptions."""
        fields = ServerSettings.model_fields
        assert fields["shutdown_drain_timeout"].description is not None
        assert fields["shutdown_pre_drain_delay"].description is not None

    def test_shutdown_drain_timeout_rejects_negative(self) -> None:
        """shutdown_drain_timeout rejects negative values (ge=0 constraint)."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="shutdown_drain_timeout"):
            ServerSettings(shutdown_drain_timeout=-1)

    def test_shutdown_pre_drain_delay_rejects_negative(self) -> None:
        """shutdown_pre_drain_delay rejects negative values (ge=0 constraint)."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="shutdown_pre_drain_delay"):
            ServerSettings(shutdown_pre_drain_delay=-1)


class TestWsReaderPoolSizeSetting:
    """Tests for ws_reader_pool_size field (story 21-2)."""

    def test_default_ws_reader_pool_size(self) -> None:
        """Default ws_reader_pool_size is 256."""
        settings = ServerSettings()
        assert settings.ws_reader_pool_size == 256

    def test_ws_reader_pool_size_from_env(self) -> None:
        """AKGENTIC_WS_READER_POOL_SIZE overrides ws_reader_pool_size field."""
        os.environ["AKGENTIC_WS_READER_POOL_SIZE"] = "64"
        try:
            settings = ServerSettings()
            assert settings.ws_reader_pool_size == 64
        finally:
            del os.environ["AKGENTIC_WS_READER_POOL_SIZE"]

    def test_ws_reader_pool_size_has_description(self) -> None:
        """ws_reader_pool_size has a non-None description."""
        field = ServerSettings.model_fields["ws_reader_pool_size"]
        assert field.description is not None

    def test_ws_reader_pool_size_rejects_zero(self) -> None:
        """ws_reader_pool_size rejects 0 (ge=1 constraint)."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="ws_reader_pool_size"):
            ServerSettings(ws_reader_pool_size=0)

    def test_ws_reader_pool_size_rejects_negative(self) -> None:
        """ws_reader_pool_size rejects negative values."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="ws_reader_pool_size"):
            ServerSettings(ws_reader_pool_size=-1)


class TestCatalogModelTypePrefixesSetting:
    """ServerSettings.catalog_model_type_prefixes — the catalog allowlist knob.

    The env var is cleared and the catalog's process-wide policy reset around
    every test by the suite-wide autouse fixture in ``tests/conftest.py``.
    """

    def test_default_is_empty_list(self) -> None:
        """With the env var absent the field defaults to an empty list."""
        assert ServerSettings().catalog_model_type_prefixes == []

    def test_comma_form_single_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A bare comma-form value parses (this is what NoDecode buys us)."""
        monkeypatch.setenv(CATALOG_PREFIXES_ENV_VAR, "acme.")
        assert ServerSettings().catalog_model_type_prefixes == ["acme."]

    def test_json_form(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The JSON-array form parses to the same list."""
        monkeypatch.setenv(CATALOG_PREFIXES_ENV_VAR, '["acme."]')
        assert ServerSettings().catalog_model_type_prefixes == ["acme."]

    def test_comma_form_multiple_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A multi-value comma form splits in declaration order."""
        monkeypatch.setenv(CATALOG_PREFIXES_ENV_VAR, "acme.,contoso.models.")
        assert ServerSettings().catalog_model_type_prefixes == ["acme.", "contoso.models."]

    def test_missing_trailing_dot_is_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Normalization is delegated to the catalog parser, not reimplemented."""
        monkeypatch.setenv(CATALOG_PREFIXES_ENV_VAR, "acme")
        assert ServerSettings().catalog_model_type_prefixes == ["acme."]

    def test_explicit_list_construction(self) -> None:
        """An explicitly-passed list goes through the same validator."""
        settings = ServerSettings(catalog_model_type_prefixes=["acme"])
        assert settings.catalog_model_type_prefixes == ["acme."]

    @pytest.mark.parametrize("raw", ["*", "acme-core.", "."])
    def test_malformed_value_fails_at_construction(
        self,
        raw: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A malformed prefix fails at settings construction, not at first write."""
        monkeypatch.setenv(CATALOG_PREFIXES_ENV_VAR, raw)
        with pytest.raises(ValidationError, match="invalid model_type prefix"):
            ServerSettings()

    @pytest.mark.parametrize("value", [5, [1, 2], b"acme."])
    def test_non_string_value_fails_as_a_validation_error(self, value: object) -> None:
        """A programmatic caller passing the wrong shape gets a ValidationError.

        ``parse_prefixes`` assumes strings; reached with a non-string it raises
        TypeError/AttributeError, neither of which pydantic converts. Without
        the validator's shape guard such a value escapes settings construction
        as a bare traceback out of the catalog instead of a field-named error.
        """
        with pytest.raises(ValidationError, match="invalid model_type prefix"):
            ServerSettings(catalog_model_type_prefixes=value)

    def test_description_present(self) -> None:
        """The field carries an operator-facing description."""
        field = ServerSettings.model_fields["catalog_model_type_prefixes"]
        assert field.description is not None

    def test_env_var_name_matches_the_catalog_allowlist_variable(self) -> None:
        """One variable serves both layers — a rename on either side breaks here.

        The catalog reads this variable lazily as its own default in every
        process; infra reads it as a typed field and then overrides the catalog's
        lazy read. Two differently-named variables for one process-wide policy is
        exactly the failure mode this pins.
        """
        field_name = "catalog_model_type_prefixes"
        # Without this the field name below is just a literal: renaming the
        # field would leave the derivation intact and this test green, which is
        # the exact silent split it exists to prevent.
        assert field_name in ServerSettings.model_fields
        derived = ServerSettings.model_config["env_prefix"] + field_name.upper()
        assert derived == CATALOG_PREFIXES_ENV_VAR


class TestServerSettingsChannels:
    """``channels`` is a typed map, not a nested dict of strings."""

    def test_defaults_to_empty(self) -> None:
        """No channel configured means the dispatcher wires zero adapters."""
        assert ServerSettings().channels == {}

    def test_json_env_var_parses_into_channel_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AKGENTIC_CHANNELS yields ``ChannelConfig`` instances, not dicts.

        ``parser_fqcn`` is read as an attribute below on purpose: a plain
        ``dict[str, dict[str, str]]`` field would accept the same JSON and fail
        only here.
        """
        monkeypatch.setenv(
            "AKGENTIC_CHANNELS",
            json.dumps(
                {
                    "telegram": {
                        "parser_fqcn": (
                            "akgentic.infra.adapters.shared.telegram_parser.TelegramChannelParser"
                        ),
                        "adapter_fqcn": (
                            "akgentic.infra.adapters.shared.telegram_adapter.TelegramChannelAdapter"
                        ),
                        "config": {"bot_token": "test-token"},
                    }
                }
            ),
        )

        settings = ServerSettings()

        assert isinstance(settings.channels["telegram"], ChannelConfig)
        assert settings.channels["telegram"].parser_fqcn.endswith("TelegramChannelParser")
        assert settings.channels["telegram"].config == {"bot_token": "test-token"}

    def test_community_settings_inherits_channels(self) -> None:
        """The field is tier-agnostic — it lives on ServerSettings."""
        assert "channels" in CommunitySettings.model_fields


class TestLibrarySettings:
    """The switch is on every tier's server, the path on the community tier only."""

    def test_defaults(self) -> None:
        assert ServerSettings().library_enabled is True
        assert CommunitySettings().library_path == Path("data/library")

    def test_read_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AKGENTIC_LIBRARY_ENABLED", "false")
        monkeypatch.setenv("AKGENTIC_LIBRARY_PATH", "/srv/library")
        settings = CommunitySettings()
        assert settings.library_enabled is False
        assert settings.library_path == Path("/srv/library")


class TestDeleteModeSettings:
    """``team_delete_mode`` and ``workspace_delete_mode``: two independent halves."""

    def test_both_default_to_hard(self) -> None:
        settings = ServerSettings()
        assert settings.team_delete_mode is DeleteMode.HARD
        assert settings.workspace_delete_mode is DeleteMode.HARD

    def test_team_delete_mode_from_env_leaves_workspace_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AKGENTIC_TEAM_DELETE_MODE", "soft")
        settings = ServerSettings()
        assert settings.team_delete_mode is DeleteMode.SOFT
        assert settings.workspace_delete_mode is DeleteMode.HARD

    def test_workspace_delete_mode_from_env_leaves_team_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AKGENTIC_WORKSPACE_DELETE_MODE", "soft")
        settings = ServerSettings()
        assert settings.workspace_delete_mode is DeleteMode.SOFT
        assert settings.team_delete_mode is DeleteMode.HARD

    @pytest.mark.parametrize(
        "env_var", ["AKGENTIC_TEAM_DELETE_MODE", "AKGENTIC_WORKSPACE_DELETE_MODE"]
    )
    def test_invalid_value_fails_at_construction(
        self, monkeypatch: pytest.MonkeyPatch, env_var: str
    ) -> None:
        monkeypatch.setenv(env_var, "archive")
        with pytest.raises(ValidationError):
            ServerSettings()

    def test_community_settings_inherits_both(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AKGENTIC_TEAM_DELETE_MODE", "soft")
        monkeypatch.setenv("AKGENTIC_WORKSPACE_DELETE_MODE", "soft")
        settings = CommunitySettings()
        assert settings.team_delete_mode is DeleteMode.SOFT
        assert settings.workspace_delete_mode is DeleteMode.SOFT
        assert "team_delete_mode" not in set(CommunitySettings.model_fields) - set(
            ServerSettings.model_fields
        )
