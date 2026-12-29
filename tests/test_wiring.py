"""Tests for wire_community() assembly function."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from akgentic.core.messages import Message
from akgentic.team.manager import TeamManager
from akgentic.team.models import DeleteMode, Process, TeamStatus
from akgentic.team.ports import NullServiceRegistry, ServiceRegistry
from akgentic.team.repositories.yaml import YamlEventStore
from akgentic.tool.library import get_library_store
from akgentic.tool.library.backends.yaml import YamlLibraryStore

from akgentic.infra.adapters.community.local_event_stream import LocalEventStream
from akgentic.infra.adapters.community.local_placement import LocalPlacement
from akgentic.infra.adapters.community.local_worker_handle import LocalWorkerHandle
from akgentic.infra.adapters.community.no_auth import NoAuth
from akgentic.infra.adapters.community.yaml_channel_registry import YamlChannelRegistry
from akgentic.infra.adapters.shared.channel_dispatcher import ChannelDispatcher
from akgentic.infra.adapters.shared.channel_parser_registry import ChannelConfig
from akgentic.infra.adapters.shared.event_stream_subscriber import EventStreamSubscriber
from akgentic.infra.adapters.shared.keep_every_tree_policy import KeepEveryTreePolicy
from akgentic.infra.adapters.shared.owner_or_admin_policy import OwnerOrAdminPolicy
from akgentic.infra.adapters.shared.runtime_cache_eviction_subscriber import (
    RuntimeCacheEvictionSubscriber,
)
from akgentic.infra.adapters.shared.team_tree_only_policy import TeamTreeOnlyPolicy
from akgentic.infra.adapters.shared.telegram_adapter import TelegramChannelAdapter
from akgentic.infra.adapters.shared.telemetry_subscriber import TelemetrySubscriber
from akgentic.infra.protocols.channels import ChannelAddress
from akgentic.infra.server import description
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.description import TeamDescriptionGenerator
from akgentic.infra.server.services.team_service import TeamService
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.wiring import wire_community
from akgentic.infra.worker.deps import WorkerServices
from tests.conftest import _seed_catalog

DESCRIPTION_LOGGER = "akgentic.infra.server.description"


class TestWireCommunityLogging:
    """wire_community() emits expected log messages."""

    def test_emits_wiring_info_log(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """wire_community() emits 'Wiring community services' INFO log."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        with caplog.at_level(logging.INFO, logger="akgentic.infra.wiring"):
            services = wire_community(settings)
        try:
            assert any("Wiring community services" in r.message for r in caplog.records)
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)


class TestWireCommunity:
    """AC6: wire_community() assembles CommunityServices correctly."""

    @pytest.fixture()
    def services(self, tmp_path: Path) -> Generator[CommunityServices, None, None]:
        """Wire community services with a temp workspace root and cleanup ActorSystem."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        svc = wire_community(settings)
        yield svc
        svc.team_manager._actor_system.shutdown(timeout=5)

    def test_returns_community_services(self, services: CommunityServices) -> None:
        """wire_community returns a CommunityServices instance."""
        assert isinstance(services, CommunityServices)

    def test_uses_the_supplied_team_access_policy(self, tmp_path: Path) -> None:
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        policy = OwnerOrAdminPolicy()
        services = wire_community(settings, team_access_policy=policy)
        try:
            assert services.team_access_policy is policy
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    def test_placement_is_local(self, services: CommunityServices) -> None:
        """Placement strategy is a LocalPlacement."""
        assert isinstance(services.placement, LocalPlacement)

    def test_auth_is_noauth(self, services: CommunityServices) -> None:
        """Auth strategy is NoAuth."""
        assert isinstance(services.auth, NoAuth)

    def test_worker_handle_is_local(self, services: CommunityServices) -> None:
        """Worker handle is LocalWorkerHandle."""
        assert isinstance(services.worker_handle, LocalWorkerHandle)

    def test_service_registry_is_null(self, services: CommunityServices) -> None:
        """Service registry is NullServiceRegistry (write-only, community-tier)."""
        assert isinstance(services.service_registry, NullServiceRegistry)

    def test_event_store_is_yaml(self, services: CommunityServices) -> None:
        """Event store is YamlEventStore."""
        assert isinstance(services.event_store, YamlEventStore)

    def test_team_manager_is_present(self, services: CommunityServices) -> None:
        """TeamManager is present and correctly typed."""
        assert isinstance(services.team_manager, TeamManager)

    def test_uses_settings_event_store_path(self, tmp_path: Path) -> None:
        """wire_community passes settings.event_store_path to YamlEventStore."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        services = wire_community(settings)
        try:
            assert isinstance(services.event_store, YamlEventStore)
            assert services.event_store._data_dir == settings.event_store_path
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    def test_shared_service_registry(self, services: CommunityServices) -> None:
        """TeamManager and CommunityServices share the same service registry."""
        assert services.service_registry is services.team_manager._service_registry

    def test_service_registry_satisfies_protocol(
        self,
        services: CommunityServices,
    ) -> None:
        """Service registry satisfies the ServiceRegistry protocol."""
        assert isinstance(services.service_registry, ServiceRegistry)

    def test_catalog_path_override(self, tmp_path: Path) -> None:
        """wire_community uses settings.catalog_path when set."""
        custom_catalog = tmp_path / "custom-catalog"
        custom_catalog.mkdir()
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=custom_catalog,
        )
        services = wire_community(settings)
        try:
            assert services.catalog is not None
            assert services.catalog._repository._root == custom_catalog
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    async def test_default_channel_registry_is_disabled(
        self,
        services: CommunityServices,
    ) -> None:
        """When channel_registry_path is None (default), the YAML registry is disabled."""
        assert isinstance(services.channel_registry, YamlChannelRegistry)
        # Disabled: lookups return None (no file I/O).
        assert (
            await services.channel_registry.find_binding(
                ChannelAddress(channel="telegram", channel_user_id="user-1")
            )
            is None
        )

    def test_channel_registry_path_uses_yaml(self, tmp_path: Path) -> None:
        """When channel_registry_path is set, uses YamlChannelRegistry."""
        reg_path = tmp_path / "registry.yaml"
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
            channel_registry_path=reg_path,
        )
        services = wire_community(settings)
        try:
            assert isinstance(services.channel_registry, YamlChannelRegistry)
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)


class TestWireCommunityEventStream:
    """AC4: EventStreamSubscriber is wired as shared subscriber with LocalEventStream."""

    @pytest.fixture()
    def services(self, tmp_path: Path) -> Generator[CommunityServices, None, None]:
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        svc = wire_community(settings)
        yield svc
        svc.team_manager._actor_system.shutdown(timeout=5)

    def test_event_stream_is_local(self, services: CommunityServices) -> None:
        """AC4: CommunityServices.event_stream is a LocalEventStream."""
        assert isinstance(services.event_stream, LocalEventStream)

    def test_event_stream_subscriber_in_shared_subscribers(
        self, services: CommunityServices
    ) -> None:
        """AC4: EventStreamSubscriber is present in TeamManager shared_subscribers."""
        subscribers = services.team_manager._shared_subscribers
        has_event_stream_sub = any(isinstance(s, EventStreamSubscriber) for s in subscribers)
        assert has_event_stream_sub


class TestWireCommunityRuntimeCacheEviction:
    """A team stopped outside ``TeamService`` leaves the cache the services read."""

    @pytest.fixture()
    def services(self, tmp_path: Path) -> Generator[CommunityServices, None, None]:
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        svc = wire_community(settings)
        yield svc
        svc.team_manager._actor_system.shutdown(timeout=5)

    def test_eviction_subscriber_is_bound_to_the_services_cache(
        self, services: CommunityServices
    ) -> None:
        """Exactly one eviction subscriber, on the very cache ``TeamService`` reads.

        Identity, not equality: a second ``LocalRuntimeCache`` for the container
        slot would leave the subscriber evicting from a cache nobody reads.
        """
        evictors = [
            s
            for s in services.team_manager._shared_subscribers
            if isinstance(s, RuntimeCacheEvictionSubscriber)
        ]
        assert len(evictors) == 1
        assert services.team_service is not None
        assert evictors[0]._runtime_cache is services.runtime_cache
        assert evictors[0]._runtime_cache is services.team_service._cache


class TestWireCommunityLibrary:
    """The library's store is registered for the process, or forgotten when it is off."""

    def test_the_configured_store_is_registered(
        self, server_settings: CommunitySettings, tmp_path: Path
    ) -> None:
        settings = server_settings.model_copy(update={"library_path": tmp_path / "library"})
        services = wire_community(settings)
        services.actor_system.shutdown(timeout=5)
        store = get_library_store()
        assert isinstance(store, YamlLibraryStore)
        assert store._root == tmp_path / "library"

    def test_switching_it_off_forgets_an_earlier_store(
        self, server_settings: CommunitySettings, tmp_path: Path
    ) -> None:
        injected = YamlLibraryStore(tmp_path / "library")
        wire_community(server_settings, library_store=injected).actor_system.shutdown(timeout=5)
        assert get_library_store() is injected

        off = server_settings.model_copy(update={"library_enabled": False})
        wire_community(off).actor_system.shutdown(timeout=5)
        assert get_library_store() is None


class TestWireCommunityTeamService:
    """Story 57.6: ``TeamService`` is built and bound inside ``wire_community``."""

    @pytest.fixture()
    def settings(self, tmp_path: Path) -> CommunitySettings:
        return CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )

    @pytest.fixture()
    def services(self, settings: CommunitySettings) -> Generator[CommunityServices, None, None]:
        svc = wire_community(settings)
        yield svc
        svc.team_manager._actor_system.shutdown(timeout=5)

    def test_team_service_is_constructed(self, services: CommunityServices) -> None:
        """The container arrives with a real TeamService — no caller wiring left."""
        assert isinstance(services.team_service, TeamService)

    def test_workspaces_root_propagates_from_settings(
        self, services: CommunityServices, settings: CommunitySettings
    ) -> None:
        """wire_community reads settings.workspaces_root directly — no fallback."""
        assert services.team_service is not None
        assert services.team_service._workspaces_root == settings.workspaces_root


class TestWireCommunityDropsTelemetryField:
    """Story 28.1 AC #9: ``WorkerServices`` no longer carries ``telemetry_subscriber``."""

    def test_worker_services_model_lacks_telemetry_field(self) -> None:
        """Sanity check that the field was deleted from the model layer."""
        assert "telemetry_subscriber" not in WorkerServices.model_fields

    def test_wire_community_still_constructs_with_telemetry_subscriber_on_team_manager(
        self, tmp_path: Path
    ) -> None:
        """``wire_community`` succeeds and installs ``TelemetrySubscriber`` on TeamManager."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        services = wire_community(settings)
        try:
            assert any(
                isinstance(s, TelemetrySubscriber)
                for s in services.team_manager._shared_subscribers
            )
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)


class RecordingTelemetrySubscriber:
    """Client-shaped telemetry subscriber: an ``EventSubscriber`` that records the hooks."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def set_restoring(self, team_id: uuid.UUID, restoring: bool) -> None:
        self.calls.append("set_restoring")

    def on_stop_request(self, team_id: uuid.UUID) -> None:
        self.calls.append("on_stop_request")

    def on_stop(self, team_id: uuid.UUID) -> None:
        self.calls.append("on_stop")

    def on_message(self, msg: Message) -> None:
        self.calls.append("on_message")


class TestWireCommunityTelemetrySubscriberOverride:
    """Story 87.1 AC 8: a client subscriber takes the telemetry slot, and only that slot."""

    _OTHER_SHARED = (EventStreamSubscriber, RuntimeCacheEvictionSubscriber, ChannelDispatcher)

    def test_default_installs_one_stock_telemetry_subscriber_first(
        self, server_settings: CommunitySettings
    ) -> None:
        services = wire_community(server_settings, telemetry_subscriber=None)
        try:
            subscribers = services.team_manager._shared_subscribers
            assert isinstance(subscribers[0], TelemetrySubscriber)
            assert sum(isinstance(s, TelemetrySubscriber) for s in subscribers) == 1
        finally:
            services.actor_system.shutdown(timeout=5)

    def test_supplied_subscriber_replaces_only_the_telemetry_slot(
        self, server_settings: CommunitySettings
    ) -> None:
        override = RecordingTelemetrySubscriber()
        services = wire_community(server_settings, telemetry_subscriber=override)
        try:
            subscribers = services.team_manager._shared_subscribers
            assert subscribers[0] is override
            assert sum(s is override for s in subscribers) == 1
            assert not any(isinstance(s, TelemetrySubscriber) for s in subscribers)
            for kind in self._OTHER_SHARED:
                assert sum(isinstance(s, kind) for s in subscribers) == 1, kind.__name__
            assert len(subscribers) == 1 + len(self._OTHER_SHARED)
        finally:
            services.actor_system.shutdown(timeout=5)


class TestWireCommunityChannelDispatcher:
    """The outbound leg: one shared dispatcher, fed by the configured channels."""

    def test_dispatcher_is_a_shared_subscriber_exactly_once(self, tmp_path: Path) -> None:
        """Constructing it is not enough — it has to join ``shared_subscribers``.

        One instance, not one per team: the dispatcher reads the team off each
        message and off the lifecycle hooks.
        """
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        services = wire_community(settings)
        try:
            dispatchers = [
                s
                for s in services.team_manager._shared_subscribers
                if isinstance(s, ChannelDispatcher)
            ]
            assert len(dispatchers) == 1
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    def test_no_channel_configured_means_no_adapters(self, tmp_path: Path) -> None:
        """The default is empty, so an unconfigured deployment behaves as before."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        services = wire_community(settings)
        try:
            dispatcher = next(
                s
                for s in services.team_manager._shared_subscribers
                if isinstance(s, ChannelDispatcher)
            )
            assert dispatcher._adapters == []
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    def test_configured_channel_reaches_the_dispatchers_adapter_list(self, tmp_path: Path) -> None:
        """``settings.channels`` reaches the parser registry, and its adapters the
        dispatcher — this is ``get_adapters()``'s first caller in ``src/``."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
            channels={
                "telegram": ChannelConfig(
                    parser_fqcn=(
                        "akgentic.infra.adapters.shared.telegram_parser.TelegramChannelParser"
                    ),
                    adapter_fqcn=(
                        "akgentic.infra.adapters.shared.telegram_adapter.TelegramChannelAdapter"
                    ),
                    config={"bot_token": "test-token"},
                )
            },
        )
        services = wire_community(settings)
        try:
            dispatcher = next(
                s
                for s in services.team_manager._shared_subscribers
                if isinstance(s, ChannelDispatcher)
            )
            assert len(dispatcher._adapters) == 1
            assert isinstance(dispatcher._adapters[0], TelegramChannelAdapter)
            assert dispatcher._adapters == services.channel_parser_registry.get_adapters()
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)

    def test_dispatcher_holds_the_containers_channel_registry(self, tmp_path: Path) -> None:
        """A second registry instance would answer from an index nothing writes to."""
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
        )
        services = wire_community(settings)
        try:
            dispatcher = next(
                s
                for s in services.team_manager._shared_subscribers
                if isinstance(s, ChannelDispatcher)
            )
            assert dispatcher._registry is services.channel_registry
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)


class TestWireCommunityDescriptionGenerator:
    """Story 80.3 AC3: the wiring hands its settings to ``TeamService``, the generator's owner."""

    def test_unset_is_off_said_once(
        self,
        seeded_settings: CommunitySettings,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The suite's autouse fixture keeps both variables unset; the settings carry none."""
        with caplog.at_level(logging.INFO, logger=DESCRIPTION_LOGGER):
            services = wire_community(seeded_settings)
        try:
            records = [
                r
                for r in caplog.records
                if r.name == DESCRIPTION_LOGGER and r.levelno == logging.INFO
            ]
            assert len(records) == 1
            assert "disabled" in records[0].getMessage()

            assert services.team_service is not None
            assert services.team_service._description_generator is None  # noqa: SLF001
        finally:
            services.actor_system.shutdown(timeout=5)

    def test_set_is_on_said_once_and_builds_no_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Nothing reaches a provider: ``create_model`` is patched and never called here."""
        from pydantic_ai.models.test import TestModel  # noqa: PLC0415

        factory = MagicMock(return_value=TestModel(custom_output_text="x"))
        monkeypatch.setattr(description, "create_model", factory)
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
            description_provider="openai-chat",
            description_model="gpt-4o-mini",
        )
        _seed_catalog(settings.catalog_path)
        with caplog.at_level(logging.INFO, logger=DESCRIPTION_LOGGER):
            services = wire_community(settings)
        try:
            records = [
                r
                for r in caplog.records
                if r.name == DESCRIPTION_LOGGER and r.levelno == logging.INFO
            ]
            assert len(records) == 1
            assert "enabled" in records[0].getMessage()
            assert "openai-chat" in records[0].getMessage()
            assert "gpt-4o-mini" in records[0].getMessage()

            assert services.team_service is not None
            generator = services.team_service._description_generator  # noqa: SLF001
            assert isinstance(generator, TeamDescriptionGenerator)
            services.team_service.create_team("test-team", user_id="alice")
            # Lazy: wiring and creating a team construct no model.
            factory.assert_not_called()
        finally:
            services.actor_system.shutdown(timeout=5)


class TestWireCommunityDeleteModes:
    """The two delete-mode settings reach the store and the container."""

    @staticmethod
    def _wire(tmp_path: Path, **modes: DeleteMode) -> CommunityServices:
        settings = CommunitySettings(
            workspaces_root=tmp_path / "workspaces",
            event_store_path=tmp_path / "event_store",
            catalog_path=tmp_path / "catalog",
            **modes,
        )
        _seed_catalog(settings.catalog_path)
        return wire_community(settings)

    @staticmethod
    def _create_stop_and_delete_in_store(services: CommunityServices) -> Process | None:
        """Create a team, stop it, and delete it through the store itself."""
        assert services.team_service is not None
        process = services.team_service.create_team(catalog_namespace="test-team", user_id="u")
        services.team_service.stop_team(process.team_id)
        services.event_store.delete_team(process.team_id)
        return services.event_store.load_team(process.team_id)

    def test_soft_team_delete_mode_builds_a_store_that_retires(self, tmp_path: Path) -> None:
        services = self._wire(tmp_path, team_delete_mode=DeleteMode.SOFT)
        try:
            retired = self._create_stop_and_delete_in_store(services)
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)
        assert retired is not None
        assert retired.status == TeamStatus.DELETED

    def test_default_team_delete_mode_builds_a_store_that_purges(self, tmp_path: Path) -> None:
        services = self._wire(tmp_path)
        try:
            purged = self._create_stop_and_delete_in_store(services)
        finally:
            services.team_manager._actor_system.shutdown(timeout=5)
        assert purged is None

    def test_default_workspace_policy_is_team_tree_only(self, tmp_path: Path) -> None:
        services = self._wire(tmp_path)
        services.team_manager._actor_system.shutdown(timeout=5)
        assert type(services.workspace_deletion_policy) is TeamTreeOnlyPolicy

    def test_soft_workspace_delete_mode_wires_keep_every_tree(self, tmp_path: Path) -> None:
        services = self._wire(tmp_path, workspace_delete_mode=DeleteMode.SOFT)
        services.team_manager._actor_system.shutdown(timeout=5)
        assert type(services.workspace_deletion_policy) is KeepEveryTreePolicy
