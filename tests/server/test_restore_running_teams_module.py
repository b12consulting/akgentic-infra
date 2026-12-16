"""Story 87.1: the community tier restores teams in a lifespan, not at wiring time.

Every test here starts from one fixture: a team created on a first container and
left ``RUNNING`` in the store, because that container's actor system was shut
down without stopping the team (a crash, as far as the store can tell). A fresh
container is then wired over the same settings, and the test checks who restores
that team, and when:

- ``wire_community()`` does not (it only constructs);
- the community app does, inside lifespan startup, before it serves;
- a client module prepended to ``server_modules(...)`` runs before the restore;
- shutdown goes through the ``CoreModule`` drain, and the next boot restores again;
- ``CoreModule`` composed alone does not, so the restore cannot drift into the
  shared base department and enterprise compose;
- a failing store query fails startup and resumes nothing;
- a ``telemetry_subscriber`` override sees the restore at startup, not at wiring.

The composition itself (``[CoreModule, RestoreRunningTeamsModule]``, fresh per
call) is pinned in ``test_server_modules.py``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager

import pytest
from akgentic.team.models import TeamStatus
from akgentic.team.ports import EventStore
from fastapi import FastAPI
from fastapi.testclient import TestClient

from akgentic.infra.adapters.community.local_worker_handle import LocalWorkerHandle
from akgentic.infra.protocols.placement import PlacementStrategy
from akgentic.infra.server.app import create_app, create_server_app, server_modules
from akgentic.infra.server.assembly import AppModule, BaseAppModule, build_app
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.modules import CoreModule, RestoreRunningTeamsModule
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.server.state_keys import SERVICES
from akgentic.infra.wiring import wire_community
from tests.test_wiring import RecordingTelemetrySubscriber

# Long enough that a restore started fire-and-forget cannot finish before
# ``TestClient.__enter__`` returns; short enough to keep the suite fast.
_RESTORE_DELAY_S = 0.2

# What the recording hooks append, in the order the lifespan runs them.
Trace = list[object]


@pytest.fixture()
def running_team_id(seeded_settings: CommunitySettings) -> uuid.UUID:
    """A team persisted ``RUNNING`` by a container that then died without stopping it."""
    crashed = wire_community(seeded_settings)
    try:
        assert crashed.team_service is not None
        process = crashed.team_service.create_team(
            catalog_namespace="test-team", user_id="anonymous"
        )
    finally:
        crashed.actor_system.shutdown()
    return process.team_id


@pytest.fixture()
def rebooted(
    seeded_settings: CommunitySettings,
    running_team_id: uuid.UUID,  # ordering only: the team exists before the reboot
) -> Generator[CommunityServices, None, None]:
    """A fresh container wired over the stores the crashed one left behind."""
    services = wire_community(seeded_settings)
    yield services
    services.actor_system.shutdown()


def _record_warm(
    monkeypatch: pytest.MonkeyPatch,
    services: CommunityServices,
    trace: Trace,
    *,
    delay: float = 0.0,
) -> None:
    """Spy the container's ``warm``: append ``"restore"``, optionally sleep, call through."""
    real_warm = services.runtime_cache.warm

    def _spy(
        worker_handle: LocalWorkerHandle,
        event_store: EventStore,
        placement: PlacementStrategy,
    ) -> None:
        trace.append("restore")
        time.sleep(delay)
        real_warm(worker_handle, event_store, placement)

    monkeypatch.setattr(services.runtime_cache, "warm", _spy)


class _ClientSetupModule(BaseAppModule):
    """Client-shaped lifespan-only module that records whether the team is back yet."""

    name = "acme-setup"

    def __init__(self, services: CommunityServices, team_id: uuid.UUID, trace: Trace) -> None:
        self._services = services
        self._team_id = team_id
        self._trace = trace

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        self._trace.append(("client", self._services.runtime_cache.get(self._team_id) is None))
        yield


class TestWiringOnlyConstructs:
    """AC 1: wiring a container over a ``RUNNING`` team resumes nothing."""

    def test_wire_community_does_not_resume_the_running_team(
        self, rebooted: CommunityServices, running_team_id: uuid.UUID
    ) -> None:
        assert rebooted.runtime_cache.get(running_team_id) is None
        stored = rebooted.event_store.load_team(running_team_id)
        assert stored is not None
        assert stored.status == TeamStatus.RUNNING


class TestCommunityAppRestoresInItsLifespan:
    """AC 2: the community app restores during startup, and finishes before serving."""

    def test_create_app_restores_the_team_by_the_end_of_startup(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
    ) -> None:
        app = create_app(rebooted, seeded_settings)
        assert rebooted.runtime_cache.get(running_team_id) is None  # building does not restore
        with TestClient(app):
            assert rebooted.runtime_cache.get(running_team_id) is not None

    def test_a_slow_restore_still_finishes_inside_startup(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A restore started and not awaited would leave the cache empty on entry."""
        trace: Trace = []
        _record_warm(monkeypatch, rebooted, trace, delay=_RESTORE_DELAY_S)
        with TestClient(create_app(rebooted, seeded_settings)):
            assert trace == ["restore"]
            assert rebooted.runtime_cache.get(running_team_id) is not None

    def test_create_server_app_restores_the_team_by_the_end_of_startup(
        self, seeded_settings: CommunitySettings, running_team_id: uuid.UUID
    ) -> None:
        app = create_server_app(seeded_settings)
        services = SERVICES.require(app)
        try:
            assert services.runtime_cache.get(running_team_id) is None
            with TestClient(app):
                assert services.runtime_cache.get(running_team_id) is not None
        finally:
            services.actor_system.shutdown()


class TestClientSetupRunsBeforeTheRestore:
    """AC 3: a module prepended to ``server_modules`` starts before any team resumes."""

    def test_prepended_module_sees_no_restored_team(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        trace: Trace = []
        _record_warm(monkeypatch, rebooted, trace)
        modules: list[AppModule] = [
            _ClientSetupModule(rebooted, running_team_id, trace),
            *server_modules(rebooted, seeded_settings),
        ]
        with TestClient(create_app(rebooted, seeded_settings, modules=modules)):
            assert trace == [("client", True), "restore"]
            assert rebooted.runtime_cache.get(running_team_id) is not None


class TestShutdownGoesThroughTheCoreDrain:
    """AC 4: one ``stop_all``, after the restore module exits; the next boot restores again."""

    def test_drain_runs_once_after_the_restore_module_and_the_team_comes_back(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        trace: Trace = []
        modules = server_modules(rebooted, seeded_settings)
        restore = next(m for m in modules if isinstance(m, RestoreRunningTeamsModule))
        real_lifespan = restore.lifespan

        @asynccontextmanager
        async def _traced_lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with real_lifespan(app):
                yield
            trace.append("restore-exit")

        real_stop_all = rebooted.worker_handle.stop_all

        def _stop_all_spy() -> None:
            trace.append("stop_all")
            real_stop_all()

        monkeypatch.setattr(restore, "lifespan", _traced_lifespan)
        monkeypatch.setattr(rebooted.worker_handle, "stop_all", _stop_all_spy)

        with TestClient(create_app(rebooted, seeded_settings, modules=modules)):
            assert rebooted.runtime_cache.get(running_team_id) is not None
            assert trace == []
        assert trace == ["restore-exit", "stop_all"]

        # Community stop_all leaves teams RUNNING by design: the store is what
        # the next boot restores from.
        stored = rebooted.event_store.load_team(running_team_id)
        assert stored is not None
        assert stored.status == TeamStatus.RUNNING

        second_boot = wire_community(seeded_settings)
        try:
            assert second_boot.runtime_cache.get(running_team_id) is None
            with TestClient(create_app(second_boot, seeded_settings)):
                assert second_boot.runtime_cache.get(running_team_id) is not None
        finally:
            second_boot.actor_system.shutdown()


class TestCoreModuleAloneRestoresNothing:
    """AC 6: the restore lives in the community composition, never in the shared base."""

    def test_core_module_alone_does_not_resume_the_team(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
    ) -> None:
        app = build_app(
            seeded_settings,
            rebooted,
            [CoreModule(services=rebooted, settings=seeded_settings)],
        )
        with TestClient(app):
            assert rebooted.runtime_cache.get(running_team_id) is None
        stored = rebooted.event_store.load_team(running_team_id)
        assert stored is not None
        assert stored.status == TeamStatus.RUNNING


class TestAFailingStoreQueryFailsStartup:
    """The store query precedes every resume: when it fails, boot fails and nothing resumes."""

    def test_startup_raises_and_no_team_is_cached(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _store_down(*args: object, **kwargs: object) -> None:
            raise ConnectionError("event store unreachable")

        monkeypatch.setattr(rebooted.event_store, "list_teams", _store_down)
        with (
            pytest.raises(ConnectionError, match="event store unreachable"),
            TestClient(create_app(rebooted, seeded_settings)),
        ):
            pass  # pragma: no cover — startup never completes
        assert rebooted.runtime_cache.get(running_team_id) is None


class TestTheTelemetryOverrideSeesTheRestore:
    """AC 8 end to end: a client subscriber wired in sees the lifespan restore, not wiring."""

    def test_override_is_called_during_startup_and_not_before(
        self, seeded_settings: CommunitySettings, running_team_id: uuid.UUID
    ) -> None:
        override = RecordingTelemetrySubscriber()
        services = wire_community(seeded_settings, telemetry_subscriber=override)
        try:
            assert override.calls == []  # wiring resumed nothing
            with TestClient(create_app(services, seeded_settings)):
                assert services.runtime_cache.get(running_team_id) is not None
                assert "set_restoring" in override.calls
        finally:
            services.actor_system.shutdown()
