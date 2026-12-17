"""Issue #534: a community restart marks the teams it left ``RUNNING`` stopped; it resumes none.

Same strategy as the department tier, whose recovery marks a dead worker's teams
``STOPPED``: the community worker is the server process itself, so a team the
store still records ``RUNNING`` lost its actors with the previous process.
``wire_community()`` marks it ``STOPPED``, and ``POST /teams/{id}/restore`` brings
it back on request.

Every test starts from one fixture: a team created on a first container and left
``RUNNING`` in the store, because that container's actor system was shut down
without stopping the team (a crash, as far as the store can tell).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Generator
from unittest.mock import MagicMock

import pytest
from akgentic.team.models import TeamStatus
from fastapi.testclient import TestClient

from akgentic.infra.adapters.community.local_worker_handle import LocalWorkerHandle
from akgentic.infra.server.app import create_app
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.wiring import wire_community
from tests.test_wiring import RecordingTelemetrySubscriber


def _create_and_crash(settings: CommunitySettings, count: int = 1) -> list[uuid.UUID]:
    """Create ``count`` teams on a container that then dies without stopping them."""
    crashed = wire_community(settings)
    try:
        assert crashed.team_service is not None
        return [
            crashed.team_service.create_team(
                catalog_namespace="test-team", user_id="anonymous"
            ).team_id
            for _ in range(count)
        ]
    finally:
        crashed.actor_system.shutdown()


@pytest.fixture()
def running_team_id(seeded_settings: CommunitySettings) -> uuid.UUID:
    """A team persisted ``RUNNING`` by a container that then died without stopping it."""
    (team_id,) = _create_and_crash(seeded_settings)
    return team_id


@pytest.fixture()
def rebooted(
    seeded_settings: CommunitySettings,
    running_team_id: uuid.UUID,  # ordering only: the team exists before the reboot
) -> Generator[CommunityServices, None, None]:
    """A fresh container wired over the stores the crashed one left behind."""
    services = wire_community(seeded_settings)
    yield services
    services.actor_system.shutdown()


def _status(services: CommunityServices, team_id: uuid.UUID) -> TeamStatus:
    stored = services.event_store.load_team(team_id)
    assert stored is not None
    return stored.status


class TestARestartStopsTheTeamsItLeftRunning:
    """Wiring marks the team ``STOPPED`` and resumes nothing; startup resumes nothing either."""

    def test_wiring_marks_the_team_stopped_and_caches_nothing(
        self, rebooted: CommunityServices, running_team_id: uuid.UUID
    ) -> None:
        assert _status(rebooted, running_team_id) == TeamStatus.STOPPED
        assert rebooted.runtime_cache.get(running_team_id) is None

    def test_app_startup_resumes_nothing(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
    ) -> None:
        with TestClient(create_app(rebooted, seeded_settings)):
            assert rebooted.runtime_cache.get(running_team_id) is None
            assert _status(rebooted, running_team_id) == TeamStatus.STOPPED


class TestTheRestoreRouteBringsItBack:
    """The team comes back only on request, as on the department tier."""

    def test_post_restore_resumes_the_team(
        self,
        rebooted: CommunityServices,
        seeded_settings: CommunitySettings,
        running_team_id: uuid.UUID,
    ) -> None:
        with TestClient(create_app(rebooted, seeded_settings)) as client:
            response = client.post(f"/teams/{running_team_id}/restore")
            assert response.status_code == 200, response.text
            assert rebooted.runtime_cache.get(running_team_id) is not None
            assert _status(rebooted, running_team_id) == TeamStatus.RUNNING


class TestOneBrokenRecordDoesNotBlockBoot:
    """A per-team failure is logged and skipped; the other teams are still stopped."""

    def test_the_other_team_is_still_stopped(
        self,
        seeded_settings: CommunitySettings,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        broken, healthy = _create_and_crash(seeded_settings, count=2)
        real_stop_team = LocalWorkerHandle.stop_team

        def _stop_team(self: LocalWorkerHandle, team_id: uuid.UUID) -> None:
            if team_id == broken:
                raise RuntimeError("corrupt record")
            real_stop_team(self, team_id)

        monkeypatch.setattr(LocalWorkerHandle, "stop_team", _stop_team)
        with caplog.at_level(logging.WARNING, logger="akgentic.infra.wiring"):
            services = wire_community(seeded_settings)
        try:
            assert _status(services, healthy) == TeamStatus.STOPPED
            assert _status(services, broken) == TeamStatus.RUNNING
            assert f"Could not mark team {broken} stopped" in caplog.text
        finally:
            services.actor_system.shutdown()


class TestAFailingStoreQueryFailsWiring:
    """The store query precedes every stop: when it fails, wiring fails loud."""

    def test_wiring_raises(self, seeded_settings: CommunitySettings) -> None:
        store = MagicMock()
        store.list_teams.side_effect = ConnectionError("event store unreachable")
        with pytest.raises(ConnectionError, match="event store unreachable"):
            wire_community(seeded_settings, event_store=store)


class TestTheTelemetryOverrideSeesNoBootActivity:
    """A client subscriber wired in sees nothing at boot: no team is resumed or torn down."""

    def test_override_is_not_called_by_wiring_or_startup(
        self, seeded_settings: CommunitySettings, running_team_id: uuid.UUID
    ) -> None:
        override = RecordingTelemetrySubscriber()
        services = wire_community(seeded_settings, telemetry_subscriber=override)
        try:
            with TestClient(create_app(services, seeded_settings)):
                assert _status(services, running_team_id) == TeamStatus.STOPPED
                assert override.calls == []
        finally:
            services.actor_system.shutdown()
