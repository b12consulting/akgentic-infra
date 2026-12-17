"""LocalWorkerHandle — community-tier WorkerHandle wrapping TeamManager."""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from akgentic.core import ActorSystem
from akgentic.infra.protocols.worker_handle import WorkerHandle
from akgentic.team.manager import TeamManager
from akgentic.team.ports import ServiceRegistry

if TYPE_CHECKING:
    from akgentic.core.utils.serializer import SerializableBaseModel
    from akgentic.team.models import Process


logger = logging.getLogger(__name__)


class LocalWorkerHandle(WorkerHandle):
    """Community-tier adapter delegating WorkerHandle methods to TeamManager.

    Wraps an in-process ``TeamManager`` and ``ServiceRegistry`` to provide
    tier-agnostic worker lifecycle operations. Resuming is not among them —
    it is a placement decision, taken by ``LocalPlacement`` (ADR-045 §D1).
    """

    def __init__(
        self,
        team_manager: TeamManager,
        service_registry: ServiceRegistry,
        actor_system: ActorSystem,
    ) -> None:
        self._team_manager = team_manager
        self._service_registry = service_registry
        self._actor_system = actor_system

    def stop_team(self, team_id: uuid.UUID) -> None:
        """Stop a running team by delegating to TeamManager."""
        logger.debug("Stopping team: %s", team_id)
        self._team_manager.stop_team(team_id)

    def delete_team(self, team_id: uuid.UUID) -> None:
        """Delete a team by delegating to TeamManager."""
        logger.debug("Deleting team: %s", team_id)
        self._team_manager.delete_team(team_id)

    def get_team(self, team_id: uuid.UUID) -> Process | None:
        """Get team metadata by delegating to TeamManager."""
        return self._team_manager.get_team(team_id)

    def update_team_metadata(
        self,
        team_id: uuid.UUID,
        metadata: SerializableBaseModel | None,
    ) -> Process:
        """Replace team metadata by delegating to TeamManager's ordered path."""
        logger.debug("Updating metadata for team: %s", team_id)
        return self._team_manager.update_team_metadata(team_id, metadata)

    def stop_all(self) -> None:
        """Shut down the actor system, force-stopping all actors.

        Teams keep their RUNNING status in the event store; the next boot's
        wiring marks them STOPPED, and ``/restore`` brings one back on request.
        Graceful per-team teardown is skipped to avoid blocking on stuck actors
        during server shutdown.
        """
        logger.info("stop_all: shutting down actor system")
        self._actor_system.shutdown()
        logger.info("stop_all: actor system shut down")
