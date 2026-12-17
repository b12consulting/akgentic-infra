"""LocalRuntimeCache — community-tier in-process RuntimeCache implementation."""

from __future__ import annotations

import logging
import uuid

from akgentic.infra.protocols.runtime_cache import RuntimeCache
from akgentic.infra.protocols.team_handle import TeamHandle

logger = logging.getLogger(__name__)


class LocalRuntimeCache(RuntimeCache):
    """In-process dict-backed cache mapping team IDs to live TeamHandle instances.

    Starts empty on construction — teams are only cached after explicit
    ``store()`` calls (NFR2: ghost team prevention). The cache must never
    be pre-populated from disk: if it were, stopped teams would appear as
    ghost handles (stale ``TeamHandle`` proxies that point to dead actors).
    Teams are added only after successful creation or resumption.
    """

    def __init__(self) -> None:
        self._handles: dict[uuid.UUID, TeamHandle] = {}

    def store(self, team_id: uuid.UUID, handle: TeamHandle) -> None:
        """Store a team handle in the cache."""
        logger.debug("Cache store: team_id=%s", team_id)
        self._handles[team_id] = handle

    def get(self, team_id: uuid.UUID) -> TeamHandle | None:
        """Retrieve a team handle, or None if not found."""
        return self._handles.get(team_id)

    def remove(self, team_id: uuid.UUID) -> None:
        """Remove a team handle from the cache (no-op if absent)."""
        logger.debug("Cache remove: team_id=%s", team_id)
        self._handles.pop(team_id, None)
