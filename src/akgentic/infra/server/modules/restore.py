"""``RestoreRunningTeamsModule`` — the community tier's boot-time team restore (epic 87).

Community runtimes are in-process, so a restart loses every live team while the
store still records it ``RUNNING``. This module brings those teams back during
lifespan **startup**, awaited, so the app serves no request before the restore
finishes. It contributes nothing else: no route, middleware, allowlist entry,
exception handler or state.

Its place in :func:`akgentic.infra.server.app.server_modules` is after
``CoreModule``. Startups run in list order and shutdowns in reverse, so a client
setup module prepended to that list starts before any team resumes, and the
``CoreModule`` drain owns shutdown. The module has no shutdown work.

The restore runs at app startup, not when the container is wired. A team created
through the container between ``wire_community()`` and app startup is
``RUNNING`` in the store, so the restore stops and resumes it. Nothing in the
server does that, but code holding the container in that window should know.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from akgentic.infra.server.assembly import BaseAppModule
from akgentic.infra.server.deps import CommunityServices


class RestoreRunningTeamsModule(BaseAppModule):
    """Lifespan-only module: restore every team left ``RUNNING``, before serving.

    Per-team failures are logged and skipped by ``LocalRuntimeCache.warm``. A
    failure of the store query itself, which runs before any team is resumed,
    propagates and fails startup. The modules already started are unwound, but
    ``CoreModule``'s drain does not run: its shutdown steps follow its ``yield``,
    which an exception skips. No team has been resumed at that point, so nothing
    is left for it to stop.
    """

    name = "restore-running-teams"

    def __init__(self, services: CommunityServices) -> None:
        self._services = services

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        """Restore at startup, in a worker thread, awaited; no shutdown work.

        The container's fields are read here rather than in ``__init__``, so a
        collaborator swapped onto the container after composition is honoured.
        """
        services = self._services
        await asyncio.to_thread(
            services.runtime_cache.warm,
            services.worker_handle,
            services.event_store,
            services.placement,
        )
        yield
