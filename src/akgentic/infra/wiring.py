"""Community-tier service wiring — assembles all adapters for single-process deployment."""

from __future__ import annotations

import ipaddress
import logging

from akgentic.catalog import Catalog
from akgentic.catalog.repositories.base import EntryRepository
from akgentic.core import ActorSystem, EventSubscriber
from akgentic.infra.adapters.community.local_event_stream import LocalEventStream
from akgentic.infra.adapters.community.local_placement import LocalPlacement
from akgentic.infra.adapters.community.local_runtime_cache import LocalRuntimeCache
from akgentic.infra.adapters.community.local_worker_handle import LocalWorkerHandle
from akgentic.infra.adapters.shared.channel_dispatcher import ChannelDispatcher
from akgentic.infra.adapters.shared.channel_parser_registry import ChannelParserRegistry
from akgentic.infra.adapters.shared.event_stream_subscriber import EventStreamSubscriber
from akgentic.infra.adapters.shared.owner_or_admin_policy import OwnerOrAdminPolicy
from akgentic.infra.adapters.shared.runtime_cache_eviction_subscriber import (
    RuntimeCacheEvictionSubscriber,
)
from akgentic.infra.adapters.shared.telemetry_subscriber import TelemetrySubscriber
from akgentic.infra.adapters.shared.workspace_deletion_mode import workspace_deletion_policy_for
from akgentic.infra.persistence import build_stores
from akgentic.infra.protocols.authz import TeamAccessPolicy
from akgentic.infra.protocols.channels import ChannelRegistry
from akgentic.infra.server.auth_loader import load_auth_strategy
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.services.team_service import TeamService
from akgentic.infra.server.settings import CommunitySettings
from akgentic.team.manager import TeamManager
from akgentic.team.models import TeamStatus
from akgentic.team.ports import EventStore, NullServiceRegistry
from akgentic.tool.library import (
    LibraryStore,
    register_library_store,
    unregister_library_store,
)

logger = logging.getLogger(__name__)


def wire_community(
    settings: CommunitySettings,
    *,
    team_access_policy: TeamAccessPolicy | None = None,
    event_store: EventStore | None = None,
    catalog_repository: EntryRepository | None = None,
    channel_registry: ChannelRegistry | None = None,
    library_store: LibraryStore | None = None,
    telemetry_subscriber: EventSubscriber | None = None,
) -> CommunityServices:
    """Assemble community-tier services for single-process deployment.

    The container is returned fully wired: ``TeamService`` is constructed here,
    because it needs the finished container, and assigned onto it. No caller has
    any wiring left to do.

    Wiring resumes no team. This process is the community tier's only worker, so
    a team the store still records ``RUNNING`` lost its actors with the previous
    process: wiring marks it ``STOPPED``, the department tier's strategy for a dead
    worker's teams, and ``POST /teams/{id}/restore`` brings it back on request.

    Persistence follows ``settings.persistence_backend`` (YAML by default,
    MongoDB with the ``[mongo]`` extra, PostgreSQL with the ``[postgres]``
    extra), the channel bindings included: the registry comes from the same
    stores, and one instance serves both the container and the outbound
    ``ChannelDispatcher``. A caller that needs a store the settings cannot
    describe passes it instead; an override wins over the setting for that
    store only.

    The library of memories and skills is not on the container: its store is
    registered for the whole process, or none is with ``library_enabled`` off.

    Args:
        settings: Community-tier configuration
        team_access_policy: Per-team authorization rule. Defaults to the
            shared owner-or-admin policy.
        event_store: Team event store to use instead of the one
            ``settings.persistence_backend`` selects.
        catalog_repository: Catalog repository to use instead of the one
            ``settings.persistence_backend`` selects.
        channel_registry: Channel registry to use instead of the one
            ``settings.persistence_backend`` selects.
        library_store: Library store to use instead of the one
            ``settings.persistence_backend`` selects.
        telemetry_subscriber: Subscriber instance to install in the telemetry
            slot, the first shared subscriber, instead of the stock
            ``TelemetrySubscriber``. Only that slot changes; the event-stream,
            cache-eviction and channel-dispatch subscribers stay.

    Returns:
        Fully wired CommunityServices container

    Raises:
        PersistenceBackendUnavailableError: A database backend is selected, a
            store is not injected, and the backend's extra is not installed.
    """
    logger.info("Wiring community services")

    # Server services — request handling, auth, and catalog (no worker-runtime deps).
    # Auth defaults to NoAuth (settings.auth_strategy == "noauth") via the loader,
    # which short-circuits without any entry-point lookup or auth-library import.
    auth = load_auth_strategy(settings.auth_strategy)
    _warn_when_open(settings)
    channel_parser_registry = ChannelParserRegistry(channels_config=settings.channels)

    # Shared backends — persistence and the event bus, used by server and worker alike.
    # ``team_delete_mode`` is the record half of a deletion (purge or retire);
    # ``workspace_delete_mode``, passed to the container below, is the trees half.
    # An injected store carries its own delete mode.
    stores = build_stores(
        settings,
        event_store=event_store,
        catalog_repository=catalog_repository,
        channel_registry=channel_registry,
        library_store=library_store,
    )
    _register_library(settings, stores.library_store)
    event_store = stores.event_store
    channel_registry = stores.channel_registry
    catalog = Catalog(repository=stores.catalog_repository)
    service_registry = NullServiceRegistry()
    event_stream = LocalEventStream()
    # One cache instance: the eviction subscriber below and the container share it.
    runtime_cache = LocalRuntimeCache()

    # Worker runtime — the in-process actor layer that runs the teams.
    actor_system = ActorSystem()
    # One dispatcher for every team: it reads the team off each message and off
    # the lifecycle hooks, so a revived team keeps its channel by construction.
    # With no channel configured the adapter list is empty and the dispatcher
    # returns before any registry lookup, so a database-backed registry costs
    # no read per message and nothing is delivered.
    shared_subscribers: list[EventSubscriber] = [
        telemetry_subscriber if telemetry_subscriber is not None else TelemetrySubscriber(),
        EventStreamSubscriber(event_stream=event_stream),
        RuntimeCacheEvictionSubscriber(runtime_cache),
        ChannelDispatcher(
            adapters=channel_parser_registry.get_adapters(),
            registry=channel_registry,
        ),
    ]
    team_manager = TeamManager(
        actor_system=actor_system,
        event_store=event_store,
        service_registry=service_registry,
        subscribers=shared_subscribers,
    )

    # Worker-side handles — local adapters wrapping the embedded TeamManager.
    placement = LocalPlacement(team_manager, service_registry)
    worker_handle = LocalWorkerHandle(team_manager, service_registry, actor_system)
    _stop_teams_left_running(event_store, worker_handle)

    resolved_team_access_policy = (
        team_access_policy
        if team_access_policy is not None
        else OwnerOrAdminPolicy(admin_list_all_teams=settings.admin_list_all_teams)
    )
    services = CommunityServices(
        # Server services
        auth=auth,
        team_access_policy=resolved_team_access_policy,
        channel_registry=channel_registry,
        channel_parser_registry=channel_parser_registry,
        catalog=catalog,
        # Shared backends
        event_store=event_store,
        service_registry=service_registry,
        event_stream=event_stream,
        # Worker runtime and local handles
        actor_system=actor_system,
        team_manager=team_manager,
        placement=placement,
        worker_handle=worker_handle,
        runtime_cache=runtime_cache,
        workspace_deletion_policy=workspace_deletion_policy_for(settings.workspace_delete_mode),
    )

    # TeamService needs the finished container, so it is built last and assigned
    # onto it. The channel router reaches it through the container too, so there
    # is no second object to hand it to afterwards.
    team_service = TeamService(
        services, workspaces_root=settings.workspaces_root, settings=settings
    )
    services.team_service = team_service
    return services


def _register_library(settings: CommunitySettings, store: LibraryStore) -> None:
    """Set the process's store, or forget an earlier one when the library is off."""
    if settings.library_enabled:
        register_library_store(store)
    else:
        unregister_library_store()


def _warn_when_open(settings: CommunitySettings) -> None:
    """Log one warning when anyone on the network can use the server without a login.

    It reads ``settings.host``: a server started with ``uvicorn --host`` binds
    another address, which this cannot see.
    """
    if settings.auth_strategy == "noauth" and not _is_loopback(settings.host):
        logger.warning(
            "The server listens on %s with no login: anyone who can reach it can run agents "
            "and use their tools. Set AKGENTIC_HOST=127.0.0.1 or configure "
            "AKGENTIC_AUTH_STRATEGY.",
            settings.host,
        )


def _is_loopback(host: str) -> bool:
    """Whether ``host`` binds this machine only; an unknown name does not count."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _stop_teams_left_running(event_store: EventStore, worker_handle: LocalWorkerHandle) -> None:
    """Mark ``STOPPED`` every team a previous process left ``RUNNING``; resume none.

    No team of this process is live yet, so ``stop_team`` only persists the
    status (``TeamManager`` has no runtime to tear down) and no subscriber sees
    it. A per-team failure is logged and skipped; a failing store query fails
    wiring.
    """
    running = event_store.list_teams(status=TeamStatus.RUNNING)
    for process in running:
        try:
            worker_handle.stop_team(process.team_id)
        except Exception:  # noqa: BLE001 — one broken record must not block boot
            logger.warning("Could not mark team %s stopped", process.team_id, exc_info=True)
    if running:
        logger.info("Marked %d team(s) left running by a restart as stopped", len(running))
