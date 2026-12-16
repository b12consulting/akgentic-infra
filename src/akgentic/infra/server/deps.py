"""Dependency injection containers for tiered service assembly."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from akgentic.catalog import Catalog
from akgentic.core import ActorSystem
from akgentic.infra.adapters.community.local_runtime_cache import LocalRuntimeCache
from akgentic.infra.adapters.community.local_worker_handle import LocalWorkerHandle
from akgentic.infra.adapters.shared.channel_parser_registry import ChannelParserRegistry
from akgentic.infra.adapters.shared.owner_or_admin_policy import OwnerOrAdminPolicy
from akgentic.infra.adapters.shared.team_tree_only_policy import TeamTreeOnlyPolicy
from akgentic.infra.protocols.auth import AuthStrategy
from akgentic.infra.protocols.authz import TeamAccessPolicy
from akgentic.infra.protocols.channels import ChannelRegistry
from akgentic.infra.protocols.event_stream import EventStream
from akgentic.infra.protocols.placement import PlacementStrategy
from akgentic.infra.protocols.runtime_cache import RuntimeCache
from akgentic.infra.protocols.worker_handle import WorkerHandle
from akgentic.infra.protocols.workspace_deletion import WorkspaceDeletionPolicy
from akgentic.infra.server.services.team_service import TeamService
from akgentic.team.manager import TeamManager
from akgentic.team.ports import EventStore, ServiceRegistry


class TierServices(BaseModel):
    """Base dependency container holding services common to all deployment tiers.

    This is a runtime DI container, NOT a serialization model — arbitrary_types_allowed
    is intentional (Golden Rule #1b exemption).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    placement: PlacementStrategy = Field(description="Strategy for placing teams on workers")
    worker_handle: WorkerHandle = Field(description="Worker-level team lifecycle operations")
    auth: AuthStrategy = Field(description="Authentication strategy for incoming requests")
    team_access_policy: TeamAccessPolicy = Field(
        default_factory=OwnerOrAdminPolicy,
        description="Per-team authorization rule (owner-or-admin by default)",
    )
    workspace_deletion_policy: WorkspaceDeletionPolicy = Field(
        default_factory=TeamTreeOnlyPolicy,
        description=(
            "Which of a team's workspace trees its deletion takes with it. The "
            "default approves the team's own _team tree in either scope and "
            "refuses every other kind, so a deployment that wires nothing is safe"
        ),
    )
    event_store: SkipValidation[EventStore] = Field(
        description="Persistence backend for team event sourcing"
    )
    runtime_cache: RuntimeCache = Field(
        description="Cache mapping team IDs to live TeamHandle instances"
    )
    event_stream: EventStream = Field(
        description="Ephemeral event bus for cursor-based replay and fan-out"
    )
    channel_registry: ChannelRegistry = Field(
        description="Registry binding a channel conversation to a team and its entry-point agent"
    )
    catalog: Catalog = Field(description="v2 unified catalog service")
    team_service: TeamService | None = Field(
        default=None,
        description=(
            "Catalog-resolution and team-lifecycle service — always set by wire_* "
            "before the container reaches any consumer; None only during two-phase "
            "construction (the container must exist before TeamService(services, ...) "
            "can be built)"
        ),
    )


class CommunityServices(TierServices):
    """Community-tier service container with embedded TeamManager and catalog.

    Extends TierServices with an in-process TeamManager and the YAML-backed
    unified catalog for single-process deployment. ``worker_handle`` and
    ``runtime_cache`` narrow to the local adapters ``wire_community`` builds,
    so the restore module can call ``LocalRuntimeCache.warm`` without a cast.
    """

    worker_handle: LocalWorkerHandle = Field(
        description="In-process worker handle wrapping the embedded TeamManager"
    )
    runtime_cache: LocalRuntimeCache = Field(
        description="In-process cache mapping team IDs to live TeamHandle instances"
    )
    service_registry: ServiceRegistry = Field(
        description="Service discovery registry (community-specific, used by wiring)"
    )
    actor_system: ActorSystem = Field(description="Actor system for managing agent lifecycle")
    team_manager: TeamManager = Field(description="Team lifecycle manager (embedded, in-process)")
    channel_parser_registry: ChannelParserRegistry = Field(
        description="Registry of channel message parsers"
    )
