"""Team CRUD and action endpoints — create, list, get, delete, message, stop, restore, events."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from akgentic.catalog.models.errors import CatalogValidationError, EntryNotFoundError
from akgentic.infra.errors import (
    MetadataValidationError,
    TeamNotFoundError,
    TeamStateConflictError,
)
from akgentic.infra.protocols.authz import TeamAccessPolicy, UserAccessContext
from akgentic.infra.server.auth import RequestUser, get_request_user
from akgentic.infra.server.models import (
    AgentStateListResponse,
    AgentStateResponse,
    CreateTeamRequest,
    EmitMessageRequest,
    EntryPointResponse,
    EventListResponse,
    EventResponse,
    HumanInputRequest,
    SendMessageRequest,
    TeamDescriptionResponse,
    TeamListResponse,
    TeamMetadataResponse,
    TeamResponse,
    UpdateTeamDescriptionRequest,
    UpdateTeamMetadataRequest,
)
from akgentic.infra.server.routes._message_payload import (
    decode_notification,
    resolve_send_payload,
)
from akgentic.infra.server.routes._team_access import (
    get_team_access_policy,
    get_team_service,
    require_team_access,
)
from akgentic.infra.server.services._metadata_payload import dump_metadata
from akgentic.infra.server.services.team_service import CatalogTeamEntryMissingError, TeamService
from akgentic.infra.server.state_keys import CHANNEL_REGISTRY, CONNECTION_MANAGER
from akgentic.team import EventNotFoundError
from akgentic.team.models import Process, TeamStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/teams", tags=["teams"])


def _process_to_response(process: Process) -> TeamResponse:
    """Convert a Process model to a TeamResponse.

    The single conversion point for every route returning a ``TeamResponse``,
    which is why the metadata ``__model__`` strip belongs here: the persisted
    value carries the tag for the store's benefit, the wire never does, and one
    site means no route can forget.
    """
    team_name = process.team_name or process.catalog_namespace or str(process.team_id)
    return TeamResponse(
        team_id=process.team_id,
        name=team_name,
        status=process.status.value,
        user_id=process.user_id,
        created_at=process.created_at,
        updated_at=process.updated_at,
        metadata=dump_metadata(process.metadata),
        catalog_namespace=process.catalog_namespace,
        description=process.team_description,
        entry_point=EntryPointResponse(
            name=process.entry_point.name, role=process.entry_point.role
        ),
    )


@router.post("", status_code=201, response_model=TeamResponse)
async def create_team(
    body: CreateTeamRequest,
    user: RequestUser = Depends(get_request_user),
    service: TeamService = Depends(get_team_service),
    policy: TeamAccessPolicy = Depends(get_team_access_policy),
) -> TeamResponse:
    """Create a new team from a catalog namespace, optionally with metadata.

    ``body.metadata`` is plain JSON validated server-side against the type the
    team's catalog entry declares; a rejected body is a 422 and creates nothing.

    Four outcomes, and the point of the three failures is that they are told
    apart: **404** when the namespace holds nothing, **404** naming the
    condition when it exists but holds no team entry, **409** carrying the
    catalog's own message when it exists and its stored entries are invalid, and
    **201** otherwise. The 409 body is what
    ``GET /admin/catalog/team/{namespace}/resolve`` returns for the same state.
    """
    logger.info("POST /teams — catalog_namespace=%s", body.catalog_namespace)
    try:
        resolved = await asyncio.to_thread(
            service.resolve_team_metadata,
            body.catalog_namespace,
            body.metadata,
        )
        if not await policy.can_create(
            ctx=UserAccessContext(metadata_indexes=resolved.metadata_indexes),
            user=user,
        ):
            raise HTTPException(status_code=403, detail="Team creation not allowed")
        process = await asyncio.to_thread(
            service.create_resolved_team,
            resolved,
            user_id=user.user_id,
            user_email=user.email,
        )
    except MetadataValidationError as exc:
        # Deliberately not _raise_action_error: that helper string-matches the
        # message to 404/409 and would report a validation failure as a conflict.
        logger.warning("Team creation rejected — invalid metadata: %s", exc.detail)
        raise HTTPException(status_code=422, detail=exc.detail) from None
    except CatalogTeamEntryMissingError as exc:
        # Ordered before EntryNotFoundError, its base: the namespace is there,
        # it simply holds no team, and saying "not found" about a namespace the
        # operator can see listed is the lie this story exists to remove.
        logger.warning("Team creation failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except EntryNotFoundError:
        logger.warning(
            "Team creation failed: catalog namespace %s not found",
            body.catalog_namespace,
        )
        raise HTTPException(status_code=404, detail="Catalog namespace not found") from None
    except CatalogValidationError as exc:
        # Deliberately not _raise_action_error: that helper string-matches the
        # message to 404/409 and would classify a validation failure by accident.
        # Deliberately not a fresh HTTPException either — the app-level catalog
        # handler already answers 409 with {detail, errors}, byte-for-byte what
        # GET /admin/catalog/team/{namespace}/resolve returns for this same
        # condition. A local HTTPException would shadow it and drop the errors
        # list, re-splitting the two surfaces this re-raise keeps unified.
        logger.warning(
            "Team creation rejected — catalog namespace %s is invalid: %s",
            body.catalog_namespace,
            exc,
        )
        raise
    return _process_to_response(process)


METADATA_FILTER_PREFIX = "meta."
"""Query-parameter prefix that marks a business-metadata prefix filter."""


def _parse_metadata_filter(request: Request) -> dict[str, list[str]] | None:
    """Collect repeated ``?meta.<key>=<term>`` parameters into a filter.

    Read from ``multi_items()`` rather than declared as a route parameter for
    two reasons: the key set is open — it is whatever the team's metadata model
    declares, which the HTTP layer neither knows nor needs to know — and only
    the multi-item view sees a key given more than once. ``request.query_params``
    keeps one value per key, so reading it the convenient way would silently
    implement last-wins, which is indistinguishable from correct in every
    single-term test.

    Matching is an anchored, case-insensitive **prefix**, and the store combines
    the result: terms within ONE key OR-combine, DISTINCT keys AND-combine.
    Ordinary faceted search — two prefixes on one key could not usefully AND,
    since either one prefixes the other or the pair is unsatisfiable.

    A blank term contributes nothing, and a key whose terms are all blank
    contributes no entry at all: ``"k|"`` would prefix-match every entry under
    that key, which under a disjunction *widens* the answer to everything rather
    than merely failing to narrow it. Dropping blanks here duplicates a rule
    ``akgentic-team`` also applies, which is safe precisely because dropping a
    blank twice is dropping it once — idempotent, unlike escaping.

    Returns:
        The ``key -> [term, ...]`` filter in arrival order, or ``None`` when no
        ``meta.`` parameter survived. ``None`` rather than ``{}``: an empty dict
        is an empty conjunction that some backends would still translate into a
        query, and "no filter" is not a filter that matches everything by
        coincidence.

    Raises:
        HTTPException: 422 naming the offending parameter, when a key is empty.
            ``?meta.=x`` names no field and so asks a question that cannot be
            answered, however the terms combine.
    """
    filters: dict[str, list[str]] = {}
    for name, value in request.query_params.multi_items():
        if not name.startswith(METADATA_FILTER_PREFIX):
            continue
        key = name[len(METADATA_FILTER_PREFIX) :]
        if not key:
            raise HTTPException(
                status_code=422,
                detail=f"query parameter '{name}' names no metadata key",
            )
        if not value:
            continue
        # Verbatim, always: only the store knows whether this term lands in a
        # regex or a LIKE pattern, so the store does all dialect escaping. A
        # pre-escape here would compose with it and match the wrong rows.
        filters.setdefault(key, []).append(value)
    return filters or None


@router.get("", response_model=TeamListResponse)
async def list_teams(
    request: Request,
    user: RequestUser = Depends(get_request_user),
    service: TeamService = Depends(get_team_service),
    policy: TeamAccessPolicy = Depends(get_team_access_policy),
    status: TeamStatus | None = None,
    catalog_namespace: str | None = None,
    page: int = 1,
    size: int = 250,
) -> TeamListResponse:
    """List one page of the current user's teams, plus the total count.

    ``status`` is validated by FastAPI against ``TeamStatus``; an unknown value
    is a 422 raised by the framework, not handled here. Omitting it returns
    every status except ``DELETED`` (the store's default), so a retired team is
    not listed; ``?status=deleted`` still lists retired teams.

    Repeated ``?meta.<key>=<term>`` parameters add a prefix filter on the team's
    business metadata: terms within one key OR-combine, distinct keys
    AND-combine, and matching is an anchored, case-insensitive prefix rather
    than equality. Terms travel to the store verbatim — deriving the index
    entry and escaping it for the store's own dialect happen exactly once,
    inside ``akgentic-team``, and duplicating either here would escape twice and
    match nothing.

    ``catalog_namespace`` narrows to the teams created from that namespace, by
    exact match; a blank value means no filter. Unlike the other two it is
    applied in the service rather than pushed into the store, which has no such
    parameter — see ``TeamService.list_teams``.

    No filter widens the set beyond the caller's own teams: ``user_id`` comes
    from the request identity seam and is always pushed down alongside, so a
    metadata filter can never reach — or count — another owner's team.
    ``total_count`` counts the filtered set, so it stays consistent with the
    page slice it accompanies.
    """
    metadata = _parse_metadata_filter(request)
    logger.debug(
        "GET /teams — status=%s meta_keys=%s catalog_namespace=%s page=%s size=%s",
        status,
        sorted(metadata) if metadata else None,
        catalog_namespace,
        page,
        size,
    )
    filters = await policy.list_filters(user=user)
    page_slice, total = await asyncio.to_thread(
        service.list_teams_for_policy,
        filters=filters,
        status=status,
        metadata=metadata,
        catalog_namespace=catalog_namespace,
        page=page,
        size=size,
    )
    return TeamListResponse(
        teams=[_process_to_response(p) for p in page_slice],
        total_count=total,
    )


@router.get(
    "/{team_id}",
    response_model=TeamResponse,
    dependencies=[Depends(require_team_access)],
)
def get_team(
    team_id: uuid.UUID,
    service: TeamService = Depends(get_team_service),
) -> TeamResponse:
    """Get a single team by ID."""
    logger.debug("GET /teams/%s", team_id)
    process = service.get_team(team_id)
    if process is None:
        raise HTTPException(status_code=404, detail="Team not found")
    return _process_to_response(process)


@router.delete(
    "/{team_id}",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
async def delete_team(
    team_id: uuid.UUID,
    request: Request,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Stop and delete a team, releasing every chat bound to it.

    A delete is the one lifecycle change a conversation cannot survive, so it
    is where channel bindings are released (ADR-045 §D6) — a stop keeps them,
    because a stop is reversible and the chat's next message brings the team
    back (ADR-045 §D7).

    The release runs **only after** the delete has succeeded: a failed delete
    must not cost the user their conversation. It is also not allowed to fail
    the 204 — the team is gone either way, and refusing to report a committed
    delete does not undo it. A binding left behind by a failed release no
    longer strands its chat in silence — the next message finds the team gone
    and says so (ADR-045 §D7) — but it is not healed either: starting a fresh
    team and rebinding is what issue #487 still owes. That is why this release
    is the only thing releasing a binding today, and why it is worth doing
    even though it cannot fail the route.

    ``service.delete_team`` runs on a worker thread: it stops actors and can
    take a while, and this route is ``async`` so it can await the registry
    directly. The registry must not be pushed onto a thread — the YAML
    implementation's read-modify-write is safe only because the event loop
    serialises it.
    """
    logger.info("DELETE /teams/%s", team_id)
    try:
        await asyncio.to_thread(service.delete_team, team_id)
    except TeamNotFoundError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    except TeamStateConflictError as exc:
        _raise_state_conflict(exc)
    except ValueError:
        # Anything the service did not classify keeps today's answer rather
        # than becoming a 500 — including a bare ValueError rising from the
        # team package, whose conditions this layer cannot name.
        raise HTTPException(status_code=404, detail="Team not found") from None

    # The lookup is inside the guard, not above it: ``require`` raises on an
    # unset slot, and nothing about this route's contract survives a committed
    # delete reported as a 500. Every way the release can fail is one way.
    try:
        await CHANNEL_REGISTRY.require(request).deregister_team(team_id)
    except Exception:
        logger.exception("Releasing channel bindings failed for deleted team %s", team_id)


@router.patch(
    "/{team_id}/metadata",
    status_code=200,
    response_model=TeamMetadataResponse,
    dependencies=[Depends(require_team_access)],
)
def update_team_metadata(
    team_id: uuid.UUID,
    body: UpdateTeamMetadataRequest,
    service: TeamService = Depends(get_team_service),
) -> TeamMetadataResponse:
    """Replace a team's business metadata with a complete new document.

    ``body.metadata`` replaces the stored value outright — a field omitted here
    is gone from the value and from the ``?meta.`` filter index alike. It is
    plain JSON validated server-side against the type the team's card declares;
    a rejected body is a 422 and writes nothing.

    The response carries what was persisted. A failed best-effort push of the
    new value to a live orchestrator is deliberately NOT reflected here: the
    database is the system of record and the actor re-reads on its next resume,
    so reporting an error would misdescribe a write that stands.

    Ownership comes from ``require_team_access`` — the request identity seam and
    the wired policy, never the body — and a team the caller may not see is a
    404, identical to one that does not exist.
    """
    logger.info("PATCH /teams/%s/metadata", team_id)  # never the body: caller business context
    try:
        metadata = service.update_team_metadata(team_id, body.metadata)
    except MetadataValidationError as exc:
        # Deliberately not _raise_action_error: that helper string-matches the
        # message to 404/409 and would report a validation failure as a conflict.
        logger.warning("Metadata update rejected — invalid metadata: %s", exc.detail)
        raise HTTPException(status_code=422, detail=exc.detail) from None
    except ValueError as exc:
        _raise_action_error(exc)
    return TeamMetadataResponse(metadata=dump_metadata(metadata))


@router.patch(
    "/{team_id}/description",
    status_code=200,
    response_model=TeamDescriptionResponse,
    dependencies=[Depends(require_team_access)],
)
def update_team_description(
    team_id: uuid.UUID,
    body: UpdateTeamDescriptionRequest,
    service: TeamService = Depends(get_team_service),
) -> TeamDescriptionResponse:
    """Set, replace or clear a team's description; the user owns it from then on.

    ``body.description`` arrives trimmed and capped by the request model —
    blank is a clear, over 500 characters is a 422 that writes nothing. The
    service writes the server's own store directly through a conditional,
    field-level update, so a running worker is never raced on another field.

    The response carries what was persisted, who owns it and the ``updated_at``
    stamp the write set, never the input echoed. Any status other than
    ``DELETED`` is writable. A deleted record never reaches this body: the
    access gate does not find it and answers 404. The service's own **409**
    for a deleted record is still mapped by type through
    ``_raise_state_conflict`` for a race past the gate — deliberately
    not ``_raise_action_error``, which reads the word "deleted" in a message as
    a 404. Both typed errors subclass ``ValueError``, so no ``ValueError`` arm
    may precede them here.

    Ownership comes from ``require_team_access`` — the request identity seam
    and the wired policy, never the body — and a team the caller may not see is
    a 404, identical to one that does not exist.

    Sync on purpose, like ``update_team_metadata``: the store write is blocking
    I/O and belongs on the threadpool.
    """
    logger.info("PATCH /teams/%s/description", team_id)  # never the body: user-authored text
    try:
        process = service.update_team_description(team_id, body.description)
    except TeamNotFoundError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    except TeamStateConflictError as exc:
        _raise_state_conflict(exc)
    return TeamDescriptionResponse(
        description=process.team_description,
        origin=process.description_origin.value,
        updated_at=process.updated_at,
    )


# --- Action Endpoints ---


@router.post(
    "/{team_id}/message",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def send_message(
    team_id: uuid.UUID,
    body: SendMessageRequest,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Send a message to a running team.

    Accepts either a plain ``content`` string or a pre-formed typed ``Message``
    (the ``message`` wire envelope, deserialized to the concrete type for agent
    processing); a bad envelope is a 400 (ADR-22). Team-state errors map through
    ``_raise_action_error``.
    """
    logger.info("POST /teams/%s/message", team_id)
    try:
        content = resolve_send_payload(body, team_id, service.get_team)
        service.send_message(team_id, content)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/message/{agent_name}",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def send_message_to_agent(
    team_id: uuid.UUID,
    agent_name: str,
    body: SendMessageRequest,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Send a message (plain ``content`` or typed ``message`` envelope) to a specific agent."""
    logger.info("POST /teams/%s/message/%s", team_id, agent_name)
    try:
        content = resolve_send_payload(body, team_id, service.get_team)
        service.send_message_to(team_id, agent_name, content)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/message/from/{sender_name}/to/{recipient_name}",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def send_message_from_to(
    team_id: uuid.UUID,
    sender_name: str,
    recipient_name: str,
    body: SendMessageRequest,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Send a message (plain ``content`` or typed ``message``) from one agent to another."""
    logger.info("POST /teams/%s/message/from/%s/to/%s", team_id, sender_name, recipient_name)
    try:
        content = resolve_send_payload(body, team_id, service.get_team)
        service.send_message_from_to(team_id, sender_name, recipient_name, content)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/notification",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def emit_notification(
    team_id: uuid.UUID,
    body: EmitMessageRequest,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Inject a pre-formed notification Message into a running team.

    Deserializes the ``__model__``-tagged payload back into the concrete
    ``Message`` and publishes it to the team's subscribers with no agent
    processing (ADR-22). A decode failure, or a payload that is not a notification
    (``decode_notification``), is a client error (400); team-state errors map
    through ``_raise_action_error``.
    """
    logger.info("POST /teams/%s/notification", team_id)
    message = decode_notification(body.message, team_id)
    try:
        service.emit_message(team_id, message)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/human-input",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def human_input(
    team_id: uuid.UUID,
    body: HumanInputRequest,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Provide human input in response to an agent request."""
    logger.info("POST /teams/%s/human-input", team_id)
    try:
        service.process_human_input(team_id, body.content, body.message_id)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/stop",
    status_code=204,
    dependencies=[Depends(require_team_access)],
)
def stop_team(
    team_id: uuid.UUID,
    service: TeamService = Depends(get_team_service),
) -> None:
    """Stop a running team without deleting persisted data."""
    logger.info("POST /teams/%s/stop", team_id)
    try:
        service.stop_team(team_id)
    except ValueError as exc:
        _raise_action_error(exc)


@router.post(
    "/{team_id}/restore",
    status_code=200,
    response_model=TeamResponse,
    dependencies=[Depends(require_team_access)],
)
def restore_team(
    team_id: uuid.UUID,
    request: Request,
    service: TeamService = Depends(get_team_service),
) -> TeamResponse:
    """Restore a stopped team and notify waiting WebSocket connections."""
    logger.info("POST /teams/%s/restore", team_id)
    try:
        process = service.restore_team(team_id)
    except ValueError as exc:
        _raise_action_error(exc)

    conn_mgr = CONNECTION_MANAGER.get(request)
    if conn_mgr is not None:
        from akgentic.infra.server.routes.ws import notify_restore

        notify_restore(conn_mgr, service, team_id)

    return _process_to_response(process)


@router.get(
    "/{team_id}/events",
    response_model=EventListResponse,
    dependencies=[Depends(require_team_access)],
)
def get_events(
    team_id: uuid.UUID,
    after_event_id: uuid.UUID | None = None,
    service: TeamService = Depends(get_team_service),
) -> EventListResponse:
    """Get persisted events for a team, or only those after ``after_event_id``."""
    logger.debug("GET /teams/%s/events after_event_id=%s", team_id, after_event_id)
    try:
        events = service.get_events(team_id, after_event_id=after_event_id)
    except TeamNotFoundError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    except TeamStateConflictError as exc:
        _raise_state_conflict(exc)
    except ValueError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    except EventNotFoundError:
        # A stale cursor is a bad cursor, not a missing team — 404 here would tell
        # the client the team is gone and tear down a live team's view.
        raise HTTPException(
            status_code=400, detail=f"Unknown after_event_id cursor: {after_event_id}"
        ) from None
    return EventListResponse(
        events=[
            EventResponse(
                team_id=ev.team_id,
                sequence=ev.sequence,
                event=ev.event.model_dump(mode="json"),
                timestamp=ev.timestamp,
            )
            for ev in events
        ]
    )


@router.get(
    "/{team_id}/agent-states",
    response_model=AgentStateListResponse,
    dependencies=[Depends(require_team_access)],
)
def get_agent_states(
    team_id: uuid.UUID,
    agent_id: uuid.UUID | None = Query(
        default=None,
        description=(
            "Narrow the response to the snapshot of this one agent, by its UUID. An agent "
            "with no snapshot yields an empty list; a value that is not a UUID is a 422. "
            "Omit for every agent's snapshot."
        ),
    ),
    service: TeamService = Depends(get_team_service),
) -> AgentStateListResponse:
    """Get the latest persisted state snapshot for each agent of a team.

    With ``agent_id``, only that agent's snapshot is returned — an empty list
    when it has none.
    """
    logger.debug("GET /teams/%s/agent-states agent_id=%s", team_id, agent_id)
    try:
        snapshots = service.get_agent_states(team_id, agent_id=agent_id)
    except TeamNotFoundError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    except TeamStateConflictError as exc:
        _raise_state_conflict(exc)
    except ValueError:
        raise HTTPException(status_code=404, detail="Team not found") from None
    return AgentStateListResponse(
        states=[
            AgentStateResponse(
                agent_id=s.agent_id,
                name=s.name,
                state=s.state.model_dump(mode="json"),
                updated_at=s.updated_at,
            )
            for s in snapshots
        ]
    )


def _raise_state_conflict(exc: TeamStateConflictError) -> NoReturn:
    """Answer 409 with the service's own description of the conflicting state.

    The counterpart to the ``TeamNotFoundError → 404`` branch beside every call
    site: classification is by exception type, and the message only ever travels
    into the body. That is the difference from ``_raise_action_error`` below,
    which decides the status by looking for words in the message.

    Raises:
        HTTPException: 409 carrying ``str(exc)``.
    """
    logger.warning("Team state conflict: %s", exc)
    raise HTTPException(status_code=409, detail=str(exc)) from None


def _raise_action_error(exc: ValueError) -> NoReturn:
    """Map ValueError messages to appropriate HTTP status codes.

    Raises:
        HTTPException: 404 for not-found/deleted errors, 409 for state conflicts.

    Note:
        String matching on exception messages is fragile. Department/enterprise
        tiers should replace this with structured error codes (e.g. typed
        exception subclasses with an ``http_status`` attribute).
    """
    detail = str(exc)
    if "not found" in detail or "deleted" in detail:
        logger.debug("Action error (not found): %s", detail)
        raise HTTPException(status_code=404, detail=detail) from None
    logger.warning("Action error: %s", detail)
    raise HTTPException(status_code=409, detail=detail) from None
