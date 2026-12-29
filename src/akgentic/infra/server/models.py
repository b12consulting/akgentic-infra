"""Pydantic request/response models for the REST API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from akgentic.tool.library import MetadataValue

# The cap a user's description is held to, measured after trimming. The store
# writes what it is handed, so this is the only place the limit is enforced.
MAX_TEAM_DESCRIPTION_LENGTH = 500


class CreateTeamRequest(BaseModel):
    """Request body for POST /teams.

    ``metadata`` is raw JSON that the route deserializes immediately into the
    team's declared metadata model; it never becomes application state, so this
    is NOT the ``dict[str, Any]`` anti-pattern (Golden Rule #1) — the same
    documented exception ``SendMessageRequest.message`` carries.

    It differs from that field in the way that matters: ``message`` is a
    polymorphic *wire envelope* whose ``__model__`` tag names the class to
    reconstruct, whereas this field carries **no type name at all**. The type is
    resolved server-side from the team's ``TeamCard.metadata_type`` — catalog
    data the deployment controls — and the body is validated against it. A
    ``__model__`` key here is therefore a request error (422), never an
    instruction. See ADR-24 §D3.
    """

    catalog_namespace: str = Field(
        description="Catalog namespace (v2) whose team entry resolves into a TeamCard"
    )
    params: dict[str, str] = Field(
        default_factory=dict,
        description="Pass-through configuration parameters",
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Plain-JSON business metadata, validated against the metadata_type the "
            "team's catalog entry declares. Names no type: a __model__ key at any "
            "depth is rejected with 422."
        ),
    )


class EntryPointResponse(BaseModel):
    """The team's entry point as a plain wire value: the agent that receives external messages."""

    name: str = Field(description="The entry point's spawned name, as on ActorAddress.name")
    role: str = Field(description="The entry point's role")


class TeamResponse(BaseModel):
    """Serialized team metadata returned by team endpoints."""

    team_id: uuid.UUID = Field(description="Unique team identifier")
    name: str = Field(description="Human-readable team name")
    status: str = Field(description="Current team lifecycle status")
    user_id: str = Field(description="Owner user identifier")
    created_at: datetime = Field(description="Team creation timestamp")
    updated_at: datetime = Field(description="Last status change timestamp")
    metadata: dict[str, object] | None = Field(
        default=None,
        description=(
            "The team's business metadata as plain JSON, or null when it carries "
            "none. Never includes the __model__ tag — that is a persistence "
            "concern, and this value is accepted verbatim back on create/update."
        ),
    )
    # Appended last, never inserted: this is a pinned wire shape that clients
    # read by key and that must keep working against a server predating the
    # field. Additive at the end; a field in the middle is a breaking change.
    catalog_namespace: str | None = Field(
        default=None,
        description=(
            "The catalog namespace the team was created from, or null when it was "
            "not catalog-sourced. Also accepted as a ?catalog_namespace= filter on "
            "GET /teams, where it matches exactly."
        ),
    )
    description: str | None = Field(
        default=None,
        description=(
            "The team's description as persisted, or null when none has been set. "
            "Who wrote it is not carried here; only PATCH /teams/{team_id}/description "
            "answers that."
        ),
    )
    entry_point: EntryPointResponse | None = Field(
        default=None,
        description="The agent that receives external messages: the user's own seat.",
    )


class UpdateTeamMetadataRequest(BaseModel):
    """Request body for PATCH /teams/{team_id}/metadata.

    ``metadata`` is raw JSON that the route deserializes immediately into the
    team's declared metadata model; it never becomes application state, so this
    is NOT the ``dict[str, Any]`` anti-pattern (Golden Rule #1) — the same
    documented exception ``SendMessageRequest.message`` and
    ``EmitMessageRequest.message`` carry.

    It differs from those two in the way that matters: they are polymorphic
    *wire envelopes* whose ``__model__`` tag names the class to reconstruct,
    whereas this field carries **no type name at all**. The type is chosen by
    the server from the team's persisted ``TeamCard.metadata_type`` — catalog
    data the deployment controls — and the body is validated against it. A
    ``__model__`` key here is therefore a request error (422), never an
    instruction. See ADR-24 §D3.

    The document is complete and replaces the stored one outright: a field set
    before and absent here is gone. Merging would make "which fields are
    indexed now" a function of write history rather than of the current value.
    """

    metadata: dict[str, Any] = Field(
        description=(
            "The COMPLETE plain-JSON business metadata document, validated against "
            "the metadata_type the team's card declares. Replaces the stored value "
            "outright. Names no type: a __model__ key at any depth is rejected with "
            "422. An empty object resets a typed team's fields to their defaults (422 "
            "when a field is required) and is the only legal body for an untyped team."
        )
    )


class TeamMetadataResponse(BaseModel):
    """Response body for PATCH /teams/{team_id}/metadata.

    Symmetric with ``UpdateTeamMetadataRequest`` and with
    ``CreateTeamRequest.metadata``: same key, same plain-JSON shape, so the
    value a client reads back is the value it may send again.
    """

    metadata: dict[str, Any] | None = Field(
        description=(
            "The team's metadata after the update, as plain JSON, or null when the "
            "update cleared it. Never includes the __model__ tag — that is a "
            "persistence concern, and this value is accepted verbatim back on "
            "create/update."
        )
    )


class UpdateTeamDescriptionRequest(BaseModel):
    """Request body for PATCH /teams/{team_id}/description.

    The key is required and nullable: ``null`` clears the description, while an
    empty body ``{}`` is a 422 rather than a clear, so an accidental empty
    request cannot wipe what a user wrote.
    """

    description: str | None = Field(
        description=(
            "The new description, or null to clear it. Surrounding whitespace is "
            "trimmed, an all-whitespace value is a clear, and more than 500 "
            "characters after trimming is rejected with 422."
        )
    )

    @field_validator("description")
    @classmethod
    def _normalise(cls, value: str | None) -> str | None:
        """Trim the text, map a blank result to ``None`` and enforce the cap.

        Normalised here so the service and the store receive the value exactly
        as it will be persisted: the store writes byte for byte and performs no
        validation of its own. The ``ValueError`` surfaces as FastAPI's standard
        422 body, before anything is written.
        """
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if len(trimmed) > MAX_TEAM_DESCRIPTION_LENGTH:
            msg = (
                f"description is {len(trimmed)} characters after trimming; "
                f"the maximum is {MAX_TEAM_DESCRIPTION_LENGTH}"
            )
            raise ValueError(msg)
        return trimmed


class TeamDescriptionResponse(BaseModel):
    """Response body for PATCH /teams/{team_id}/description.

    Carries what was persisted, never the input echoed: all three fields are
    read off the ``Process`` the store returned — ``description`` after
    trimming, ``origin`` as the owner the store recorded, and ``updated_at``
    as the stamp the write set. The stamp travels so a client that saves
    locally can keep its cached team as fresh as the record; a replay guard
    comparing notification timestamps against the cached ``updated_at`` is
    only correct if this response carries the moved stamp.
    """

    description: str | None = Field(
        description="The persisted description after the update, or null when it was cleared"
    )
    origin: str = Field(
        description="Who owns the persisted description: 'user' for this endpoint's writes"
    )
    updated_at: datetime = Field(
        description="The team's updated_at stamp as set by this write, from the persisted record"
    )


class TeamListResponse(BaseModel):
    """Response body for GET /teams (one numbered page + full owned count)."""

    teams: list[TeamResponse] = Field(description="Current page of team metadata entries")
    total_count: int = Field(description="Total teams for the user across all pages")


class SendMessageRequest(BaseModel):
    """Request body for the POST /teams/{team_id}/message[...] routes.

    Carries EXACTLY ONE of two mutually exclusive payloads (enforced below):

    - ``content``: a plain ``str`` — the framework wraps it in the team's
      default message type (unchanged legacy behaviour).
    - ``message``: a pre-formed *processing* ``Message`` as a wire envelope — a
      serialized ``Message.model_dump(mode="json")`` dict carrying the
      ``__model__`` tag. The route deserializes it into the concrete typed
      ``Message`` and hands it to ``TeamService.send_message*`` for agent
      processing. It is deserialized immediately and never becomes application
      state, so this is NOT the ``dict[str, Any]`` anti-pattern (Golden Rule #1)
      — the same documented polymorphic-envelope exception ``EmitMessageRequest``
      carries for the publish-only ``/notification`` route.
    """

    content: str | None = Field(
        default=None, description="Plain-string message content (framework wraps it)"
    )
    message: dict[str, Any] | None = Field(
        default=None,
        description="Serialized Message dict (model_dump(mode='json')) carrying the __model__ tag",
    )

    @model_validator(mode="after")
    def _exactly_one_payload(self) -> SendMessageRequest:
        """Require exactly one of ``content`` / ``message`` (neither and both are errors)."""
        if (self.content is None) == (self.message is None):
            raise ValueError("exactly one of 'content' or 'message' must be set")
        return self


class EmitMessageRequest(BaseModel):
    """Request body for POST /teams/{team_id}/notification.

    ``message`` is a polymorphic-Message wire envelope — a serialized
    ``Message.model_dump(mode="json")`` dict carrying the ``__model__`` tag.
    The route deserializes it immediately into a concrete typed ``Message``
    via ``deserialize_object``; it never becomes application state, so this
    is NOT the ``dict[str, Any]`` anti-pattern (Golden Rule #1). A typed
    ``message: Message`` field was rejected: ``SerializableBaseModel`` only
    strips ``__model__`` for the declared class and would not dispatch a base
    annotation to the concrete subclass — ``deserialize_object`` is the
    reconstruction path.
    """

    message: dict[str, Any] = Field(
        description="Serialized Message dict (model_dump(mode='json')) carrying the __model__ tag"
    )


class HumanInputRequest(BaseModel):
    """Request body for POST /teams/{team_id}/human-input."""

    content: str = Field(description="Human response content")
    message_id: str = Field(
        description=(
            "Inner Message.id (SentMessage.message.id) of the original message "
            "being answered — the id a reply's parent_id references, not the "
            "outer SentMessage envelope id."
        )
    )


class EventResponse(BaseModel):
    """Serialized form of a PersistedEvent."""

    team_id: uuid.UUID = Field(description="Team instance this event belongs to")
    sequence: int = Field(description="Monotonically increasing event sequence number")
    event: dict[str, object] = Field(description="Serialized event payload")
    timestamp: datetime = Field(description="Timestamp when the event was persisted")


class EventListResponse(BaseModel):
    """Response body for GET /teams/{team_id}/events."""

    events: list[EventResponse] = Field(description="List of persisted events")


class AgentStateResponse(BaseModel):
    """Serialized form of a persisted AgentStateSnapshot.

    A faithful passthrough of the snapshot store: ``agent_id`` and ``name``
    are returned exactly as stored (no resolution / re-keying), and ``state``
    is the snapshot's serialized ``BaseState`` — same shape convention as
    ``EventResponse.event``.
    """

    agent_id: str = Field(
        description="Snapshot's stored agent identifier, returned as-is (no resolution)"
    )
    name: str | None = Field(
        description="Agent display name as stored; None for pre-Epic-23 snapshots"
    )
    state: dict[str, object] = Field(description="Serialized agent state payload")
    updated_at: datetime = Field(description="Timestamp when the snapshot was taken")


class AgentStateListResponse(BaseModel):
    """Response body for GET /teams/{team_id}/agent-states."""

    states: list[AgentStateResponse] = Field(description="List of persisted agent state snapshots")


# --- Workspace response models ---


class WorkspaceFileEntry(BaseModel):
    """Single entry in a workspace file tree listing."""

    name: str = Field(description="File or directory name")
    is_dir: bool = Field(description="True if entry is a directory")
    size: int = Field(description="File size in bytes (0 for directories)")


class WorkspaceTreeResponse(BaseModel):
    """Response body for GET /workspace/{team_id}/tree."""

    team_id: str = Field(description="Team identifier")
    path: str = Field(description="Listed directory path")
    entries: list[WorkspaceFileEntry] = Field(description="Directory entries")


class WorkspaceFileUploadResponse(BaseModel):
    """Response body for POST /workspace/{team_id}/file."""

    path: str = Field(description="Destination file path")
    size: int = Field(description="File size in bytes")


# --- Library models ---


class _LibraryBody(BaseModel):
    """An unknown field is refused, so that a misspelt condition is never lost."""

    model_config = ConfigDict(extra="forbid")


# Never the library's own ``Scope`` in a body: it imports the class a ``__model__`` key names.
class LibraryScope(_LibraryBody):
    """Where a record applies. An empty field is no condition."""

    scope_id: str
    metadata: list[MetadataValue]


class SkillRequest(_LibraryBody):
    """What a user writes in a skill."""

    name: str
    description: str
    content: str
    scope: LibraryScope


class CreateSkillRequest(SkillRequest):
    """Request body for POST /library/skills."""

    shared: bool = False


class UpdateSkillRequest(SkillRequest):
    """Request body for PUT /library/skills/{record_id}."""

    expected_version: int


class MemoryRequest(_LibraryBody):
    """Request body for POST /library/memories."""

    text: str
    tag: str | None
    scope: LibraryScope


class UpdateMemoryRequest(MemoryRequest):
    """Request body for PUT /library/memories/{record_id}."""

    expected_version: int


class RestoreRequest(_LibraryBody):
    """Request body for POST /library/{kind}/{record_id}/restore."""

    version: int
    expected_version: int


class LibraryAuthor(BaseModel):
    """Who wrote a version. ``agent`` is null for a person."""

    user_id: str
    team_id: uuid.UUID | None
    agent: str | None


class LibraryRecordResponse(BaseModel):
    """What the answers for skills and memories have in common."""

    id: uuid.UUID
    owner: str
    scope: LibraryScope
    author: LibraryAuthor
    version: int
    created_at: datetime
    updated_at: datetime


class MemoryResponse(LibraryRecordResponse):
    """A memory. ``deleted_at`` is set when an agent deleted it."""

    text: str
    tag: str | None
    deleted_at: datetime | None


class SkillSummaryResponse(LibraryRecordResponse):
    """A skill without its content."""

    name: str
    description: str
    based_on: int | None


class SkillResponse(SkillSummaryResponse):
    """A full skill."""

    content: str


class SkillFileEntry(_LibraryBody):
    """One skill of an exported file."""

    name: str
    description: str
    content: str
    scope_id: str


class SkippedSkill(BaseModel):
    """A skill of the file that was not created. ``reason`` is shown to the user."""

    name: str
    reason: str


class SkillImportResponse(BaseModel):
    """Response body for POST /library/skills/import, in the order of the file."""

    imported: list[str]
    skipped: list[SkippedSkill]
