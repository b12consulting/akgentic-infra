"""The memories and skills of the user. Every rule is in ``Library``."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from akgentic.infra.server.auth import RequestUser, get_request_user
from akgentic.infra.server.models import (
    CreateSkillRequest,
    LibraryScope,
    MemoryRequest,
    MemoryResponse,
    RestoreRequest,
    SkillResponse,
    SkillSummaryResponse,
    UpdateMemoryRequest,
    UpdateSkillRequest,
)
from akgentic.infra.server.state_keys import LIBRARY
from akgentic.tool.library import (
    SHARED_SCOPE,
    Author,
    Caller,
    Library,
    MemoryRecord,
    RecordNotFoundError,
    Scope,
    SkillRecord,
    SkillSummary,
)
from akgentic.tool.library.models import AnyRecord

router = APIRouter(prefix="/library", tags=["library"])

Kind = Literal["skills", "memories"]
_RECORDS = {"skills": SkillRecord, "memories": MemoryRecord}


def _library(request: Request) -> Iterator[Library]:
    try:
        yield LIBRARY.require(request)
    except ValidationError as error:
        # The catalog's handler would answer with the stored data, possibly another user's.
        raise RuntimeError("The library holds a damaged record.") from error


def _caller(user: Annotated[RequestUser, Depends(get_request_user)]) -> Caller:
    return Caller(author=Author(user_id=user.user_id), is_admin="admin" in user.roles)


LibraryDep = Annotated[Library, Depends(_library)]
CallerDep = Annotated[Caller, Depends(_caller)]


def _find(library: Library, kind: Kind, record_id: uuid.UUID, caller: Caller) -> AnyRecord:
    """Return the record, if it is of this kind."""
    record = library.get(record_id, caller)
    if not isinstance(record, _RECORDS[kind]):
        raise RecordNotFoundError(f"The record {record_id} does not exist.")
    return record


def _scope(scope: LibraryScope) -> Scope:
    return Scope(scope_id=scope.scope_id, metadata=scope.metadata)


def _update(
    library: Library,
    kind: Kind,
    record_id: uuid.UUID,
    body: UpdateSkillRequest | UpdateMemoryRequest,
    caller: Caller,
) -> AnyRecord:
    changes = body.model_dump(exclude={"scope", "expected_version"})
    record = _find(library, kind, record_id, caller).model_copy(
        update=changes | {"scope": _scope(body.scope)}
    )
    return library.update(record, caller, expected_version=body.expected_version)


@router.get("/skills", response_model=list[SkillSummaryResponse])
def list_skills(library: LibraryDep, caller: CallerDep) -> list[SkillSummary]:
    """List the user's skills and every shared one, without their content."""
    return library.list_skills(caller.author.user_id)


@router.get("/memories", response_model=list[MemoryResponse])
def list_memories(library: LibraryDep, caller: CallerDep) -> list[MemoryRecord]:
    """List the user's memories, those an agent deleted included."""
    return library.list_memories(caller.author.user_id)


@router.post("/skills", status_code=201, response_model=SkillResponse)
def create_skill(body: CreateSkillRequest, library: LibraryDep, caller: CallerDep) -> AnyRecord:
    """Create a personal skill, or a shared one for an administrator."""
    record = SkillRecord(
        owner=SHARED_SCOPE if body.shared else caller.author.user_id,
        author=caller.author,
        name=body.name,
        description=body.description,
        content=body.content,
        scope=_scope(body.scope),
    )
    return library.create(record, caller)


@router.post("/memories", status_code=201, response_model=MemoryResponse)
def create_memory(body: MemoryRequest, library: LibraryDep, caller: CallerDep) -> AnyRecord:
    """Create a memory."""
    record = MemoryRecord(
        owner=caller.author.user_id,
        author=caller.author,
        text=body.text,
        tag=body.tag,
        scope=_scope(body.scope),
    )
    return library.create(record, caller)


@router.put("/skills/{record_id}", response_model=SkillResponse)
def update_skill(
    record_id: uuid.UUID, body: UpdateSkillRequest, library: LibraryDep, caller: CallerDep
) -> AnyRecord:
    """Write a new version of a skill."""
    return _update(library, "skills", record_id, body, caller)


@router.put("/memories/{record_id}", response_model=MemoryResponse)
def update_memory(
    record_id: uuid.UUID, body: UpdateMemoryRequest, library: LibraryDep, caller: CallerDep
) -> AnyRecord:
    """Write a new version of a memory."""
    return _update(library, "memories", record_id, body, caller)


@router.get("/{kind}/{record_id}", response_model=SkillResponse | MemoryResponse)
def get_record(
    kind: Kind, record_id: uuid.UUID, library: LibraryDep, caller: CallerDep
) -> AnyRecord:
    """Return a full record."""
    return _find(library, kind, record_id, caller)


@router.delete("/{kind}/{record_id}", status_code=204)
def delete_record(kind: Kind, record_id: uuid.UUID, library: LibraryDep, caller: CallerDep) -> None:
    """Remove a record and its versions for good."""
    _find(library, kind, record_id, caller)
    library.delete(record_id, caller)


@router.get("/{kind}/{record_id}/versions", response_model=list[SkillResponse | MemoryResponse])
def list_versions(
    kind: Kind, record_id: uuid.UUID, library: LibraryDep, caller: CallerDep
) -> list[AnyRecord]:
    """List the earlier versions, newest first."""
    _find(library, kind, record_id, caller)
    return library.list_versions(record_id, caller)


@router.post("/{kind}/{record_id}/restore", response_model=SkillResponse | MemoryResponse)
def restore_version(
    kind: Kind,
    record_id: uuid.UUID,
    body: RestoreRequest,
    library: LibraryDep,
    caller: CallerDep,
) -> AnyRecord:
    """Write a version again as the current one. This also brings back a deleted memory."""
    _find(library, kind, record_id, caller)
    return library.restore(record_id, body.version, caller, expected_version=body.expected_version)
