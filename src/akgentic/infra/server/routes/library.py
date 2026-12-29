"""The memories and skills of the user. Every rule is in ``Library``."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import FailFast, TypeAdapter, ValidationError
from pydantic_core import from_json

from akgentic.infra.server.auth import RequestUser, get_request_user
from akgentic.infra.server.models import (
    CreateSkillRequest,
    LibraryScope,
    MemoryRequest,
    MemoryResponse,
    RestoreRequest,
    SkillFileEntry,
    SkillImportResponse,
    SkillResponse,
    SkillSummaryResponse,
    SkippedSkill,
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
    RuleRefusedError,
    Scope,
    SkillRecord,
    SkillSummary,
)
from akgentic.tool.library.models import AnyRecord

router = APIRouter(prefix="/library", tags=["library"])

Kind = Literal["skills", "memories"]
_RECORDS = {"skills": SkillRecord, "memories": MemoryRecord}

_MAX_IMPORT_SIZE = 5 * 1024 * 1024
# Without FailFast, a hostile file collects millions of errors.
_SKILL_FILE: TypeAdapter[list[SkillFileEntry]] = TypeAdapter(
    Annotated[list[SkillFileEntry], FailFast()]
)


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


async def _read_file(request: Request) -> bytes:
    """Return the body, and stop reading it past the limit."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > _MAX_IMPORT_SIZE:
            raise HTTPException(status_code=413, detail="The file has more than 5 MB.")
    return bytes(data)


def _file_entry(library: Library, summary: SkillSummary, caller: Caller) -> SkillFileEntry:
    skill = cast(SkillRecord, library.get(summary.id, caller))
    return SkillFileEntry(
        name=skill.name,
        description=skill.description,
        content=skill.content,
        scope_id=skill.scope.scope_id,
    )


def _import_skill(
    library: Library,
    entry: SkillFileEntry,
    owner: str,
    original: SkillSummary | None,
    caller: Caller,
) -> str | None:
    """Create the skill, or return why it is skipped. *original* is the shared one of its name."""
    if (
        original
        and original.description == entry.description
        and _file_entry(library, original, caller) == entry
    ):
        return "An identical shared skill already exists."
    record = SkillRecord(
        owner=owner,
        author=caller.author,
        name=entry.name,
        description=entry.description,
        content=entry.content,
        scope=Scope(scope_id=entry.scope_id),
    )
    try:
        library.create(record, caller)
    except RuleRefusedError as refusal:
        return str(refusal)
    return None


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


@router.get("/skills/export")
def export_skills(library: LibraryDep, caller: CallerDep) -> Response:
    """Return the skills as a file. A personal one hides the shared one of its name."""
    chosen: dict[tuple[str, str], SkillSummary] = {}
    for skill in library.list_skills(caller.author.user_id):
        key = (skill.name, skill.scope.scope_id)
        if not skill.scope.metadata and (key not in chosen or skill.owner != SHARED_SCOPE):
            chosen[key] = skill
    entries = [_file_entry(library, chosen[key], caller) for key in sorted(chosen)]
    return Response(
        _SKILL_FILE.dump_json(entries, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="skills.json"'},
    )


@router.post("/skills/import")
def import_skills(
    library: LibraryDep,
    caller: CallerDep,
    file: Annotated[bytes, Depends(_read_file)],
    shared: bool = False,
) -> SkillImportResponse:
    """Create the skills of an exported file. Nothing is ever replaced."""
    try:
        # Not ``validate_json``: a key repeated in 5 MB takes it 700 MB, and blocks the server.
        entries = _SKILL_FILE.validate_python(from_json(file))
    except ValueError as error:
        detail = (
            "The file must be a JSON list of skills, "
            "each with a name, a description, a content and a scope_id."
        )
        raise HTTPException(status_code=422, detail=detail) from error
    owner = SHARED_SCOPE if shared else caller.author.user_id
    # ``Library`` refuses a second copy for the same owner, but not a personal copy of a
    # shared skill, which would hide it.
    originals = {
        (skill.name, skill.scope.scope_id): skill
        for skill in ([] if shared else library.list_skills(owner))
        if skill.owner == SHARED_SCOPE
    }
    result = SkillImportResponse(imported=[], skipped=[])
    for entry in entries:
        original = originals.get((entry.name, entry.scope_id))
        reason = _import_skill(library, entry, owner, original, caller)
        if reason is None:
            result.imported.append(entry.name)
        else:
            result.skipped.append(SkippedSkill(name=entry.name, reason=reason))
    return result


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
