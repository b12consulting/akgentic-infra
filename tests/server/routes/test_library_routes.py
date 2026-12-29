"""The ``/library`` routes over HTTP, on a YAML store."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import uuid
from collections.abc import Callable
from typing import Any

import pytest
from akgentic.tool.library import (
    Author,
    Caller,
    Library,
    MemoryRecord,
    MetadataValue,
    Scope,
    SkillRecord,
    SkillSummary,
    get_library_store,
)
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection, Request

from akgentic.infra.server.app import create_app, server_modules
from akgentic.infra.server.assembly import (
    IDENTITY,
    BaseAppModule,
    BuildContext,
    MiddlewareSpec,
)
from akgentic.infra.server.auth import RequestUser, get_request_user
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.middleware.require_auth import RequireAuthMiddleware
from akgentic.infra.server.routes.library import _MAX_IMPORT_SIZE, _read_file, import_skills
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.server.state_keys import LIBRARY

_EVERYWHERE: dict[str, Any] = {"scope_id": "", "metadata": []}
_CLIENT_ACME: dict[str, Any] = {
    "scope_id": "sales",
    "metadata": [{"key": "client", "value": "acme"}],
}
_SKILL: dict[str, Any] = {
    "name": "greet",
    "description": "How to greet",
    "content": "Say hello.",
    "scope": _CLIENT_ACME,
}
_SHARED: dict[str, Any] = _SKILL | {"scope": _EVERYWHERE, "shared": True}
_MEMORY: dict[str, Any] = {"text": "Likes tea", "tag": "food", "scope": _CLIENT_ACME}
_BODIES = {"skills": _SKILL, "memories": _MEMORY}
_CHANGES = {"skills": {"content": "Say hi."}, "memories": {"text": "Likes coffee"}}

_RECORD_KEYS = {"id", "owner", "scope", "author", "version", "created_at", "updated_at"}
_SUMMARY_KEYS = _RECORD_KEYS | {"name", "description", "based_on"}
_KEYS = {
    "skills": _SUMMARY_KEYS | {"content"},
    "memories": _RECORD_KEYS | {"text", "tag", "deleted_at"},
}

both_kinds = pytest.mark.parametrize("kind", ["skills", "memories"])


def _login(app: FastAPI, user_id: str, *roles: str) -> None:
    app.dependency_overrides[get_request_user] = lambda: RequestUser(
        user_id=user_id, roles=list(roles)
    )


@pytest.fixture(autouse=True)
def _alice(app: FastAPI) -> None:
    _login(app, "alice")


def _create(client: TestClient, kind: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    response = client.post(f"/library/{kind}", json=body or _BODIES[kind])
    assert response.status_code == 201, response.text
    created: dict[str, Any] = response.json()
    return created


def _check_shape(record: dict[str, Any], keys: set[str]) -> None:
    assert set(record) == keys
    assert set(record["scope"]) == {"scope_id", "metadata"}
    assert all(set(item) == {"key", "value"} for item in record["scope"]["metadata"])
    assert set(record["author"]) == {"user_id", "team_id", "agent"}


@both_kinds
def test_each_route_answers_with_the_fields_of_the_contract(client: TestClient, kind: str) -> None:
    created = _create(client, kind)
    url = f"/library/{kind}/{created['id']}"
    assert client.get(url).json() == created
    assert created["owner"] == created["author"]["user_id"] == "alice"
    assert created["scope"] == _CLIENT_ACME

    body = _BODIES[kind] | _CHANGES[kind] | {"expected_version": 1}
    updated = client.put(url, json=body)
    versions = client.get(f"{url}/versions")
    restored = client.post(f"{url}/restore", json={"version": 1, "expected_version": 2})
    listed = client.get(f"/library/{kind}")
    assert [r.status_code for r in (updated, versions, restored, listed)] == [200] * 4
    assert versions.json() == [created]
    assert restored.json()["version"] == 3
    for record in (created, updated.json(), *versions.json(), restored.json()):
        _check_shape(record, _KEYS[kind])
    [item] = listed.json()
    _check_shape(item, _SUMMARY_KEYS if kind == "skills" else _KEYS[kind])

    deleted = client.delete(url)
    assert (deleted.status_code, deleted.content) == (204, b"")
    assert client.get(url).status_code == 404
    assert client.get(f"/library/{kind}").json() == []


@both_kinds
def test_an_update_changes_only_what_the_page_may_edit(client: TestClient, kind: str) -> None:
    created = _create(client, kind)
    body = _BODIES[kind] | _CHANGES[kind] | {"expected_version": 1}
    updated = client.put(f"/library/{kind}/{created['id']}", json=body).json()
    changed = {"version": 2, "updated_at": updated["updated_at"]}
    assert updated == created | _CHANGES[kind] | changed


@both_kinds
def test_an_update_without_a_scope_changes_nothing(client: TestClient, kind: str) -> None:
    created = _create(client, kind)
    url = f"/library/{kind}/{created['id']}"
    body = _BODIES[kind] | _CHANGES[kind] | {"expected_version": 1}
    del body["scope"]
    assert client.put(url, json=body).status_code == 422
    assert client.get(url).json() == created


@both_kinds
def test_the_id_of_the_other_kind_is_not_found(client: TestClient, kind: str) -> None:
    other = "memories" if kind == "skills" else "skills"
    created = _create(client, other)
    url = f"/library/{kind}/{created['id']}"
    responses = [
        client.get(url),
        client.put(url, json=_BODIES[kind] | {"expected_version": 1}),
        client.get(f"{url}/versions"),
        client.post(f"{url}/restore", json={"version": 1, "expected_version": 1}),
        client.delete(url),
    ]
    assert [response.status_code for response in responses] == [404] * 5
    assert client.get(f"/library/{other}/{created['id']}").json() == created


def _statuses(client: TestClient, record: dict[str, Any]) -> list[int]:
    """The statuses of read, versions, update, restore and delete, in this order."""
    url = f"/library/skills/{record['id']}"
    body = _SKILL | {"scope": record["scope"]}
    return [
        client.get(url).status_code,
        client.get(f"{url}/versions").status_code,
        client.put(url, json=body | {"expected_version": 1}).status_code,
        client.post(f"{url}/restore", json={"version": 1, "expected_version": 2}).status_code,
        client.delete(url).status_code,
    ]


def test_a_shared_skill_is_read_by_everyone_and_managed_by_administrators(
    app: FastAPI, client: TestClient
) -> None:
    refused = client.post("/library/skills", json=_SHARED)
    assert refused.status_code == 403
    _login(app, "root", "admin")
    shared = _create(client, "skills", _SHARED)
    assert shared["owner"] == "_shared"

    _login(app, "alice")
    assert [skill["id"] for skill in client.get("/library/skills").json()] == [shared["id"]]
    assert _statuses(client, shared) == [200, 403, 403, 403, 403]
    _login(app, "root", "admin")
    assert _statuses(client, shared) == [200, 200, 200, 200, 204]


def test_a_personal_skill_exists_for_its_owner_only(app: FastAPI, client: TestClient) -> None:
    personal = _create(client, "skills")
    for user in (("bob",), ("root", "admin")):
        _login(app, *user)
        assert client.get("/library/skills").json() == []
        assert _statuses(client, personal) == [404] * 5
    _login(app, "alice")
    assert _statuses(client, personal) == [200, 200, 200, 200, 204]


def test_each_refusal_has_its_status_and_a_text(client: TestClient) -> None:
    url = f"/library/skills/{_create(client, 'skills')['id']}"
    responses = {
        404: client.get(f"/library/skills/{uuid.uuid4()}"),
        403: client.post("/library/skills", json=_SHARED),
        409: client.put(url, json=_SKILL | {"expected_version": 7}),
        422: client.post("/library/skills", json=_SKILL),  # the name is taken
    }
    for status, response in responses.items():
        assert response.status_code == status
        assert set(response.json()) == {"detail"}
        assert isinstance(response.json()["detail"], str)
    assert responses[409].json()["detail"].startswith("The record changed")


def test_a_memory_deleted_by_an_agent_is_listed_and_can_come_back(
    app: FastAPI, client: TestClient
) -> None:
    library: Library = LIBRARY.require(app)
    team_id = uuid.uuid4()
    author = Author(user_id="alice", team_id=team_id, agent="@Helper")
    agent = Caller(author=author)
    memory = library.create(MemoryRecord(owner="alice", author=author, text="Likes tea"), agent)
    library.delete(memory.id, agent)

    [listed] = client.get("/library/memories").json()
    assert listed["deleted_at"] is not None
    assert listed["author"] == {"user_id": "alice", "team_id": str(team_id), "agent": "@Helper"}

    restored = client.post(
        f"/library/memories/{memory.id}/restore", json={"version": 2, "expected_version": 2}
    )
    assert restored.json()["deleted_at"] is None


@pytest.mark.parametrize(
    ("kind", "extra"),
    [
        ("memories", {"shared": True}),
        ("memories", {"owner": "bob"}),
        ("skills", {"user_id": "bob"}),
    ],
)
def test_an_unknown_field_is_refused(client: TestClient, kind: str, extra: dict[str, Any]) -> None:
    assert client.post(f"/library/{kind}", json=_BODIES[kind] | extra).status_code == 422
    assert client.get(f"/library/{kind}").json() == []


def test_a_body_cannot_make_the_server_import_a_module(client: TestClient) -> None:
    scope = _EVERYWHERE | {"__model__": "this.Nothing"}
    assert client.post("/library/skills", json=_SKILL | {"scope": scope}).status_code == 422
    assert "this" not in sys.modules


def _no_connection(**_: object) -> None:
    raise RuntimeError("password=hunter2")


def _damaged_record(**_: object) -> None:
    SkillSummary.model_validate({"owner": "bob"})


@pytest.mark.parametrize("fail", [_no_connection, _damaged_record])
def test_a_store_that_fails_is_a_500_without_its_message(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, fail: Callable[..., None]
) -> None:
    monkeypatch.setattr(get_library_store(), "find_skills", fail)
    response = TestClient(app, raise_server_exceptions=False).get("/library/skills")
    assert (response.status_code, response.text) == (500, "Internal Server Error")


class _RefusingAuth:
    async def resolve_request_user(self, connection: HTTPConnection) -> RequestUser:
        raise HTTPException(status_code=401, detail="Not authenticated")


class _LoginModule(BaseAppModule):
    name = "login"

    def contribute_middleware(self, context: BuildContext) -> list[MiddlewareSpec]:
        options = {
            "exact_allowlist": context.allowlist.exact,
            "prefix_allowlist": context.allowlist.prefixes,
        }
        return [
            MiddlewareSpec(middleware_class=RequireAuthMiddleware, layer=IDENTITY, options=options)
        ]


def test_the_library_needs_a_login(
    seeded_settings: CommunitySettings, community_services: CommunityServices
) -> None:
    services = community_services.model_copy(update={"auth": _RefusingAuth()})
    modules = [*server_modules(services, seeded_settings), _LoginModule()]
    client = TestClient(create_app(services, seeded_settings, modules=modules))
    assert client.get("/library/skills").status_code == 401
    assert client.get("/readiness").status_code == 200


def test_no_route_runs_on_the_event_loop(app: FastAPI) -> None:
    routes = [r for r in app.routes if isinstance(r, APIRoute) and r.path.startswith("/library")]
    assert len(routes) == 12
    assert not any(inspect.iscoroutinefunction(route.endpoint) for route in routes)


# --- Export and import ---

_IDENTICAL = "An identical shared skill already exists."


def _entry(
    name: str, description: str = "How", content: str = "Do.", scope_id: str = ""
) -> dict[str, str]:
    return {"name": name, "description": description, "content": content, "scope_id": scope_id}


def _store(
    app: FastAPI, owner: str, entry: dict[str, str], *metadata: MetadataValue
) -> SkillRecord:
    """Create the skill through ``Library``, as its owner or as an administrator."""
    author = Author(user_id="root" if owner == "_shared" else owner)
    fields = {key: entry[key] for key in ("name", "description", "content")}
    scope = Scope(scope_id=entry["scope_id"], metadata=list(metadata))
    record = SkillRecord(owner=owner, author=author, scope=scope, **fields)
    created = LIBRARY.require(app).create(record, Caller(author=author, is_admin=True))
    assert isinstance(created, SkillRecord)
    return created


def _export(client: TestClient) -> Any:
    response = client.get("/library/skills/export")
    assert response.status_code == 200, response.text
    return response.json()


def _import(client: TestClient, entries: Any, *, shared: bool = False) -> Any:
    response = client.post(f"/library/skills/import?shared={shared}", content=json.dumps(entries))
    assert response.status_code == 200, response.text
    return response.json()


def test_the_export_is_a_readable_file(app: FastAPI, client: TestClient) -> None:
    empty = client.get("/library/skills/export")
    assert (empty.status_code, empty.content) == (200, b"[]")

    _store(app, "alice", _entry("refund", "Rembourser un été", "# Refund\nAsk.", "support"))
    response = client.get("/library/skills/export")
    assert response.content.decode() == (
        "[\n"
        "  {\n"
        '    "name": "refund",\n'
        '    "description": "Rembourser un été",\n'
        '    "content": "# Refund\\nAsk.",\n'
        '    "scope_id": "support"\n'
        "  }\n"
        "]"
    )
    assert response.headers["content-type"] == "application/json"
    assert response.headers["content-disposition"] == 'attachment; filename="skills.json"'


def test_the_export_holds_one_skill_per_name_and_scope_id(app: FastAPI, client: TestClient) -> None:
    acme = MetadataValue(key="client", value="acme")
    # Written in both orders, since the store has none.
    _store(app, "alice", _entry("b", "Mine"))
    _store(app, "_shared", _entry("b", "Shared"))
    _store(app, "_shared", _entry("c", "Shared"))
    _store(app, "alice", _entry("c", "Mine"))
    _store(app, "_shared", _entry("a", "Shared", scope_id="sales"))
    _store(app, "_shared", _entry("a", "Shared"))
    _store(app, "alice", _entry("a", "For one client"), acme)
    _store(app, "bob", _entry("d", "Not mine"))
    assert _export(client) == [
        _entry("a", "Shared"),
        _entry("a", "Shared", scope_id="sales"),
        _entry("b", "Mine"),
        _entry("c", "Mine"),
    ]


def test_skills_follow_their_user_to_another_server(app: FastAPI, client: TestClient) -> None:
    _store(app, "alice", _entry("greet", content="Bonjour été\n", scope_id="sales"))
    _store(app, "_shared", _entry("refund"))
    exported = _export(client)
    for skill in client.get("/library/skills").json():
        _login(app, "alice" if skill["owner"] == "alice" else "root", "admin")
        assert client.delete(f"/library/skills/{skill['id']}").status_code == 204
    _login(app, "alice")
    assert _export(client) == []

    assert _import(client, exported) == {"imported": ["greet", "refund"], "skipped": []}
    assert _export(client) == exported
    assert {skill["owner"] for skill in client.get("/library/skills").json()} == {"alice"}


def test_a_user_who_imports_their_own_export_creates_nothing(
    app: FastAPI, client: TestClient
) -> None:
    _store(app, "alice", _entry("greet"))
    _store(app, "_shared", _entry("refund"))
    before = client.get("/library/skills").json()
    result = _import(client, _export(client))
    assert result["imported"] == []
    assert [skipped["name"] for skipped in result["skipped"]] == ["greet", "refund"]
    taken, identical = (skipped["reason"] for skipped in result["skipped"])
    assert taken and taken != _IDENTICAL
    assert identical == _IDENTICAL
    assert client.get("/library/skills").json() == before


@pytest.mark.parametrize("change", [{"description": "Other"}, {"content": "Do. "}])
def test_a_skill_almost_identical_to_a_shared_one_is_imported(
    app: FastAPI, client: TestClient, change: dict[str, str]
) -> None:
    _store(app, "_shared", _entry("refund"))
    entry = _entry("refund") | change
    assert _import(client, [entry])["imported"] == ["refund"]
    assert _export(client) == [entry]


def test_an_administrator_shares_a_skill_they_have(app: FastAPI, client: TestClient) -> None:
    _store(app, "alice", _entry("greet"))
    file = json.dumps(_export(client))
    before = client.get("/library/skills").json()
    refused = client.post("/library/skills/import?shared=true", content=file)
    assert refused.status_code == 403
    assert isinstance(refused.json()["detail"], str)
    assert client.get("/library/skills").json() == before

    _login(app, "alice", "admin")
    assert _import(client, _export(client), shared=True)["imported"] == ["greet"]
    owners = [skill["owner"] for skill in client.get("/library/skills").json()]
    assert sorted(owners) == ["_shared", "alice"]
    [again] = _import(client, _export(client), shared=True)["skipped"]
    assert again["reason"] != _IDENTICAL


def test_a_refused_skill_does_not_stop_the_others(app: FastAPI, client: TestClient) -> None:
    entries = [_entry("a"), _entry("b", content="x" * 20_001), _entry("a", "Again"), _entry("c")]
    result = _import(client, entries)
    assert result["imported"] == ["a", "c"]
    assert [skipped["name"] for skipped in result["skipped"]] == ["b", "a"]
    assert "20000" in result["skipped"][0]["reason"]
    assert _export(client) == [_entry("a"), _entry("c")]


_VALID = json.dumps([_entry("a")])


@pytest.mark.parametrize(
    "file",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"# Refund", id="not JSON"),
        pytest.param(json.dumps(_entry("a")).encode(), id="not a list"),
        pytest.param(b'[{"name": "a", "description": "b", "content": "c"}]', id="missing field"),
        pytest.param(
            json.dumps([_entry("a"), _entry("b") | {"metadata": []}]).encode(), id="extra"
        ),
        pytest.param(json.dumps([_entry("a"), _entry("b") | {"name": 1}]).encode(), id="type"),
        pytest.param(b"[" * 1024 * 1024, id="nesting"),
        pytest.param(_VALID.encode("utf-8-sig"), id="byte order mark"),
        pytest.param(_VALID.encode("utf-16"), id="UTF-16"),
        pytest.param(_VALID.replace("How", "\xe9").encode("latin-1"), id="latin-1"),
        pytest.param(json.dumps([_entry("a"), _entry("\ud800")]).encode(), id="lone surrogate"),
    ],
)
def test_an_invalid_file_is_refused_as_a_whole(client: TestClient, file: bytes) -> None:
    response = client.post("/library/skills/import", content=file)
    assert response.status_code == 422
    assert response.json() == {
        "detail": "The file must be a JSON list of skills, "
        "each with a name, a description, a content and a scope_id."
    }
    assert client.get("/library/skills").json() == []


def test_a_repeated_key_is_one_error(app: FastAPI) -> None:
    """One error per repetition takes 700 MB for a file of 5 MB."""
    file = b'[{"a": 0' + b', "a": 0' * 1000 + b"}]"
    caller = Caller(author=Author(user_id="alice"))
    with pytest.raises(HTTPException) as refused:
        import_skills(LIBRARY.require(app), caller, file)
    assert isinstance(refused.value.__cause__, ValidationError)
    assert refused.value.__cause__.error_count() == 5


def test_a_file_has_a_maximum_size(client: TestClient) -> None:
    file = _VALID.encode().ljust(_MAX_IMPORT_SIZE)
    refused = client.post("/library/skills/import", content=file + b" ")
    assert refused.status_code == 413
    assert client.get("/library/skills").json() == []
    assert client.post("/library/skills/import", content=file).json()["imported"] == ["a"]


def test_nothing_is_read_past_the_maximum_size() -> None:
    chunk = b" " * 1024 * 1024
    asked = 0

    async def receive() -> dict[str, Any]:
        nonlocal asked
        asked += 1
        return {"type": "http.request", "body": chunk, "more_body": asked < 60}

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_read_file(Request({"type": "http", "headers": []}, receive)))
    assert (refused.value.status_code, asked) == (413, 6)


@pytest.mark.parametrize("media_type", ["application/octet-stream", "application/json"])
def test_the_declared_type_of_the_file_is_ignored(client: TestClient, media_type: str) -> None:
    headers = {"Content-Type": media_type}
    response = client.post("/library/skills/import", content=_VALID, headers=headers)
    assert response.json() == {"imported": ["a"], "skipped": []}


def test_a_new_import_completes_one_that_failed(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(app, raise_server_exceptions=False)
    entries = [_entry("a"), _entry("b"), _entry("c")]
    store = get_library_store()
    assert store is not None
    insert = store.insert
    calls = iter(range(3))

    def fail_second(record: Any) -> None:
        if next(calls) == 1:
            raise RuntimeError("no connection")
        insert(record)

    with monkeypatch.context() as patch:
        patch.setattr(store, "insert", fail_second)
        response = client.post("/library/skills/import", content=json.dumps(entries))
    assert response.status_code == 500
    assert _export(client) == entries[:1]

    assert _import(client, entries)["imported"] == ["b", "c"]
    assert _export(client) == entries


def test_only_a_skill_that_looks_identical_is_read(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(app, "_shared", _entry("refund"))
    store = get_library_store()
    assert store is not None
    get = store.get
    read: list[uuid.UUID] = []

    def count(record_id: uuid.UUID) -> Any:
        read.append(record_id)
        return get(record_id)

    monkeypatch.setattr(store, "get", count)
    _import(client, [_entry("greet"), _entry("refund", "Other")])
    assert read == []
    _import(client, [_entry("refund")])
    assert len(read) == 1
