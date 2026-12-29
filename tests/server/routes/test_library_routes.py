"""The ``/library`` routes over HTTP, on a YAML store."""

from __future__ import annotations

import inspect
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
    SkillSummary,
    get_library_store,
)
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection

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
    assert len(routes) == 10
    assert not any(inspect.iscoroutinefunction(route.endpoint) for route in routes)
