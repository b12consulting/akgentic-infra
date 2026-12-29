"""A request may only name the classes the policy allows, on the server and on the worker.

A refused path must never be imported. The tests name a real module, written to a
temporary folder, and look for it in ``sys.modules`` afterwards.
"""

from __future__ import annotations

import base64
import logging
import sys
import types
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from akgentic.agent import AgentMessage
from akgentic.catalog import register_classes, set_allowed_prefixes
from akgentic.core.messages.message import Message, UserMessage
from akgentic.core.messages.orchestrator import (
    ClosedNotification,
    EventMessage,
    NotificationMessage,
)
from akgentic.team.models import Process, TeamCard
from akgentic.tool.search import SearchTool
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from akgentic.infra.errors import MetadataValidationError
from akgentic.infra.protocols.channels import ChannelMessage
from akgentic.infra.server.services._metadata_payload import validate_metadata
from akgentic.infra.server.services.team_service import TeamService
from akgentic.infra.worker.routes.teams import WorkerCreateTeamRequest
from akgentic.infra.worker.routes.teams import router as worker_router
from akgentic.infra.worker.state_keys import SERVICES
from tests.fixtures.team_metadata import AcmeCaseMetadata

_OUTSIDE_MODULE = "_akgentic_outside_the_policy"
_OUTSIDE = f"{_OUTSIDE_MODULE}.Thing"
_CUSTOMER_MODULE = "acme.core.messages"
_EVENT_MESSAGE = "akgentic.core.messages.orchestrator.EventMessage"
_CLOSED = "akgentic.core.messages.orchestrator.ClosedNotification"
_USER_MESSAGE = "akgentic.core.messages.message.UserMessage"


class AcmeMessage(Message):
    """A message class a deployment defines."""

    note: str = ""


@dataclass(frozen=True)
class AcmeEvent:
    """An event class a deployment defines."""

    note: str = ""


@pytest.fixture
def acme(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the deployment's classes where a deployment has them: in a module of its own."""
    module = types.ModuleType(_CUSTOMER_MODULE)
    for cls in (AcmeMessage, AcmeEvent):
        monkeypatch.setattr(cls, "__module__", _CUSTOMER_MODULE)
        monkeypatch.setattr(module, cls.__name__, cls, raising=False)
    monkeypatch.setitem(sys.modules, _CUSTOMER_MODULE, module)


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """An importable class outside the policy, in a module nothing has imported."""
    (tmp_path / f"{_OUTSIDE_MODULE}.py").write_text("class Thing:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, _OUTSIDE_MODULE, raising=False)
    return _OUTSIDE


class Route(NamedTuple):
    """One of the eight message routes, with what it hands to the team."""

    post: Callable[[dict[str, Any]], Any]
    delivered: Callable[[], list[Any]]
    team_id: str
    name: str
    message_types: list[type[Message]]
    """What the team declares; a test may add to it."""
    accepted: Message
    """A message the route takes: one the team declares, or a notification."""


_PATHS = {
    "message": "message",
    "message-to": "message/@Manager",
    "message-from-to": "message/from/@Human/to/@Manager",
    "notification": "notification",
}
_SERVICE_METHODS = {
    "message": "send_message",
    "message-to": "send_message_to",
    "message-from-to": "send_message_from_to",
    "notification": "emit_message",
}
_HANDLE_METHODS = {
    "message": "send",
    "message-to": "send_to",
    "message-from-to": "send_from_to",
    "notification": "emitMessage",
}


@pytest.fixture(params=[f"{tier}:{name}" for tier in ("server", "worker") for name in _PATHS])
def route(request: pytest.FixtureRequest) -> Iterator[Route]:
    """Each message route of each tier, stopped just before the team."""
    yield from _open(request)


@pytest.fixture(params=["server:notification", "worker:notification"])
def notification(request: pytest.FixtureRequest) -> Iterator[Route]:
    """``/notification`` on each tier, stopped just before the team."""
    yield from _open(request)


def _open(request: pytest.FixtureRequest) -> Iterator[Route]:
    tier, name = request.param.split(":")
    message_types: list[type[Message]] = [AgentMessage, UserMessage]
    if tier == "server":
        client: TestClient = request.getfixturevalue("client")
        created = client.post("/teams/", json={"catalog_namespace": "test-team"})
        team_id = created.json()["team_id"]
        get_team = TeamService.get_team

        def declaring(self: TeamService, team: uuid.UUID) -> Process | None:
            process = get_team(self, team)
            return process and process.model_copy(update={"message_types": message_types})

        with (
            patch.object(TeamService, "get_team", declaring),
            patch.object(TeamService, _SERVICE_METHODS[name]) as spy,
        ):
            yield _route(client, team_id, name, spy, message_types)
        return
    handle = MagicMock()
    app = FastAPI()
    app.include_router(worker_router)
    team = SimpleNamespace(message_types=message_types)
    services = SimpleNamespace(
        runtime_cache=SimpleNamespace(get=lambda _team_id: handle),
        worker_handle=SimpleNamespace(get_team=lambda _team_id: team),
    )
    SERVICES.set(app, services)  # type: ignore[arg-type]
    spy = getattr(handle, _HANDLE_METHODS[name])
    yield _route(TestClient(app), str(uuid.uuid4()), name, spy, message_types)


def _route(
    client: TestClient, team_id: str, name: str, spy: MagicMock, message_types: list[type[Message]]
) -> Route:
    return Route(
        post=lambda raw: client.post(f"/teams/{team_id}/{_PATHS[name]}", json={"message": raw}),
        delivered=lambda: [call.args[-1] for call in spy.call_args_list],
        team_id=team_id,
        name=name,
        message_types=message_types,
        accepted=(NotificationMessage if name == "notification" else UserMessage)(content="hello"),
    )


# --- The message routes --------------------------------------------------------------


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda bad: {"__model__": bad}, id="outer"),
        pytest.param(
            lambda bad: {"__model__": _EVENT_MESSAGE, "event": {"__model__": bad}}, id="event"
        ),
        pytest.param(
            lambda bad: {"__model__": _EVENT_MESSAGE, "event": [1, {"__model__": bad}]}, id="list"
        ),
        pytest.param(
            lambda bad: {"__model__": _EVENT_MESSAGE, "event": {"__type__": bad}}, id="type"
        ),
        pytest.param(
            lambda bad: {"__model__": _EVENT_MESSAGE, "event": {"agent_class": bad}},
            id="agent-class",
        ),
        pytest.param(
            lambda bad: {"__model__": _EVENT_MESSAGE, "event": {"__ref__": 1, "__model__": bad}},
            id="beside-a-ref",
        ),
        pytest.param(lambda bad: {"__type__": bad}, id="outer-type"),
    ],
)
def test_a_path_outside_the_policy_is_refused_before_its_import(
    route: Route, outside: str, wrap: Callable[[str], dict[str, Any]]
) -> None:
    response = route.post(wrap(outside))

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid message payload"}
    assert route.delivered() == []
    assert _OUTSIDE_MODULE not in sys.modules


@pytest.mark.parametrize(
    "path",
    [
        "akgentic.core.BaseConfig",
        "akgentic.core.messages.message.uuid",
        "akgentic.core.messages.message.ResultMessage",
        "akgentic.core.messages.orchestrator.StopMessage",
        "akgentic.core.messages.orchestrator.ErrorMessage",
    ],
)
def test_a_class_the_route_does_not_take_is_never_built(route: Route, path: str) -> None:
    """Under the policy, some even a ``Message``, the last a kind of notification."""
    with patch(
        "akgentic.infra.server.routes._message_payload.deserialize_object"
    ) as deserialize_object:
        response = route.post({"__model__": path})

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid message payload"}
    deserialize_object.assert_not_called()


@pytest.mark.parametrize(
    "other_tag",
    [
        {"__type__": _USER_MESSAGE},
        {"__bytes__": "aGVsbG8="},
        {
            "__actor_address__": True,
            "agent_id": str(uuid.uuid4()),
            "name": "a",
            "role": "a",
            "team_id": str(uuid.uuid4()),
            "squad_id": str(uuid.uuid4()),
            "is_user_proxy": False,
        },
    ],
    ids=["type", "bytes", "address"],
)
def test_a_second_tag_does_not_turn_a_message_into_something_else(
    route: Route, other_tag: dict[str, Any]
) -> None:
    """The deserializer reads these tags before ``__model__``."""
    response = route.post(route.accepted.model_dump(mode="json") | other_tag)

    assert response.status_code == 400
    assert route.delivered() == []


def test_an_untagged_payload_is_not_a_message(route: Route) -> None:
    response = route.post({"hello": "world"})

    assert response.status_code == 400


def test_the_frontend_dismissal_is_a_notification_only(route: Route) -> None:
    """The exact payload of ``emitClosedNotification`` in the frontend."""
    dismissed = uuid.uuid4()
    response = route.post(
        {
            "__model__": _EVENT_MESSAGE,
            "event": {"__model__": _CLOSED, "message_id": str(dismissed)},
        }
    )

    if route.name != "notification":
        assert response.status_code == 400
        return
    assert response.status_code == 204
    [message] = route.delivered()
    assert type(message) is EventMessage
    assert message.event == ClosedNotification(message_id=dismissed)


def test_a_typed_message_arrives_as_its_exact_class(route: Route) -> None:
    sent = route.accepted

    assert route.post(sent.model_dump(mode="json")).status_code == 204

    [message] = route.delivered()
    assert type(message) is type(sent)
    assert message == sent


def test_the_generated_description_reaches_the_worker(route: Route) -> None:
    """The server's own ``NotificationMessage`` crosses ``/notification`` on the remote tiers."""
    sent = NotificationMessage(content_type="text/plain", content="a team")

    response = route.post(sent.model_dump(mode="json"))

    assert response.status_code == (204 if route.name == "notification" else 400)


@pytest.mark.usefixtures("acme")
def test_a_deployment_message_must_be_registered_and_declared(route: Route) -> None:
    """Declared by the team to reach an agent; ``/notification`` asks for the registration only."""
    raw = AcmeMessage(note="n").model_dump(mode="json")

    route.message_types.append(AcmeMessage)
    assert route.post(raw).status_code == 400
    register_classes(AcmeMessage)
    route.message_types.remove(AcmeMessage)
    assert route.post(raw).status_code == (204 if route.name == "notification" else 400)
    route.message_types.append(AcmeMessage)
    assert route.post(raw).status_code == 204
    assert {type(message) for message in route.delivered()} == {AcmeMessage}


# --- What /notification publishes ----------------------------------------------------


def _event(event: object) -> dict[str, Any]:
    return {"__model__": _EVENT_MESSAGE, "event": event}


def test_what_the_team_processes_is_not_a_notification(notification: Route) -> None:
    """``UserMessage`` is in the team's ``message_types``: an agent reads it, on ``/message``."""
    response = notification.post(UserMessage(content="hello").model_dump(mode="json"))

    assert response.status_code == 400
    assert notification.delivered() == []


@pytest.mark.parametrize(
    "event",
    [
        {"__model__": "akgentic.core.messages.orchestrator.TeamStoppingEvent"},
        {"__model__": _USER_MESSAGE, "content": "hi"},
        {"__model__": _CLOSED, "message_id": "not-an-id"},
        [{"__model__": _CLOSED, "message_id": str(uuid.uuid4())}],
        {"plain": "dict"},
        "text",
        None,
    ],
    ids=["framework-event", "message", "malformed-dismissal", "list", "dict", "text", "none"],
)
def test_an_event_that_is_not_a_dismissal_is_not_published(notification: Route, event: Any) -> None:
    """``EventMessage.event`` is typed ``Any``: the route says what it may carry."""
    assert notification.post(_event(event)).status_code == 400
    assert notification.delivered() == []


@pytest.mark.usefixtures("acme")
def test_a_deployment_event_must_be_registered(notification: Route) -> None:
    raw = _event({"__model__": f"{_CUSTOMER_MODULE}.AcmeEvent", "note": "n"})

    assert notification.post(raw).status_code == 400
    register_classes(AcmeEvent)
    assert notification.post(raw).status_code == 204
    [message] = notification.delivered()
    assert type(message) is EventMessage
    assert message.event == AcmeEvent(note="n")


def test_a_refused_event_is_logged_by_its_class_only(
    notification: Route, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, "akgentic.infra.server.routes._message_payload"):
        notification.post(_event({"__model__": _USER_MESSAGE, "content": "confidential"}))

    [record] = [r for r in caplog.records if r.name.endswith("_message_payload")]
    text = record.getMessage()
    assert notification.team_id in text
    assert _USER_MESSAGE in text
    assert "confidential" not in text


def test_the_refusal_is_logged_without_the_payload(
    route: Route, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, "akgentic.infra.server.routes._message_payload"):
        route.post({"__model__": "evil.mod\nFORGED LINE.Thing", "content": "confidential"})

    [record] = [r for r in caplog.records if r.name.endswith("_message_payload")]
    text = record.getMessage()
    assert record.levelno == logging.WARNING
    assert route.team_id in text
    assert "evil.mod" in text
    assert "\n" not in text
    assert "confidential" not in text


# --- The worker's team creation ------------------------------------------------------


def _card(**config: Any) -> dict[str, Any]:
    """A ``TeamCard`` as the server sends it: dumped, with its tags."""
    member = {
        "description": "",
        "skills": [],
        "agent_class": "akgentic.core.agent.Akgent",
        "config": {"name": "@Human", "role": "Human"},
    }
    card = TeamCard.model_validate(
        {
            "name": "t",
            "description": "",
            "entry_point": {"card": member, "headcount": 1, "members": []},
            "members": [],
            "message_types": [{"__type__": _USER_MESSAGE}],
            "agent_profiles": [],
        }
    )
    return card.model_dump(mode="json") | config


def _post_team(card: dict[str, Any]) -> tuple[Any, MagicMock]:
    services = MagicMock()
    app = FastAPI()
    app.include_router(worker_router)
    SERVICES.set(app, services)
    response = TestClient(app).post("/teams", json={"team_card": card, "user_id": "u"})
    return response, services.team_manager.create_team


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda bad: {"metadata_type": {"__type__": bad}}, id="type"),
        pytest.param(lambda bad: {"members": [{"__model__": bad}]}, id="model"),
        pytest.param(lambda bad: {"agent_profiles": [{"agent_class": bad}]}, id="agent-class"),
        pytest.param(lambda bad: {"unknown": {"__type__": bad}}, id="undeclared"),
    ],
)
def test_the_worker_refuses_a_card_before_parsing_it(
    outside: str, bad: Callable[[str], dict[str, Any]]
) -> None:
    response, create_team = _post_team(_card() | bad(outside))

    assert response.status_code == 422
    assert "outside allowlist" in response.text
    create_team.assert_not_called()
    assert _OUTSIDE_MODULE not in sys.modules


def test_the_worker_refuses_an_encoded_class_path(outside: str) -> None:
    encoded = {"__bytes__": base64.b64encode(outside.encode()).decode()}
    response, create_team = _post_team(_card() | {"unknown": {"message_class": encoded}})

    assert response.status_code == 422
    assert "must be text, not bytes" in response.text
    create_team.assert_not_called()


def test_the_worker_accepts_the_card_the_server_dumps() -> None:
    """Tools and nested configuration included, and the round trip loses nothing."""
    raw = _card()
    tool = SearchTool().model_dump(mode="json")
    raw["agent_profiles"] = [
        {
            "description": "",
            "skills": [],
            "agent_class": "akgentic.agent.BaseAgent",
            "config": {
                "__model__": "akgentic.agent.AgentConfig",
                "name": "@Expert",
                "role": "Expert",
                "tools": [tool],
            },
        }
    ]
    card = TeamCard.model_validate(raw)

    body = WorkerCreateTeamRequest(team_card=card, user_id="u")
    received = WorkerCreateTeamRequest.model_validate_json(body.model_dump_json())

    assert received.team_card.model_dump() == card.model_dump()
    [tool_card] = received.team_card.agent_profiles[0].config.tools  # type: ignore[attr-defined]
    assert type(tool_card) is SearchTool


def test_a_built_card_is_not_checked_again() -> None:
    """The server builds the request from a card that already holds its classes."""
    card = TeamCard.model_validate(_card())

    assert WorkerCreateTeamRequest(team_card=card, user_id="u").team_card is card


def test_the_worker_reads_the_policy_from_the_environment(
    outside: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker never runs ``create_app``: the variable is its only source."""
    raw = {"team_card": _card() | {"unknown": {"__type__": outside}}, "user_id": "u"}
    monkeypatch.setenv("AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES", _OUTSIDE_MODULE)
    WorkerCreateTeamRequest.model_validate(raw)

    set_allowed_prefixes(None)
    with pytest.raises(ValidationError, match="outside allowlist"):
        WorkerCreateTeamRequest.model_validate(raw)


# --- Business metadata, which may name no class at all -------------------------------


@pytest.mark.parametrize("tag", ["__model__", "__type__"])
@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda bad: bad, id="direct"),
        pytest.param(lambda bad: {"x": [bad]}, id="nested"),
    ],
)
def test_team_metadata_cannot_name_a_class(
    outside: str, tag: str, wrap: Callable[[object], object]
) -> None:
    """Both the server and the worker validate through this one function."""
    raw = {"tenant": "acme", "case": "C-1", "undeclared": wrap({tag: outside})}

    with pytest.raises(MetadataValidationError, match=tag):
        validate_metadata(AcmeCaseMetadata, raw)
    assert _OUTSIDE_MODULE not in sys.modules


@pytest.mark.parametrize("tag", ["__model__", "__type__"])
@pytest.mark.parametrize("field", ["team_metadata", "binding_metadata"])
def test_a_channel_message_cannot_name_a_class(outside: str, field: str, tag: str) -> None:
    with pytest.raises(ValidationError, match=f"{field} must be plain JSON"):
        ChannelMessage.model_validate(
            {"content": "c", "channel_user_id": "u", field: {"x": [{tag: outside}]}}
        )
    assert _OUTSIDE_MODULE not in sys.modules


def test_a_channel_message_keeps_plain_metadata() -> None:
    message = ChannelMessage(
        content="c", channel_user_id="u", team_metadata={"a": [1, {"b": "c.d"}]}
    )

    assert ChannelMessage.model_validate(message.model_dump(mode="json")) == message
