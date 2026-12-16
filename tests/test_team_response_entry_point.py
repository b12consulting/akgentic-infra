"""``TeamResponse.entry_point``, held against BOTH producers and the served API.

``TeamResponse`` is produced twice — once in ``server/routes/teams.py`` and once
in ``worker/routes/teams.py`` — by two ``_process_to_response`` functions that
import nothing from each other. A field filled on one side only reports ``null``
for every team the other side serves, so each producer spec runs against both.

The entry point is the user's own seat: the client tells it apart from every
other human proxy by name, so the specs use names a hard-coded ``"@Human"``
cannot satisfy, and a second human-role proxy that shares the seat's role.
See issue #533.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from akgentic.team.models import AgentCardRef, AgentRef, Process, TeamStatus
from fastapi.testclient import TestClient

from akgentic.infra.server.models import TeamResponse
from akgentic.infra.server.routes.teams import _process_to_response as server_to_response
from akgentic.infra.worker.routes.teams import _process_to_response as worker_to_response

_PRODUCERS = pytest.mark.parametrize(
    "to_response",
    [server_to_response, worker_to_response],
    ids=["server", "worker"],
)


def _process(*, entry_point: AgentRef, supervisors: list[AgentRef] | None = None) -> Process:
    """A minimal persisted ``Process``; one ``AgentCardRef`` per distinct role it names."""
    refs = [entry_point, *(supervisors or [])]
    roles = list(dict.fromkeys(ref.role for ref in refs))
    now = datetime.now(UTC)
    return Process(
        team_id=uuid.uuid4(),
        status=TeamStatus.RUNNING,
        user_id="user-1",
        created_at=now,
        updated_at=now,
        entry_point=entry_point,
        supervisors=supervisors or [],
        agent_cards=[AgentCardRef(role=role, card_hash="0" * 64) for role in roles],
        team_name="Case Triage",
    )


class TestProducersFillTheEntryPoint:
    """AC3 / AC4 / AC5: both producers carry ``process.entry_point`` onto the wire."""

    @_PRODUCERS
    def test_a_non_default_entry_point_reaches_the_wire(
        self, to_response: Callable[[Process], TeamResponse]
    ) -> None:
        process = _process(entry_point=AgentRef(name="@Client", role="Client"))

        entry_point = to_response(process).entry_point

        assert entry_point is not None
        assert entry_point.name == "@Client"
        assert entry_point.role == "Client"

    @_PRODUCERS
    def test_the_seat_is_named_apart_from_a_same_role_supervisor(
        self, to_response: Callable[[Process], TeamResponse]
    ) -> None:
        process = _process(
            entry_point=AgentRef(name="@Human", role="Human"),
            supervisors=[AgentRef(name="@Support", role="Human")],
        )

        entry_point = to_response(process).entry_point

        assert entry_point is not None
        assert entry_point.name == "@Human"

    @_PRODUCERS
    def test_the_json_entry_point_is_a_plain_name_and_role(
        self, to_response: Callable[[Process], TeamResponse]
    ) -> None:
        process = _process(entry_point=AgentRef(name="@Client", role="Client"))

        dumped = to_response(process).model_dump(mode="json")

        assert dumped["entry_point"] == {"name": "@Client", "role": "Client"}


class TestServedApiCarriesTheEntryPoint:
    """AC6 / AC7: the community app's OpenAPI document and team routes."""

    def test_openapi_lists_entry_point_last_with_a_name_and_role_schema(
        self, client: TestClient
    ) -> None:
        schemas = client.get("/openapi.json").json()["components"]["schemas"]

        assert list(schemas["TeamResponse"]["properties"])[-1] == "entry_point"
        assert set(schemas["EntryPointResponse"]["properties"]) == {"name", "role"}
        # Both are required: a client may read name and role without a null check.
        assert set(schemas["EntryPointResponse"]["required"]) == {"name", "role"}

    def test_create_and_get_return_the_seeded_entry_point(self, client: TestClient) -> None:
        expected = {"name": "@Human", "role": "Human"}

        created = client.post("/teams", json={"catalog_namespace": "test-team"})
        assert created.status_code == 201
        assert created.json()["entry_point"] == expected

        fetched = client.get(f"/teams/{created.json()['team_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["entry_point"] == expected
