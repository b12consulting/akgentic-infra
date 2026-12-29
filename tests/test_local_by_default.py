"""The community server is local by default: its address, its CORS origin, its host names."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from akgentic.infra.server.app import create_app
from akgentic.infra.server.deps import CommunityServices
from akgentic.infra.server.settings import CommunitySettings, ServerSettings
from akgentic.infra.wiring import _warn_when_open, wire_community

_VARIABLES = ("AKGENTIC_HOST", "AKGENTIC_CORS_ORIGINS", "AKGENTIC_ALLOWED_HOSTS")


@pytest.fixture(autouse=True)
def _no_ambient_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the real defaults, not the suite's test-client hosts nor the developer's ``.env``."""
    for name in (*_VARIABLES, "AKGENTIC_AUTH_STRATEGY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def client(community_services: CommunityServices) -> TestClient:
    """The community app on its defaults, called by its own name."""
    return TestClient(
        create_app(community_services, CommunitySettings()), base_url="http://localhost:8000"
    )


def test_the_defaults() -> None:
    settings = CommunitySettings()

    assert settings.host == "127.0.0.1"
    assert settings.cors_origins == ["http://localhost:4200"]
    assert settings.allowed_hosts == ["localhost", "127.0.0.1"]
    assert ServerSettings().allowed_hosts == []


def test_the_environment_overrides_each(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(_VARIABLES, ("0.0.0.0", '["https://a.example"]', '["a.example"]')):
        monkeypatch.setenv(name, value)
    settings = CommunitySettings()

    assert settings.host == "0.0.0.0"
    assert settings.cors_origins == ["https://a.example"]
    assert settings.allowed_hosts == ["a.example"]


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        ("http://localhost:4200", True),
        ("http://localhost:4201", False),
        ("https://evil.example", False),
        ("null", False),
    ],
)
def test_a_preflight_is_allowed_from_the_frontend_only(
    client: TestClient, origin: str, allowed: bool
) -> None:
    response = client.options(
        "/teams/", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )

    assert (response.status_code == 200) is allowed
    assert ("access-control-allow-origin" in response.headers) is allowed


@pytest.mark.parametrize(
    "content_type", [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"]
)
def test_a_body_sent_without_a_preflight_creates_no_team(
    client: TestClient, content_type: str | None
) -> None:
    """A browser lets any page post these without asking; the preflight guards the JSON type only.

    FastAPI refuses them for a JSON body: the form and text types always, the body of no
    type from 0.132 only (``strict_content_type``, on by default).
    """
    body = json.dumps({"catalog_namespace": "test-team"})
    unasked = {} if content_type is None else {"Content-Type": content_type}

    assert client.post("/teams/", content=body, headers=unasked).status_code == 422
    assert client.get("/teams/").json()["teams"] == []
    declared = client.post("/teams/", content=body, headers={"Content-Type": "application/json"})
    assert declared.status_code == 201


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("localhost:8000", 200),
        ("127.0.0.1:8000", 200),
        ("evil.example", 400),
        ("evil.example:8000", 400),
        ("localhost.evil.example", 400),
        ("", 400),
    ],
)
def test_only_the_servers_own_names_are_answered(
    client: TestClient, host: str, status: int
) -> None:
    assert client.get("/readiness", headers={"Host": host}).status_code == status


def test_a_websocket_is_held_to_the_same_names(client: TestClient) -> None:
    """CORS does not cover WebSockets; this does."""
    with (
        pytest.raises(WebSocketDenialResponse) as exc_info,
        client.websocket_connect("/ws/any", headers={"Host": "evil.example"}),
    ):
        pass

    assert exc_info.value.status_code == 400


def test_the_other_tiers_get_no_host_check(community_services: CommunityServices) -> None:
    client = TestClient(create_app(community_services, ServerSettings()))

    assert client.get("/readiness", headers={"Host": "any.example"}).status_code == 200


@pytest.mark.parametrize(
    ("host", "auth_strategy", "warned"),
    [
        ("127.0.0.1", "noauth", False),
        ("127.0.0.2", "noauth", False),
        ("::1", "noauth", False),
        ("localhost", "noauth", False),
        ("0.0.0.0", "noauth", True),
        ("::", "noauth", True),
        ("", "noauth", True),
        ("192.168.1.10", "noauth", True),
        ("my-machine", "noauth", True),
        ("0.0.0.0", "oidc", False),
    ],
)
def test_an_open_server_is_announced(
    caplog: pytest.LogCaptureFixture, host: str, auth_strategy: str, warned: bool
) -> None:
    with caplog.at_level(logging.WARNING, "akgentic.infra.wiring"):
        _warn_when_open(CommunitySettings(host=host, auth_strategy=auth_strategy))

    assert len(caplog.records) == int(warned)


def test_wiring_announces_it(
    seeded_settings: CommunitySettings, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, "akgentic.infra.wiring"):
        services = wire_community(seeded_settings.model_copy(update={"host": "0.0.0.0"}))
    services.actor_system.shutdown()

    assert "no login" in caplog.text
