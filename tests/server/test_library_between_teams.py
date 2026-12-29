"""What one team remembers reaches the model of the user's next team."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import yaml
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from akgentic.infra.server.app import create_app
from akgentic.infra.server.settings import CommunitySettings
from akgentic.infra.wiring import wire_community
from tests.integration._helpers import create_team, poll_until, seed_integration_catalog

NOTE = "Prefers short answers"
SAVE = "Please save my preference"
QUESTION = "What do you know about me?"


def _seed_team_with_memory(catalog_root: Path) -> None:
    """The integration team, whose manager has a ``MemoryTool``."""
    seed_integration_catalog(catalog_root)
    namespace = catalog_root / "test-team"
    team_file = namespace / "team" / "team.yaml"
    team = yaml.safe_load(team_file.read_text())
    team["payload"]["members"][0]["card"]["config"]["tools"] = [{"__ref__": "memory"}]
    team_file.write_text(yaml.safe_dump(team))
    tool = {
        "id": "memory",
        "kind": "tool",
        "namespace": "test-team",
        "model_type": "akgentic.tool.memory.MemoryTool",
        "description": "Memories",
        "payload": {},
    }
    (namespace / "tool").mkdir()
    (namespace / "tool" / "memory.yaml").write_text(yaml.safe_dump(tool))


def test_a_second_team_reads_what_the_first_one_remembered(tmp_path: Path) -> None:
    settings = CommunitySettings(
        workspaces_root=tmp_path / "workspaces",
        event_store_path=tmp_path / "event_store",
        catalog_path=tmp_path / "catalog",
        library_path=tmp_path / "library",
    )
    _seed_team_with_memory(settings.catalog_path)
    received: list[str] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(str(messages))
        if SAVE in received[-1] and NOTE not in received[-1]:
            return ModelResponse(parts=[ToolCallPart("remember", {"text": NOTE})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"messages": []})])

    def send(client: TestClient, content: str) -> None:
        team_id = create_team(client)
        response = client.post(f"/teams/{team_id}/message", json={"content": content})
        assert response.status_code == 204

    with patch("akgentic.llm.agent.create_model", return_value=FunctionModel(answer)):
        services = wire_community(settings)
        try:
            client = TestClient(create_app(services, settings))
            library = YamlLibraryStore(settings.library_path)
            send(client, SAVE)
            poll_until(lambda: bool(library.find_memories(owners=["anonymous"])), timeout=30)
            send(client, QUESTION)
            poll_until(lambda: any(QUESTION in call for call in received), timeout=30)
        finally:
            services.actor_system.shutdown()

    assert NOTE in next(call for call in received if QUESTION in call)
