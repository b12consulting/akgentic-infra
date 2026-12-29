"""The command and the separate steps create the same schema, on a real Postgres.

The databases live in a container started here, never on a server that already runs.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator

import docker
import psycopg
import pytest
from docker.errors import DockerException
from testcontainers.postgres import PostgresContainer

_COMMAND = ("-m", "akgentic.infra.scripts.init_db")
_CHANNELS = """
import os
from akgentic.infra.adapters.shared.postgres_channel_registry import init_db
init_db(os.environ["DB_CONN_STRING_PERSISTENCE"])
"""
_FIRST_THREE = (
    ("-m", "akgentic.team.scripts.init_db"),
    ("-m", "akgentic.catalog.scripts.init_db"),
    ("-c", _CHANNELS),
)
_TOOL = ("-m", "akgentic.tool.scripts.init_db")

_SCHEMA_QUERIES = (
    "SELECT table_name, column_name, udt_name, is_nullable, column_default "
    "FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, 2",
    "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1",
    "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
    "WHERE connamespace = 'public'::regnamespace ORDER BY 1, 2",
)


@pytest.fixture(scope="module")
def docker_daemon() -> None:
    """Skip without a Docker daemon, except in CI, where that is an error."""
    try:
        docker.from_env().ping()
    except DockerException as error:
        if "CI" in os.environ:
            raise
        pytest.skip(f"No Docker daemon to start a database in: {error}")


@pytest.fixture(scope="module")
def server(docker_daemon: None) -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine", driver=None) as container:
        yield container.get_connection_url()


def _create_database(server: str, name: str) -> str:
    with psycopg.connect(server, autocommit=True) as connection:
        connection.execute(f"CREATE DATABASE {name}")
    return f"{server.rsplit('/', 1)[0]}/{name}"


def _run(dsn: str, *steps: tuple[str, str]) -> None:
    """Run each step in its own process. A failing one raises."""
    env = {**os.environ, "DB_CONN_STRING_PERSISTENCE": dsn}
    for step in steps:
        subprocess.run([sys.executable, *step], env=env, check=True, timeout=180)


def _schema(dsn: str) -> list[list[tuple[object, ...]]]:
    with psycopg.connect(dsn) as connection:
        return [connection.execute(query).fetchall() for query in _SCHEMA_QUERIES]


@pytest.fixture(scope="module")
def expected(server: str) -> list[list[tuple[object, ...]]]:
    """The schema that the four separate steps create."""
    dsn = _create_database(server, "separate")
    _run(dsn, *_FIRST_THREE, _TOOL)
    return _schema(dsn)


@pytest.mark.parametrize(
    ("name", "before"), [("empty", ()), ("existing", _FIRST_THREE)], ids=["empty", "existing"]
)
def test_the_command_creates_the_schema_of_the_separate_steps(
    server: str,
    expected: list[list[tuple[object, ...]]],
    name: str,
    before: tuple[tuple[str, str], ...],
) -> None:
    dsn = _create_database(server, name)
    _run(dsn, *before, _COMMAND)
    assert _schema(dsn) == expected
    _run(dsn, _COMMAND)
    assert _schema(dsn) == expected
