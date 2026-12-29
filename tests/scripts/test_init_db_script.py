"""Tests for ``python -m akgentic.infra.scripts.init_db``, without a database.

The ``init_db`` of every package is replaced: none of these specs may reach one.
"""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys

import pytest
from akgentic.catalog.repositories.postgres import PostgresCatalogConfig

import akgentic.infra.scripts.init_db as script

_ENV_VAR = "DB_CONN_STRING_PERSISTENCE"
# ``.invalid`` never resolves, in case a replacement below is missing.
DSN = "postgresql://akgentic:s3cret-pw@db.invalid:5432/akgentic"

_MODULES = {
    "akgentic-team": "akgentic.team.repositories.postgres",
    "akgentic-catalog": "akgentic.catalog.repositories.postgres",
    "akgentic-infra": "akgentic.infra.adapters.shared.postgres_channel_registry",
    "akgentic-tool": "akgentic.tool.library.backends.postgres",
}
_PACKAGES = list(_MODULES)


class _Steps:
    """The four replaced functions: what they received, and the error one of them raises."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | PostgresCatalogConfig]] = []
        self.errors: dict[str, Exception] = {}

    def run(self, package: str, target: str | PostgresCatalogConfig) -> None:
        self.calls.append((package, target))
        if package in self.errors:
            raise self.errors[package]


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> _Steps:
    steps = _Steps()
    for package, module in _MODULES.items():
        monkeypatch.setattr(
            importlib.import_module(module),
            "init_db",
            lambda target, package=package: steps.run(package, target),
        )
    monkeypatch.setenv(_ENV_VAR, DSN)
    return steps


@pytest.mark.parametrize("value", [None, "", "postgres://u:s3cret-pw@db.invalid/db"])
def test_an_unusable_variable_returns_2_without_logging_it(
    monkeypatch: pytest.MonkeyPatch,
    steps: _Steps,
    caplog: pytest.LogCaptureFixture,
    value: str | None,
) -> None:
    """Nagra's error for any other scheme echoes the DSN, so the script refuses it first."""
    if value is None:
        monkeypatch.delenv(_ENV_VAR)
    else:
        monkeypatch.setenv(_ENV_VAR, value)
    with caplog.at_level(logging.DEBUG):
        assert script.main() == 2
    assert steps.calls == []
    assert _ENV_VAR in caplog.text
    assert "s3cret-pw" not in caplog.text


def test_every_package_is_called_in_order_and_logged(
    steps: _Steps, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=script.__name__):
        assert script.main() == 0
    assert steps.calls == [
        ("akgentic-team", DSN),
        ("akgentic-catalog", PostgresCatalogConfig(connection_string=DSN)),
        ("akgentic-infra", DSN),
        ("akgentic-tool", DSN),
    ]
    assert [message.split(":")[0] for message in caplog.messages] == _PACKAGES


@pytest.mark.parametrize("package", _PACKAGES)
def test_a_failure_returns_1_names_the_package_and_stops(
    steps: _Steps, caplog: pytest.LogCaptureFixture, package: str
) -> None:
    steps.errors[package] = RuntimeError("connection refused")
    assert script.main() == 1
    assert [called for called, _ in steps.calls] == _PACKAGES[: _PACKAGES.index(package) + 1]
    (error,) = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert error.getMessage().startswith(package)


def test_a_missing_driver_returns_1_and_names_the_extra(
    steps: _Steps, caplog: pytest.LogCaptureFixture
) -> None:
    steps.errors["akgentic-catalog"] = ImportError("No module named 'nagra'")
    assert script.main() == 1
    assert "akgentic-catalog: No module named 'nagra'" in caplog.text
    assert 'pip install "akgentic-infra[postgres]"' in caplog.text


def test_python_dash_m_without_the_variable_exits_2() -> None:
    env = {k: v for k, v in os.environ.items() if k != _ENV_VAR}
    result = subprocess.run(
        [sys.executable, "-m", "akgentic.infra.scripts.init_db"],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert result.returncode == 2, f"stdout={result.stdout!r} stderr={result.stderr!r}"
