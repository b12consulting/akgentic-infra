"""Durable-store builders — one per database backend, plus the community selection.

Two layers live here.

- ``mongo_stores`` and ``postgres_stores`` define what a database backend means:
  which team ``EventStore``, which catalog ``EntryRepository``, which catalog
  collection, which ``ChannelRegistry``, which ``LibraryStore``, and the delete
  mode reaching the event store. Each takes a connection the caller owns (a Mongo ``Database`` or a
  Postgres DSN), so any tier can use them while keeping its own connection,
  client tuning, index stance and closing.
- ``build_stores`` resolves ``CommunitySettings`` to those builders.
  ``persistence_backend`` picks the backend for all four stores at once — a
  deployment with teams in a database and the catalog or the channel bindings
  in YAML (or the reverse) is not a configuration this module offers.

The ``yaml`` default imports nothing new, so a community install without an
extra behaves exactly as before. The database builders import their stores
lazily, and ``build_stores`` turns a missing extra into one clear error at wire
time, rather than an ``ImportError`` from deep inside the first request.

Neither database builder creates tables. Postgres schema creation is a
deployment step, kept out of the constructors: ``akgentic.infra.scripts.init_db``
creates the tables of every package. Mongo needs none: ``MongoEventStore`` (the
``teams`` indexes unless ``auto_create_indexes`` turns them off) and
``MongoLibraryStore`` provision their indexes at construction, and
``MongoEntryRepository`` and ``MongoChannelRegistry`` on their first operation.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import SecretStr

from akgentic.catalog import YamlEntryRepository
from akgentic.catalog.repositories.base import EntryRepository
from akgentic.infra.adapters.community.yaml_channel_registry import YamlChannelRegistry
from akgentic.infra.protocols.channels import ChannelRegistry
from akgentic.infra.server.settings import CommunitySettings, PersistenceBackend
from akgentic.team.models import DeleteMode
from akgentic.team.ports import EventStore
from akgentic.team.repositories.yaml import YamlEventStore
from akgentic.tool.library import LibraryStore
from akgentic.tool.library.backends.yaml import YamlLibraryStore

if TYPE_CHECKING:
    from pymongo.database import Database

logger = logging.getLogger(__name__)

#: Modules each database backend needs at runtime. ``psycopg_pool`` is on the
#: Postgres list because Nagra imports it only when the first ``Transaction``
#: opens — a missing pool would otherwise pass wiring and fail on the first request.
_BACKEND_MODULES: dict[PersistenceBackend, tuple[str, ...]] = {
    PersistenceBackend.MONGO: ("pymongo",),
    PersistenceBackend.POSTGRES: ("nagra", "psycopg", "psycopg_pool"),
}

#: The catalog collection — the one department uses.
CATALOG_COLLECTION = "catalog_entries"

__all__ = [
    "CATALOG_COLLECTION",
    "PersistenceBackendUnavailableError",
    "PersistenceStores",
    "build_stores",
    "mongo_stores",
    "postgres_stores",
]


class PersistenceBackendUnavailableError(RuntimeError):
    """The selected persistence backend's dependencies are not installed."""


class PersistenceStores(NamedTuple):
    """The four durable stores a tier wires.

    The team event store, the catalog repository, the channel registry that
    binds chats to those teams, and the library of memories and skills. Read it
    by attribute, never by unpacking: a positional unpacking breaks silently in
    meaning whenever a store is added.
    """

    event_store: EventStore
    catalog_repository: EntryRepository
    channel_registry: ChannelRegistry
    library_store: LibraryStore


def mongo_stores(
    # ``Any``: a BSON document has no static shape at the driver boundary.
    db: Database[Any],
    *,
    delete_mode: DeleteMode,
    auto_create_indexes: bool | None = None,
) -> PersistenceStores:
    """The four Mongo stores in ``db``, over the caller's client.

    Creates, closes and configures no client. ``MongoEventStore`` always creates
    its ``events`` / ``agent_states`` / ``agent_cards`` indexes at construction,
    and ``MongoLibraryStore`` all of its own; ``MongoEntryRepository`` and
    ``MongoChannelRegistry`` touch nothing until their first operation.

    Args:
        db: The database all four stores live in.
        delete_mode: How the event store deletes a team (soft retire or purge).
        auto_create_indexes: Passed straight to ``MongoEventStore``, where it
            gates the ``teams`` collection's indexes only; ``None`` defers to
            its ``MONGO_TEAM_AUTO_INDEX`` default.

    Returns:
        ``MongoEventStore`` on ``db``, ``MongoEntryRepository`` on
        ``db[CATALOG_COLLECTION]``, ``MongoChannelRegistry`` on
        ``db["channel_users"]`` and ``MongoLibraryStore`` on the ``library_*``
        collections.
    """
    from akgentic.catalog.repositories.mongo import MongoEntryRepository
    from akgentic.infra.adapters.shared.mongo_channel_registry import MongoChannelRegistry
    from akgentic.team.repositories.mongo import MongoEventStore
    from akgentic.tool.library.backends.mongo import MongoLibraryStore

    return PersistenceStores(
        MongoEventStore(db, auto_create_indexes=auto_create_indexes, delete_mode=delete_mode),
        MongoEntryRepository(db[CATALOG_COLLECTION]),
        MongoChannelRegistry(db),
        MongoLibraryStore(db),
    )


def postgres_stores(dsn: str, *, delete_mode: DeleteMode) -> PersistenceStores:
    """The four Nagra stores against ``dsn``. Opens no connection, creates no table.

    The tables come from ``akgentic.infra.scripts.init_db``, a deployment step;
    until it has run, every operation fails with ``relation ... does not exist``.

    Args:
        dsn: A ``postgresql://`` connection string.
        delete_mode: How the event store deletes a team (soft retire or purge).

    Returns:
        ``NagraEventStore``, ``PostgresEntryRepository``,
        ``PostgresChannelRegistry`` (table ``channel_users``) and
        ``PostgresLibraryStore`` (tables ``library_*``), all on ``dsn``.
    """
    from akgentic.catalog.repositories.postgres import PostgresEntryRepository
    from akgentic.infra.adapters.shared.postgres_channel_registry import (
        PostgresChannelRegistry,
    )
    from akgentic.team.repositories.postgres import NagraEventStore
    from akgentic.tool.library.backends.postgres import PostgresLibraryStore

    return PersistenceStores(
        NagraEventStore(dsn, delete_mode=delete_mode),
        PostgresEntryRepository(dsn),
        PostgresChannelRegistry(dsn),
        PostgresLibraryStore(dsn),
    )


def build_stores(
    settings: CommunitySettings,
    *,
    event_store: EventStore | None = None,
    catalog_repository: EntryRepository | None = None,
    channel_registry: ChannelRegistry | None = None,
    library_store: LibraryStore | None = None,
) -> PersistenceStores:
    """Build the stores the settings select, keeping any the caller injected.

    An injected store wins over the setting for that store only, even when it
    is falsy. With all four injected nothing is built or imported. Otherwise
    the backend builds its full set and each injected store replaces its
    counterpart; on Mongo that means an unused store's idempotent index
    builds still run. On Mongo, the four stores share one client.

    Args:
        settings: Community settings carrying ``persistence_backend`` and the
            backend's location.
        event_store: A team event store to use instead of building one.
        catalog_repository: A catalog repository to use instead of building one.
        channel_registry: A channel registry to use instead of building one.
        library_store: A library store to use instead of building one.

    Returns:
        The event store, the catalog repository, the channel registry and the
        library store.

    Raises:
        PersistenceBackendUnavailableError: A database backend is selected, a
            store must be built, and the backend's extra is not installed.
    """
    if (
        event_store is not None
        and catalog_repository is not None
        and channel_registry is not None
        and library_store is not None
    ):
        return PersistenceStores(event_store, catalog_repository, channel_registry, library_store)
    backend = settings.persistence_backend
    _require_backend_modules(backend)
    logger.info("Community persistence backend: %s", backend)
    built = _BACKENDS[backend](settings)
    return PersistenceStores(
        event_store if event_store is not None else built.event_store,
        catalog_repository if catalog_repository is not None else built.catalog_repository,
        channel_registry if channel_registry is not None else built.channel_registry,
        library_store if library_store is not None else built.library_store,
    )


def _yaml_from_settings(settings: CommunitySettings) -> PersistenceStores:
    """The four YAML stores, each at its own path."""
    return PersistenceStores(
        YamlEventStore(data_dir=settings.event_store_path, delete_mode=settings.team_delete_mode),
        YamlEntryRepository(root=settings.catalog_path),
        YamlChannelRegistry(registry_path=settings.channel_registry_path),
        YamlLibraryStore(settings.library_path),
    )


def _mongo_from_settings(settings: CommunitySettings) -> PersistenceStores:
    """The four stores in ``mongodb_database_name``, over one client."""
    from pymongo import MongoClient

    # ``Any``: a BSON document has no static shape at the driver boundary.
    client: MongoClient[Any] = MongoClient(_secret(settings.mongodb_uri, "mongodb_uri"))
    return mongo_stores(
        client[settings.mongodb_database_name], delete_mode=settings.team_delete_mode
    )


def _postgres_from_settings(settings: CommunitySettings) -> PersistenceStores:
    """The four Nagra stores against ``postgres_dsn``."""
    return postgres_stores(
        _secret(settings.postgres_dsn, "postgres_dsn"), delete_mode=settings.team_delete_mode
    )


_BACKENDS: dict[PersistenceBackend, Callable[[CommunitySettings], PersistenceStores]] = {
    PersistenceBackend.YAML: _yaml_from_settings,
    PersistenceBackend.MONGO: _mongo_from_settings,
    PersistenceBackend.POSTGRES: _postgres_from_settings,
}


def _require_backend_modules(backend: PersistenceBackend) -> None:
    """Fail at wire time, naming the extra, when a backend dependency is missing."""
    missing: list[str] = []
    for name in _BACKEND_MODULES.get(backend, ()):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise PersistenceBackendUnavailableError(
            f"persistence_backend is '{backend}' but {', '.join(missing)} "
            f"{'is' if len(missing) == 1 else 'are'} not installed. "
            f'Install with: pip install "akgentic-infra[{backend}]"'
        )


def _secret(value: SecretStr | None, field: str) -> str:
    """The connection string, unwrapped. ``CommunitySettings`` guarantees it is set."""
    if value is None:  # pragma: no cover — the settings model validator forbids it
        raise ValueError(f"{field} is required for this persistence backend")
    return value.get_secret_value()
