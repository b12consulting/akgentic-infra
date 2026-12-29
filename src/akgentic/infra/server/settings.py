"""ServerSettings — typed configuration for the akgentic-infra server."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, TypeGuard

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from akgentic.catalog import parse_prefixes

# Deep module path deliberately. ``settings`` is reachable mid-initialisation of
# ``akgentic.infra`` (adapters → community.no_auth → server.auth → server.app →
# server.settings), at which point ``akgentic.infra.adapters`` is in
# ``sys.modules`` but only partially executed. Importing the submodule resolves;
# reading ``ChannelConfig`` off the half-built parent package would not.
from akgentic.infra.adapters.shared.channel_parser_registry import ChannelConfig
from akgentic.team.models import DeleteMode

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

_POSTGRES_SCHEME = "postgresql://"
_MONGODB_SCHEMES = ("mongodb://", "mongodb+srv://")
# The same database-name rule enterprise applies to ``mongodb_database_name``.
_MONGODB_DB_NAME_PATTERN = r'^[^/\\. "$*<>:|?\x00]{1,63}$'


class PersistenceBackend(StrEnum):
    """Storage backend for the community tier's event store and catalog.

    The database values match enterprise's ``persistence_backend``.
    """

    YAML = "yaml"
    MONGO = "mongo"
    POSTGRES = "postgres"


#: The connection-string field each database backend requires.
_CONNECTION_FIELD = {
    PersistenceBackend.MONGO: "mongodb_uri",
    PersistenceBackend.POSTGRES: "postgres_dsn",
}


# The small model the server's team-description generator uses by default:
# an ``akgentic.llm.ModelConfig`` provider id and a model id.
DEFAULT_LLM_PROVIDER = "openai"
DEFAULT_LLM_MODEL = "gpt-6-luna"


def _is_string_sequence(v: object) -> TypeGuard[Sequence[str]]:
    """Report whether ``v`` is a non-string sequence whose items are all strings."""
    return isinstance(v, Sequence) and all(isinstance(item, str) for item in v)


class ServerSettings(BaseSettings):
    """Tier-agnostic server configuration loaded from environment variables.

    Contains only settings common to all deployment tiers.
    All fields can be overridden via environment variables prefixed with ``AKGENTIC_``.

    **Deleting a team has two halves, and each has its own setting.**
    ``team_delete_mode`` (``AKGENTIC_TEAM_DELETE_MODE``) decides what happens to
    the team's record — its ``Process``, events and agent states: ``hard`` purges
    it, ``soft`` retires it (status ``DELETED``, everything kept).
    ``workspace_delete_mode`` (``AKGENTIC_WORKSPACE_DELETE_MODE``) decides what
    happens to its workspace trees: ``hard`` removes the team's own tree, ``soft``
    keeps every tree on disk. Both default to ``hard``, which is the historical
    behaviour.

    The two are independent by design, so all four combinations are valid —
    including the two that are easy to get wrong:

    - **soft record + hard workspace**: the record can be recovered, but its
      files are gone.
    - **hard record + soft workspace**: the trees are left on disk with no record
      pointing at them, and nothing reclaims them later.

    Either way, a retired team is not found by the server: it answers 404 exactly
    as for a purged one.
    """

    model_config = SettingsConfigDict(env_prefix="AKGENTIC_")

    # Local by default: the community tier has no login unless one is configured.
    # A tier that starts uvicorn with its own ``--host`` does not read this field.
    host: str = Field(
        default="127.0.0.1",
        description=(
            "Bind address for the HTTP server. The default answers this machine only; "
            "set 0.0.0.0 in a container or to serve the network"
        ),
    )
    port: int = Field(
        default=8000,
        description="Port number for the HTTP server",
    )
    log_level: str = Field(
        default="INFO",
        description="Application log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        """Normalize to uppercase and fall back to INFO for invalid values."""
        upper = str(v).upper()
        if upper not in _VALID_LOG_LEVELS:
            warnings.warn(
                f"Invalid AKGENTIC_LOG_LEVEL '{v}', falling back to INFO",
                UserWarning,
                stacklevel=1,
            )
            return "INFO"
        return upper

    # The default is the development frontend (``ng serve``). A frontend served
    # from anywhere else needs its own origin here. Set to [] to disable the CORS
    # middleware entirely — useful when an external gateway (e.g. Azure App
    # Service) manages CORS.
    cors_origins: list[str] = Field(
        default=["http://localhost:4200"],
        description="Allowed CORS origins for the HTTP server (empty list disables middleware)",
    )
    # Off here, on in ``CommunitySettings``. The other tiers share this class and are
    # reached under names it cannot know, so any default would reject their traffic.
    allowed_hosts: list[str] = Field(
        default=[],
        description=(
            "Host names the server answers to, without a port (empty list disables the "
            "check). It stops a web page that points its own domain at this server"
        ),
    )
    shutdown_drain_timeout: int = Field(
        default=30,
        ge=0,
        description="Max seconds for stop_all() to complete during graceful shutdown",
    )
    shutdown_pre_drain_delay: int = Field(
        default=0,
        ge=0,
        description=(
            "Seconds to wait after marking draining before starting teardown "
            "(0 for standalone, 5-10 for LB deployments)"
        ),
    )
    ws_reader_pool_size: int = Field(
        default=256,
        ge=1,
        description=(
            "Dedicated thread pool for WebSocket event-stream reader polling. "
            "Each active WS connection holds one thread per read_next(0.5) tick. "
            "Size for concurrent WS budget plus headroom for burst open/close "
            "cycles. Isolated from the default executor to prevent "
            "cross-subsystem starvation."
        ),
    )
    channels: dict[str, ChannelConfig] = Field(
        default_factory=dict,
        description="Interaction channels to wire, keyed by channel name",
    )
    admin_list_all_teams: bool = Field(
        default=False,
        description=(
            "Allow administrators using the default team-access policy to list "
            "every team. False preserves the historical owner-filtered listing."
        ),
    )
    # ``NoDecode`` is load-bearing, not decoration: pydantic-settings
    # json-decodes complex fields in its env source *before* any mode="before"
    # validator runs, so a bare ``list[str]`` would make the comma form raise
    # SettingsError at construction and never reach the validator below.
    # ``cors_origins`` above is not a precedent — it is JSON-only.
    catalog_model_type_prefixes: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "Module prefixes, or full class paths, that a catalog entry, a message "
            "or a team card may name, on top of the framework packages. "
            "Comma-separated (acme.,contoso.models.) or a JSON list "
            '(["acme."]). The policy is process-wide and read at startup. Every '
            "process needs the same value: the server, each worker and the "
            "ak-catalog CLI. Otherwise one refuses what another accepts."
        ),
    )

    @field_validator("catalog_model_type_prefixes", mode="before")
    @classmethod
    def _normalize_catalog_model_type_prefixes(cls, v: object) -> list[str]:
        """Normalize and validate through the catalog's own parser.

        Infra deliberately owns no splitting, stripping, trailing-dot, or
        identifier-shape logic — one parser, so the settings field and the
        catalog's own lazy environment read can never disagree. A malformed
        prefix raises ``ValueError`` here, which pydantic surfaces as a
        ``ValidationError`` at settings construction rather than at the first
        catalog write.

        ``v`` is typed ``object`` because a ``mode="before"`` validator is
        handed whatever the caller passed. The shape guard is not parsing: it
        exists because ``parse_prefixes`` assumes strings, so a programmatic
        caller passing ``5`` or ``[1, 2]`` would otherwise surface a bare
        ``TypeError``/``AttributeError`` from inside the catalog — pydantic
        converts neither, so that value would escape settings construction as
        something other than a ``ValidationError``.
        """
        if v is None or isinstance(v, str) or _is_string_sequence(v):
            return list(parse_prefixes(v))
        raise ValueError(
            f"invalid model_type prefix: {v!r} is not a string or a sequence of strings"
        )

    description_provider: str | None = Field(
        default=DEFAULT_LLM_PROVIDER,
        description=(
            "Provider of the small model that writes a team's first description "
            "from its first user message (an akgentic.llm.ModelConfig provider id). "
            "An empty value, or an empty description_model, turns the generator off."
        ),
    )
    description_model: str | None = Field(
        default=DEFAULT_LLM_MODEL,
        description="Model id for the description generator; empty turns it off",
    )
    team_delete_mode: DeleteMode = Field(
        default=DeleteMode.HARD,
        description=(
            "What deleting a team does to its record (Process, events, agent "
            "states): 'hard' purges it, 'soft' retires it with status DELETED and "
            "keeps it for audit or recovery. The workspace trees are the other "
            "half, controlled by workspace_delete_mode "
            "(AKGENTIC_WORKSPACE_DELETE_MODE). The two are independent by design: "
            "soft record + hard workspace means the record can be recovered but "
            "its files are gone; hard record + soft workspace leaves the trees on "
            "disk with no record pointing at them, and nothing reclaims them "
            "later. Workers read the same AKGENTIC_TEAM_DELETE_MODE variable."
        ),
    )
    workspace_delete_mode: DeleteMode = Field(
        default=DeleteMode.HARD,
        description=(
            "What deleting a team does to its workspace trees: 'hard' removes the "
            "team's own tree (with its .git and .index siblings), 'soft' keeps "
            "every tree on disk. The team record is the other half, controlled by "
            "team_delete_mode (AKGENTIC_TEAM_DELETE_MODE). The two are independent "
            "by design: soft record + hard workspace means the record can be "
            "recovered but its files are gone; hard record + soft workspace leaves "
            "the trees on disk with no record pointing at them, and nothing "
            "reclaims them later. Read by the server only — the server is the "
            "process that removes trees."
        ),
    )
    library_enabled: bool = Field(
        default=True,
        description=(
            "Whether agents may use the library of memories and skills, and whether "
            "the /library routes exist. Workers read the same "
            "AKGENTIC_LIBRARY_ENABLED variable"
        ),
    )


class CommunitySettings(ServerSettings):
    """Community-tier settings extending base ServerSettings.

    Adds filesystem-backed workspace and catalog configuration
    specific to the community (single-process) deployment tier.

    The persistence fields use enterprise's names (``persistence_backend``,
    ``postgres_dsn``, ``mongodb_uri``, ``mongodb_database_name``), read here
    under the tier's ``AKGENTIC_`` prefix.

    Validation errors omit the rejected input (``hide_input_in_errors``):
    ``postgres_dsn`` and ``mongodb_uri`` carry a password, and pydantic would
    otherwise print it in the ``ValidationError`` raised at startup. The field
    name and the reason are still reported.
    """

    model_config = SettingsConfigDict(env_prefix="AKGENTIC_", hide_input_in_errors=True)

    allowed_hosts: list[str] = Field(
        default=["localhost", "127.0.0.1"],
        description=(
            "Host names the server answers to, without a port (empty list disables the "
            "check). Add the server's own name to reach it from another machine"
        ),
    )
    workspaces_root: Path = Field(
        default=Path("workspaces"),
        description="Root directory for team workspace storage",
    )
    event_store_path: Path = Field(
        default=Path("data/event_store"),
        description="Root directory for event store persistence",
    )
    catalog_path: Path = Field(
        default=Path("data/catalog"),
        description="Catalog directory for team/agent/tool/template definitions",
    )
    library_path: Path = Field(
        default=Path("data/library"),
        description=(
            "Root directory for memories and skills, used by the 'yaml' persistence backend only"
        ),
    )
    channel_registry_path: Path | None = Field(
        default=None,
        description=(
            "Path to channel registry YAML file, used by the 'yaml' persistence "
            "backend only; when unset there, the channel registry is disabled "
            "(no-op lookups). Ignored on 'mongo' and 'postgres', which keep the "
            "bindings in the database"
        ),
    )
    auth_strategy: str = Field(
        default="noauth",
        description=(
            "Auth-strategy selector for community wiring. Defaults to 'noauth' "
            "(the anonymous community strategy — byte-identical and "
            "dependency-closure-clean: no entry-point lookup, no auth-library "
            "import). Any other value is resolved at wire time via the "
            "'akgentic.infra.auth.strategies' entry-point group and requires the "
            "matching extra to be installed; an unknown name fails loud."
        ),
    )
    persistence_backend: PersistenceBackend = Field(
        default=PersistenceBackend.YAML,
        description=(
            "Where the community tier keeps team state, the catalog, the channel "
            "registry and the library: 'yaml' (the default — event_store_path, "
            "catalog_path, channel_registry_path and library_path on the local "
            "filesystem), 'mongo' (MongoEventStore, MongoEntryRepository, "
            "MongoChannelRegistry and MongoLibraryStore in mongodb_database_name "
            "at mongodb_uri; needs the akgentic-infra[mongo] extra) or 'postgres' "
            "(NagraEventStore, PostgresEntryRepository, PostgresChannelRegistry "
            "and PostgresLibraryStore against postgres_dsn; needs the "
            "akgentic-infra[postgres] extra). The four stores move together. Only "
            "the workspaces stay on the filesystem under every backend."
        ),
    )
    postgres_dsn: SecretStr | None = Field(
        default=None,
        description=(
            "libpq DSN (postgresql://user:password@host:port/db) used when "
            "persistence_backend is 'postgres'; required then, ignored otherwise. "
            "The tables must already exist: run "
            "'python -m akgentic.infra.scripts.init_db', which reads "
            "DB_CONN_STRING_PERSISTENCE, before starting the server and again "
            "after an update."
        ),
    )
    mongodb_uri: SecretStr | None = Field(
        default=None,
        description=(
            "MongoDB connection URI (mongodb:// or mongodb+srv://) used when "
            "persistence_backend is 'mongo'; required then, ignored otherwise. "
            "No setup step is needed: the stores create their own indexes."
        ),
    )
    mongodb_database_name: str = Field(
        default="akgentic",
        pattern=_MONGODB_DB_NAME_PATTERN,
        description=(
            "MongoDB database holding the team events, the catalog (collection "
            "'catalog_entries'), the channel bindings (collection "
            "'channel_users') and the library (collections 'library_*') when "
            "persistence_backend is 'mongo'."
        ),
    )

    @field_validator("postgres_dsn")
    @classmethod
    def _validate_postgres_scheme(cls, v: SecretStr | None) -> SecretStr | None:
        """Reject a DSN Nagra cannot open, without echoing it.

        Only ``postgresql://`` is accepted. Nagra's ``Transaction`` dispatches on
        that exact prefix and raises ``ValueError(f"Invalid dsn string: {dsn}")``
        for anything else — ``postgres://`` included — which would surface on the
        first database call and print the password into the log. Failing here,
        with a message that names the scheme only, avoids both.
        """
        if v is not None and not v.get_secret_value().startswith(_POSTGRES_SCHEME):
            raise ValueError("postgres_dsn must start with 'postgresql://'")
        return v

    @field_validator("mongodb_uri")
    @classmethod
    def _validate_mongodb_scheme(cls, v: SecretStr | None) -> SecretStr | None:
        """Reject a URI pymongo cannot open, naming the schemes only."""
        if v is not None and not v.get_secret_value().startswith(_MONGODB_SCHEMES):
            raise ValueError("mongodb_uri must start with 'mongodb://' or 'mongodb+srv://'")
        return v

    @model_validator(mode="after")
    def _require_connection_for_backend(self) -> CommunitySettings:
        """Fail at settings construction, not at the first database call."""
        # An empty value never gets here: the scheme checks above reject it.
        field = _CONNECTION_FIELD.get(self.persistence_backend)
        if field is not None and getattr(self, field) is None:
            raise ValueError(
                f"persistence_backend is '{self.persistence_backend}' but {field} "
                f"(AKGENTIC_{field.upper()}) is not set"
            )
        return self
