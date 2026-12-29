"""Create every Postgres table of the server: ``python -m akgentic.infra.scripts.init_db``.

Runs the ``init_db`` of team, catalog, infra and tool, in that order, on the
database of ``DB_CONN_STRING_PERSISTENCE``. The server creates no table, so this
is a deployment step, to run again after an update: it adds only what is missing.

Each package commits on its own. After a failure, the tables already created
stay, and running the command again completes them.

Exit codes: 0 on success, 2 when the variable is unset or does not start with
``postgresql://``, 1 on any other failure. The password in the variable must be
percent-encoded: the driver's errors quote part of a string it misreads.
"""

from __future__ import annotations

import logging
import os
import sys

_ENV_VAR = "DB_CONN_STRING_PERSISTENCE"
_SCHEME = "postgresql://"

logger = logging.getLogger(__name__)


# Each step imports its own function: this module must import without a driver.


def _team(dsn: str) -> None:
    from akgentic.team.repositories.postgres import init_db

    init_db(dsn)


def _catalog(dsn: str) -> None:
    from akgentic.catalog.repositories.postgres import PostgresCatalogConfig, init_db

    init_db(PostgresCatalogConfig(connection_string=dsn))


def _infra(dsn: str) -> None:
    from akgentic.infra.adapters.shared.postgres_channel_registry import init_db

    init_db(dsn)


def _tool(dsn: str) -> None:
    from akgentic.tool.library.backends.postgres import init_db

    init_db(dsn)


_STEPS = (
    ("akgentic-team", _team),
    ("akgentic-catalog", _catalog),
    ("akgentic-infra", _infra),
    ("akgentic-tool", _tool),
)


def main() -> int:
    """Create the tables of each package, and return the exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    # Checked before Nagra sees the value: its own error quotes it, password included.
    dsn = os.environ.get(_ENV_VAR, "")
    if not dsn.startswith(_SCHEME):
        logger.error("%s must be set, and start with '%s'", _ENV_VAR, _SCHEME)
        return 2

    for package, create_tables in _STEPS:
        try:
            create_tables(dsn)
        except ImportError as error:
            logger.error(
                '%s: %s. Install with: pip install "akgentic-infra[postgres]"', package, error
            )
            return 1
        except Exception:
            logger.exception("%s: the tables could not be created", package)
            return 1
        logger.info("%s: the tables are ready", package)
    return 0


if __name__ == "__main__":
    sys.exit(main())
