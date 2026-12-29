"""``LibraryModule``: the ``/library`` routes over the registered store."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from akgentic.infra.server.assembly import (
    BaseAppModule,
    ExceptionHandlerRegistrar,
    ExceptionHandlerSpec,
    RouteSpec,
    StateEntry,
)
from akgentic.infra.server.routes.library import router
from akgentic.infra.server.state_keys import LIBRARY
from akgentic.tool.library import (
    Library,
    LibraryError,
    LibraryStore,
    NotAllowedError,
    RecordChangedError,
    RecordNotFoundError,
)

_STATUS_CODES: dict[type[Exception], int] = {
    RecordNotFoundError: 404,
    NotAllowedError: 403,
    RecordChangedError: 409,
}


class LibraryModule(BaseAppModule):
    """Lets users manage their memories and skills."""

    name = "library"

    def __init__(self, store: LibraryStore) -> None:
        self._library = Library(store)

    def contribute_routes(self) -> list[RouteSpec]:
        """The ``/library`` router."""
        return [RouteSpec(router=router)]

    def contribute_state(self) -> Sequence[StateEntry[Any]]:
        """The ``Library`` that the routes call."""
        return [LIBRARY.entry(self._library)]

    def contribute_exception_handlers(
        self,
    ) -> list[ExceptionHandlerSpec | ExceptionHandlerRegistrar]:
        """One handler for every refusal of the library."""
        return [ExceptionHandlerSpec(exception_class=LibraryError, handler=_refusal)]


async def _refusal(request: Request, exc: Exception) -> JSONResponse:
    """Answer with the message, which the library writes for the user."""
    return JSONResponse({"detail": str(exc)}, status_code=_STATUS_CODES.get(type(exc), 422))
