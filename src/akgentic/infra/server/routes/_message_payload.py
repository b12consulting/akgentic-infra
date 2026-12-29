"""Shared decoding of the typed ``Message`` a client sends (server + worker).

The merged ``SendMessageRequest`` carries exactly one of a plain ``content``
string or a pre-formed typed ``Message`` wire envelope (``message``). Both the
server team routes and the worker team routes decode that envelope identically
via these helpers, so there is one decode implementation and both tiers accept
a typed ``Message`` for agent processing (ADR-22). ``/notification`` takes the
same envelope and accepts fewer classes: see :func:`decode_notification`.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from typing import Any, Final, NoReturn

from fastapi import HTTPException

from akgentic.catalog.allowlist import class_path_violations, is_declared_class
from akgentic.core.messages.message import Message
from akgentic.core.messages.orchestrator import (
    ClosedNotification,
    EventMessage,
    NotificationMessage,
)
from akgentic.core.utils.deserializer import deserialize_object
from akgentic.core.utils.serializer import serialize_type
from akgentic.infra.server.models import SendMessageRequest
from akgentic.team.models import Process

logger = logging.getLogger(__name__)

_NOTIFICATIONS: Final = (serialize_type(NotificationMessage), serialize_type(EventMessage))
"""What the framework publishes itself: a generated team description, and the
envelope of a dismissal."""

_DISMISSAL: Final = serialize_type(ClosedNotification)
"""The one event a client publishes: the user closed a notification."""


def decode_message(
    raw: dict[str, Any],
    team_id: uuid.UUID,
    get_team: Callable[[uuid.UUID], Process | None],
) -> Message:
    """Rebuild the typed ``Message`` a client sent to an agent, if the team accepts its class.

    ``raw`` is a ``Message.model_dump(mode="json")`` dict. The client chooses the
    classes it names, so all of them are checked before anything is imported or built:
    the outer one must be in the team's ``message_types``, the nested ones must be
    allowed by the catalog's policy.

    Raises:
        HTTPException: 404 when the team is unknown, 400 when a check fails or the
            payload does not validate.
    """
    team = get_team(team_id)
    if team is None:
        raise HTTPException(status_code=404, detail=f"Team {team_id} not found")
    accepted = [serialize_type(cls) for cls in team.message_types]
    return _decode(raw, team_id, accepted.__contains__)


def decode_notification(raw: dict[str, Any], team_id: uuid.UUID) -> Message:
    """Rebuild the message a client publishes into a team's record, if it is a notification.

    No agent reads this message: it is stored and shown as sent. So the route takes
    only what the framework publishes itself, a bare ``NotificationMessage`` and an
    ``EventMessage`` carrying a ``ClosedNotification``. A deployment's own class, as the
    message or as the event, must be declared (``register_classes``). The team's
    ``message_types`` do not count here: they are what its agents process.

    Raises:
        HTTPException: 400 when a check fails or the payload does not validate.
    """
    message = _decode(raw, team_id, _is_notification)
    # Checked on the built event, not on its tag: this is what gets published.
    if isinstance(message, EventMessage) and not _is_notification_event(message.event):
        _refuse(team_id, f"event: {_class_path(message.event)!r} is not a notification event")
    return message


def resolve_send_payload(
    body: SendMessageRequest,
    team_id: uuid.UUID,
    get_team: Callable[[uuid.UUID], Process | None],
) -> str | Message:
    """Return the plain text of ``body``, or its typed message, checked and rebuilt."""
    if body.message is not None:
        return decode_message(body.message, team_id, get_team)
    assert body.content is not None  # guaranteed by SendMessageRequest validator
    return body.content


def _is_notification(path: str) -> bool:
    """Whether ``path`` names a message class ``/notification`` publishes."""
    return path in _NOTIFICATIONS or is_declared_class(path)


def _is_notification_event(event: object) -> bool:
    """Whether ``event`` is a dismissal, or of a class the deployment declared."""
    path = _class_path(event)
    return path == _DISMISSAL or is_declared_class(path)


def _class_path(value: object) -> str:
    """The path of the class ``value`` is an instance of."""
    return serialize_type(type(value))


def _refuse(team_id: uuid.UUID, reason: str) -> NoReturn:
    """Answer 400 and log ``reason``, cut and escaped: the client wrote part of it."""
    logger.warning("Message to team %s refused: %.300r", team_id, reason)
    raise HTTPException(status_code=400, detail="invalid message payload")


def _decode(raw: dict[str, Any], team_id: uuid.UUID, accepts: Callable[[str], bool]) -> Message:
    """Check every class ``raw`` names, then build it.

    ``accepts`` judges the outer class by its path. It is asked twice: about the
    path the client wrote, before anything is imported, and about the class of what
    was built.
    """
    model = raw.get("__model__")
    violations = class_path_violations(raw, allow_model_tag=True)
    if not (isinstance(model, str) and accepts(model)):
        violations.append(f"__model__: {model!r} not accepted on this route")
    if violations:
        _refuse(team_id, violations[0])  # the first one only
    try:
        message = deserialize_object(raw)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail="invalid message payload") from exc
    # Not redundant: the deserializer reads its other tags before ``__model__``, so a
    # payload carrying both does not give an instance of the class checked above.
    if not (isinstance(message, Message) and accepts(_class_path(message))):
        raise HTTPException(status_code=400, detail="invalid message payload")
    return message
