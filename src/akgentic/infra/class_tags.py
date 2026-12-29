"""The tags that name a class in serialized data, for payloads that may carry none."""

from __future__ import annotations

MODEL_TAG = "__model__"
"""The serializer's polymorphic type tag."""

TYPE_TAG = "__type__"
"""The serializer's tag for a value that is itself a class."""


def contains_class_tag(value: object) -> bool:
    """Report whether *value* names a class, at any depth.

    Building a ``SerializableBaseModel`` imports every class its input names, under
    declared and undeclared keys alike. Plain business data has no reason to name
    one, so where only such data is expected, refuse it before building the model.
    """
    if isinstance(value, dict):
        return (
            MODEL_TAG in value
            or TYPE_TAG in value
            or any(contains_class_tag(item) for item in value.values())
        )
    if isinstance(value, list | tuple):
        return any(contains_class_tag(item) for item in value)
    return False
