"""Logical object instances that reuse one of the configured media sources."""
from __future__ import annotations

import re
from collections.abc import Sequence


_COPY = re.compile(r"^(?P<source>.+)__copy(?P<number>[2-9][0-9]*)$")


def instance_name(source: str, copy_number: int) -> str:
    if copy_number < 1:
        raise ValueError("copy number must be positive")
    return source if copy_number == 1 else f"{source}__copy{copy_number}"


def source_object_name(name: str) -> str:
    match = _COPY.fullmatch(str(name))
    return match.group("source") if match else str(name)


def repeated_instances(sources: Sequence[str], total: int) -> tuple[str, ...]:
    if not sources:
        raise ValueError("at least one source object is required")
    if total < 1:
        raise ValueError("total object count must be positive")
    width = len(sources)
    return tuple(
        instance_name(str(sources[index % width]), index // width + 1)
        for index in range(total)
    )
