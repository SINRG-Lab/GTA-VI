"""Which ORBIT objects a baseline serves.

`vstream.config.OBJECTS` is the single source of truth for the scene our own
pipeline streams: flipping `enabled` on an ObjectSpec (or setting
VS4D_ENABLE_THOMAS_COPIES) changes what the mesh server publishes. The baseline
servers read the same list, so one edit changes every system in a comparison
run and a baseline cannot silently stream a different scene than we do.

The baselines keep their own object identity: names are matched against the
RGB-D dataset manifest / prepared catalogue, object ids and manifest order are
left untouched, and nothing here selects data that was never prepared. An
object that config enables but the baseline has no data for is an error, not a
silent omission — an unnoticed omission would invalidate the comparison.

Each server also takes an explicit `objects` list (its `--objects` flag) for
one-off runs that deliberately differ from the configured scene.
"""
from __future__ import annotations

from typing import Iterable, Protocol, Sequence, TypeVar

from vstream import config


class _Named(Protocol):
    name: str


T = TypeVar("T", bound=_Named)


def configured_object_names() -> tuple[str, ...]:
    """Names of the objects enabled in vstream/config.py, in scene order."""
    return tuple(spec.name for spec in config.OBJECTS)


def resolve_object_names(requested: Iterable[str] | None) -> tuple[str, ...]:
    """The explicitly requested names if there are any, else the configured set."""
    names = tuple(requested or ())
    return names or configured_object_names()


def select_objects(available: Sequence[T], requested: Iterable[str] | None,
                   *, source: str) -> tuple[T, ...]:
    """`available` narrowed to `requested` (or to the configured scene).

    Keeps the order `available` came in, which is the manifest's own object-id
    order, so the connection header the client reads is unchanged apart from
    the objects that are gone.
    """
    names = resolve_object_names(requested)
    selected = tuple(value for value in available if value.name in set(names))
    missing = [name for name in names if name not in {value.name for value in available}]
    if missing:
        origin = ("requested with --objects" if tuple(requested or ())
                  else "enabled in vstream/config.py")
        raise ValueError(
            f"objects {origin} are absent from {source}: {', '.join(missing)}. "
            "Prepare that data for this baseline, disable those objects in "
            "vstream/config.py, or pass --objects to override the configured scene."
        )
    if not selected:
        raise ValueError(f"no objects left to serve from {source}")
    return selected
