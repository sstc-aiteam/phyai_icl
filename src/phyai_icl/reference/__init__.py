"""Reference context: an optional demonstration shown to the policy before
the live loop starts.

This is the minimal counterpart to the reference repo's demo-context
compiler: a handful of evenly spaced keyframes from one episode, with no
stage labeling, no demo-mode selection, and no mixing of multiple context
types. Only `lerobot_episode` is implemented; `kind` dispatch exists so
another source (a plain image folder, a different dataset format) can be
added the same way robots and policies are (see `phyai_icl.reference.lerobot`
for the shape, and `docs/extending.md`).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any


class ReferenceError(RuntimeError):
    """Raised when reference context cannot be loaded."""


@dataclass(frozen=True)
class ReferenceFrame:
    caption: str
    image_jpeg: bytes
    state: list[float] | None = None
    action: list[float] | None = None


@dataclass(frozen=True)
class ReferenceEpisode:
    description: str
    frames: list[ReferenceFrame]


_REGISTRY: dict[str, tuple[str, str]] = {
    "lerobot_episode": (".lerobot", "load_lerobot_episode"),
    "demo_bundle": (".demo_bundle", "load_demo_bundle"),
}


def create_reference(config: dict[str, Any] | None) -> ReferenceEpisode | None:
    """Build a `ReferenceEpisode` from a run config's `reference` block.

    Returns None if the run has no reference context configured at all.
    """
    if config is None:
        return None
    kind = config.get("kind")
    if kind not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ReferenceError(f"unknown reference kind {kind!r}; known kinds: {known}")
    module_name, func_name = _REGISTRY[kind]
    module = import_module(module_name, __package__)
    loader = getattr(module, func_name)
    return loader(config)
