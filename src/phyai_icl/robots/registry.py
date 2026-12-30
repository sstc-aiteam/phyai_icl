"""Factory for turning a robot config block into a `Robot` instance.

Adding a new arm: write a `Robot` subclass (see `phyai_icl.robots.base` and
`phyai_icl.robots.mock` for the shape), then add one line here mapping its
config `kind` to a (module, class) pair. Nothing else in the framework
changes.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import Robot

_REGISTRY: dict[str, tuple[str, str]] = {
    "mock": (".mock", "MockRobot"),
    "ur5": (".ur5.driver", "UR5Robot"),
}


def create_robot(config: dict[str, Any]) -> Robot:
    kind = config.get("kind")
    if kind not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown robot kind {kind!r}; known kinds: {known}")
    module_name, class_name = _REGISTRY[kind]
    module = import_module(module_name, __package__)
    robot_cls = getattr(module, class_name)
    return robot_cls.from_config(config)
