"""Load and validate a run config: which robot, which policy, step budget."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunConfig:
    robot: dict[str, Any]
    policy: dict[str, Any]
    max_steps: int
    record_dir: str | None
    reference: dict[str, Any] | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> RunConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        robot = data.get("robot")
        policy = data.get("policy")
        if not isinstance(robot, dict) or "kind" not in robot:
            raise ValueError("config.robot must be an object with a 'kind'")
        if not isinstance(policy, dict) or "kind" not in policy:
            raise ValueError("config.policy must be an object with a 'kind'")
        reference = data.get("reference")
        if reference is not None and (not isinstance(reference, dict) or "kind" not in reference):
            raise ValueError("config.reference, if present, must be an object with a 'kind'")
        return cls(
            robot=robot,
            policy=policy,
            max_steps=int(data.get("max_steps", 30)),
            record_dir=data.get("record_dir"),
            reference=reference,
        )
