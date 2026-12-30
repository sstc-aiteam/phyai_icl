"""JSON-lines + image run recorder.

Layout: ``<record_dir>/<robot>/<policy>/<timestamp>/``::

    config.json          the instruction and system prompt for this run
    transcript.jsonl      one JSON object per recorded event, in order
    images/step_%04d.jpg  camera frames, one per decision that had one
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .policies.base import Observation, ToolCall
from .reference import ReferenceEpisode
from .robots.base import ToolResult


class RunRecorder:
    def __init__(self, base_dir: Path | str, *, robot_name: str, policy_name: str) -> None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_dir = Path(base_dir) / robot_name / policy_name / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "images").mkdir(exist_ok=True)
        self._transcript = (self.run_dir / "transcript.jsonl").open("a", encoding="utf-8")

    def start(
        self,
        instruction: str,
        system_prompt: str,
        *,
        reference: ReferenceEpisode | None = None,
    ) -> None:
        payload: dict[str, Any] = {"instruction": instruction, "system_prompt": system_prompt}
        if reference is not None:
            payload["reference"] = {
                "description": reference.description,
                "num_frames": len(reference.frames),
            }
        (self.run_dir / "config.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def record_decision(self, step: int, observation: Observation, tool_call: ToolCall) -> None:
        image_path = None
        if observation.image_jpeg is not None:
            image_path = f"images/step_{step:04d}.jpg"
            (self.run_dir / image_path).write_bytes(observation.image_jpeg)
        self._write(
            {
                "type": "decision",
                "step": step,
                "state": observation.state,
                "previous_result": observation.previous_result,
                "image": image_path,
                "tool": tool_call.name,
                "arguments": tool_call.arguments,
            }
        )

    def record_result(self, step: int, result: ToolResult) -> None:
        self._write({"type": "result", "step": step, **result.as_dict()})

    def record_error(self, step: int, error: Exception) -> None:
        self._write({"type": "error", "step": step, "error": str(error)})

    def record_outcome(self, outcome: str, detail: dict[str, Any]) -> None:
        self._write({"type": "outcome", "outcome": outcome, "detail": detail})

    def close(self) -> None:
        self._transcript.close()

    def _write(self, event: dict[str, Any]) -> None:
        event = {"time": time.time(), **event}
        self._transcript.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._transcript.flush()
