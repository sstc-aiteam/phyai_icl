"""The observe -> decide -> act loop, independent of robot/policy choice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .policies.base import Observation, Policy
from .policies.prompting import build_system_prompt
from .recording import RunRecorder
from .reference import ReferenceEpisode
from .robots.base import Robot, RobotError


@dataclass
class RunResult:
    outcome: str  # "done", "give_up", "step_budget_exhausted"
    steps: int
    detail: dict[str, Any]


class Runner:
    def __init__(
        self,
        robot: Robot,
        policy: Policy,
        recorder: RunRecorder | None = None,
        *,
        max_steps: int = 30,
        reference: ReferenceEpisode | None = None,
    ) -> None:
        self._robot = robot
        self._policy = policy
        self._recorder = recorder
        self._max_steps = max_steps
        self._reference = reference

    def run(self, instruction: str) -> RunResult:
        system_prompt = build_system_prompt(instruction, robot_name=self._robot.name)
        self._robot.connect()
        self._policy.start(system_prompt, reference=self._reference)
        if self._recorder is not None:
            self._recorder.start(instruction, system_prompt, reference=self._reference)
        previous_result: dict[str, Any] | None = None
        try:
            for step in range(self._max_steps):
                state = self._robot.get_state()
                image = self._robot.capture_image()
                observation = Observation(
                    instruction=instruction,
                    step=step,
                    state=state.as_dict(),
                    image_jpeg=image,
                    previous_result=previous_result,
                )
                tool_call = self._policy.decide(observation)
                if self._recorder is not None:
                    self._recorder.record_decision(step, observation, tool_call)
                if tool_call.name == "done":
                    return self._finish("done", step + 1, tool_call.arguments)
                if tool_call.name == "give_up":
                    return self._finish("give_up", step + 1, tool_call.arguments)
                try:
                    result = self._robot.execute(tool_call.name, tool_call.arguments)
                except RobotError as error:
                    previous_result = {"error": str(error)}
                    if self._recorder is not None:
                        self._recorder.record_error(step, error)
                    continue
                previous_result = result.as_dict()
                if self._recorder is not None:
                    self._recorder.record_result(step, result)
            return self._finish("step_budget_exhausted", self._max_steps, {})
        finally:
            self._policy.close()
            self._robot.close()
            if self._recorder is not None:
                self._recorder.close()

    def _finish(self, outcome: str, steps: int, detail: dict[str, Any]) -> RunResult:
        if self._recorder is not None:
            self._recorder.record_outcome(outcome, detail)
        return RunResult(outcome=outcome, steps=steps, detail=detail)
