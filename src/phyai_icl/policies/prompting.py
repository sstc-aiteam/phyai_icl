"""Shared system prompt: identical wording for every VLM backend.

Only the transport differs between the Codex CLI, the OpenAI API and the
Anthropic API; the model reads the same task, tool catalog and state
glossary regardless of backend, so prompt drift between policies cannot
explain a difference in behaviour.
"""

from __future__ import annotations

from ..tools import schema


def build_system_prompt(instruction: str, *, robot_name: str) -> str:
    return f"""You control a {robot_name} robot arm to complete this task:

{instruction}

At each step you receive one observation: the live joint positions
(radians), the tool centre point (TCP) pose as [x, y, z, rx, ry, rz]
(metres and axis-angle radians, robot base frame), the normalized gripper
opening (0 = closed, 1 = open), an optional camera image, and the result of
your previous action. If the state includes camera_pose, it is the camera's
pose in the same base frame (x right, y down, z along the view direction);
use it with camera_intrinsics (pixels) to relate image points to the robot.

Respond with exactly one tool call per turn, choosing from:
{schema.prompt_catalog()}

Every movement tool takes a short "note" explaining what you observe and why
you are making this move. Call "done" once the task is verifiably complete,
or "give_up" if it cannot be completed safely. Make small, verifiable moves;
re-observe after any contact, grasp or release before continuing.
"""
