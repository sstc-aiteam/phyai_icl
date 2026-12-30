"""Single source of truth for the robot tool catalog.

Each tool is defined once here and rendered three ways: an OpenAI-style
function schema, an Anthropic-style tool schema, and a one-line prompt
description for the Codex CLI backend (which has no custom function-calling
of its own). Adding a tool means editing this file only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]
    terminal: bool = False  # ends the run: done / give_up


_POSE = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 6,
    "maxItems": 6,
    "description": "[x, y, z, rx, ry, rz]: metres and axis-angle radians, robot base frame.",
}

_JOINTS = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 6,
    "maxItems": 6,
    "description": "Six joint angles in radians, base to wrist.",
}

_NOTE = {
    "type": "string",
    "description": "One short sentence: what you observe and why you are taking this action.",
}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="move_to",
        description="Move the tool centre point in a straight line to a Cartesian pose.",
        parameters={
            "type": "object",
            "properties": {
                "pose": _POSE,
                "speed_m_s": {"type": "number", "description": "Linear speed, metres/second. Omit for the configured default."},
                "accel_m_s2": {"type": "number", "description": "Linear acceleration, metres/second^2. Omit for the configured default."},
                "note": _NOTE,
            },
            "required": ["pose", "note"],
        },
    ),
    ToolSpec(
        name="move_joints",
        description="Move directly to a joint configuration. Use for large reconfigurations or to avoid an awkward Cartesian path.",
        parameters={
            "type": "object",
            "properties": {
                "positions": _JOINTS,
                "speed_rad_s": {"type": "number", "description": "Joint speed, radians/second. Omit for the configured default."},
                "accel_rad_s2": {"type": "number", "description": "Joint acceleration, radians/second^2. Omit for the configured default."},
                "note": _NOTE,
            },
            "required": ["positions", "note"],
        },
    ),
    ToolSpec(
        name="set_gripper",
        description="Open or close the gripper to a normalized width.",
        parameters={
            "type": "object",
            "properties": {
                "position": {"type": "number", "minimum": 0, "maximum": 1, "description": "0 = fully closed, 1 = fully open."},
                "speed": {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized gripper speed. Omit for the configured default."},
                "force": {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized gripper force. Omit for the configured default."},
                "note": _NOTE,
            },
            "required": ["position", "note"],
        },
    ),
    ToolSpec(
        name="home",
        description="Return the arm to its configured home joint pose and open the gripper.",
        parameters={
            "type": "object",
            "properties": {"note": _NOTE},
            "required": ["note"],
        },
    ),
    ToolSpec(
        name="done",
        description="Declare the task complete. Ends the run.",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "What was accomplished and how you verified it."},
            },
            "required": ["summary"],
        },
        terminal=True,
    ),
    ToolSpec(
        name="give_up",
        description="Declare the task cannot be completed safely or at all. Ends the run.",
        parameters={
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "What was tried and why it cannot continue."},
            },
            "required": ["reason"],
        },
        terminal=True,
    ),
)

_BY_NAME = {tool.name: tool for tool in TOOLS}


def get(name: str) -> ToolSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown tool: {name}") from None


def is_terminal(name: str) -> bool:
    return get(name).terminal


def openai_tools() -> list[dict[str, Any]]:
    """Render as OpenAI Chat Completions function tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.parameters),
            },
        }
        for tool in TOOLS
    ]


def anthropic_tools() -> list[dict[str, Any]]:
    """Render as Anthropic Messages API tools."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": dict(tool.parameters),
        }
        for tool in TOOLS
    ]


def prompt_catalog() -> str:
    """Render as plain text, for backends (like Codex) with no native tool schema."""
    lines = []
    for tool in TOOLS:
        required = tool.parameters.get("required", [])
        props = tool.parameters.get("properties", {})
        args = ", ".join(name if name in required else f"{name}?" for name in props)
        lines.append(f"- {tool.name}({args}): {tool.description}")
    return "\n".join(lines)
