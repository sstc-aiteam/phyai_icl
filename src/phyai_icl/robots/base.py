"""Robot abstraction: the one seam every arm driver implements.

A new arm only needs a subclass of `Robot` that can report its state, read
a camera frame (or return `None`), and execute the shared tool catalog
(`phyai_icl.tools.schema`). Every policy and the run loop
(`phyai_icl.runtime.Runner`) talk only to this interface, never to a
specific arm's SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class RobotError(RuntimeError):
    """Raised for a rejected command or a detected hardware fault."""


@dataclass
class RobotState:
    joint_positions_rad: list[float]
    tcp_pose: list[float]  # [x, y, z, rx, ry, rz]: metres + axis-angle radians
    gripper_position: float  # 0 (closed) .. 1 (open)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "joint_positions_rad": list(self.joint_positions_rad),
            "tcp_pose": list(self.tcp_pose),
            "gripper_position": self.gripper_position,
            **self.extra,
        }


@dataclass
class ToolResult:
    tool_name: str
    state: RobotState
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool_name, "state": self.state.as_dict(), **self.detail}


class Robot(ABC):
    """One physical or simulated arm, driven by the shared tool catalog."""

    name: str = "robot"

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> Robot:
        """Build this robot from its config block (the `robot` object in a run config)."""

    @abstractmethod
    def connect(self) -> None:
        """Open the connection / arm the controller. Called once before the first step."""

    @abstractmethod
    def close(self) -> None:
        """Release the connection. Always called, even after a failed run."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Read the current joint/TCP/gripper state without commanding motion."""

    @abstractmethod
    def capture_image(self) -> bytes | None:
        """Return one JPEG-encoded camera frame, or None if no camera is configured."""

    @abstractmethod
    def home(self) -> ToolResult:
        """Move to the configured home pose and open the gripper."""

    @abstractmethod
    def move_to(
        self,
        pose: list[float],
        *,
        speed_m_s: float | None = None,
        accel_m_s2: float | None = None,
        note: str = "",
    ) -> ToolResult:
        """Linear move of the TCP to a Cartesian pose."""

    @abstractmethod
    def move_joints(
        self,
        positions: list[float],
        *,
        speed_rad_s: float | None = None,
        accel_rad_s2: float | None = None,
        note: str = "",
    ) -> ToolResult:
        """Move directly to a joint configuration."""

    @abstractmethod
    def set_gripper(
        self,
        position: float,
        *,
        speed: float | None = None,
        force: float | None = None,
        note: str = "",
    ) -> ToolResult:
        """Command the gripper to a normalized opening."""

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch one non-terminal tool call from the shared catalog.

        Subclasses do not normally need to override this: it only routes to
        the typed methods above using the shared tool/argument names, so a
        new arm gets dispatch for free by implementing those methods.
        """
        if tool_name == "home":
            return self.home()
        if tool_name == "move_to":
            return self.move_to(
                list(arguments["pose"]),
                speed_m_s=arguments.get("speed_m_s"),
                accel_m_s2=arguments.get("accel_m_s2"),
                note=arguments.get("note", ""),
            )
        if tool_name == "move_joints":
            return self.move_joints(
                list(arguments["positions"]),
                speed_rad_s=arguments.get("speed_rad_s"),
                accel_rad_s2=arguments.get("accel_rad_s2"),
                note=arguments.get("note", ""),
            )
        if tool_name == "set_gripper":
            return self.set_gripper(
                float(arguments["position"]),
                speed=arguments.get("speed"),
                force=arguments.get("force"),
                note=arguments.get("note", ""),
            )
        raise RobotError(f"robot cannot execute terminal or unknown tool: {tool_name}")
