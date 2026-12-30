"""A deterministic, dependency-free robot for tests and dry runs.

No kinematics, no hardware: `move_to` simply adopts the requested pose and
`move_joints` adopts the requested joint positions, after basic validation.
This is also the reference example for adding a new arm: it implements
exactly the `Robot` interface from `phyai_icl.robots.base` and nothing more.
"""

from __future__ import annotations

from typing import Any

from .base import Robot, RobotError, RobotState, ToolResult

_HOME_JOINTS = [0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]
_HOME_POSE = [0.3, 0.0, 0.3, 0.0, 3.1416, 0.0]


class MockRobot(Robot):
    name = "mock"

    def __init__(
        self,
        *,
        home_joints: list[float] | None = None,
        home_pose: list[float] | None = None,
        min_tcp_z_m: float | None = None,
    ) -> None:
        self._home_joints = list(home_joints or _HOME_JOINTS)
        self._home_pose = list(home_pose or _HOME_POSE)
        self._min_tcp_z_m = min_tcp_z_m
        self._joints = list(self._home_joints)
        self._pose = list(self._home_pose)
        self._gripper = 1.0
        self._connected = False

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MockRobot:
        return cls(
            home_joints=config.get("home_joints"),
            home_pose=config.get("home_pose"),
            min_tcp_z_m=config.get("min_tcp_z_m"),
        )

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def get_state(self) -> RobotState:
        self._require_connected()
        return RobotState(
            joint_positions_rad=list(self._joints),
            tcp_pose=list(self._pose),
            gripper_position=self._gripper,
        )

    def capture_image(self) -> bytes | None:
        return None

    def home(self) -> ToolResult:
        self._require_connected()
        self._joints = list(self._home_joints)
        self._pose = list(self._home_pose)
        self._gripper = 1.0
        return ToolResult("home", self.get_state())

    def move_to(
        self,
        pose: list[float],
        *,
        speed_m_s: float | None = None,
        accel_m_s2: float | None = None,
        note: str = "",
    ) -> ToolResult:
        self._require_connected()
        if len(pose) != 6:
            raise RobotError("pose must have 6 elements: x, y, z, rx, ry, rz")
        if self._min_tcp_z_m is not None and pose[2] < self._min_tcp_z_m:
            raise RobotError(
                f"move_to rejected: z={pose[2]:.3f} m is below the configured floor "
                f"min_tcp_z_m={self._min_tcp_z_m:.3f} m"
            )
        self._pose = list(pose)
        return ToolResult("move_to", self.get_state(), {"note": note})

    def move_joints(
        self,
        positions: list[float],
        *,
        speed_rad_s: float | None = None,
        accel_rad_s2: float | None = None,
        note: str = "",
    ) -> ToolResult:
        self._require_connected()
        if len(positions) != 6:
            raise RobotError("positions must have 6 joint angles")
        self._joints = list(positions)
        return ToolResult("move_joints", self.get_state(), {"note": note})

    def set_gripper(
        self,
        position: float,
        *,
        speed: float | None = None,
        force: float | None = None,
        note: str = "",
    ) -> ToolResult:
        self._require_connected()
        if not 0.0 <= position <= 1.0:
            raise RobotError("gripper position must be in [0, 1]")
        self._gripper = float(position)
        return ToolResult("set_gripper", self.get_state(), {"note": note})

    def _require_connected(self) -> None:
        if not self._connected:
            raise RobotError("mock robot is not connected")
