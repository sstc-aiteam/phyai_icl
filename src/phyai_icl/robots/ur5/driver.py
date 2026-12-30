"""UR5 (and other e-series/CB3 UR arms) driven through `ur_rtde`.

Only this module, `gripper.py` and `camera.py` touch hardware or optional
dependencies, and all of those imports are deferred into methods, not the
module top level, so `phyai_icl` imports and tests cleanly without
`ur_rtde`/`pyrealsense2` installed. Everything above the `Robot` interface
(policies, the run loop, recording) is identical for UR5 and `MockRobot`.
"""

from __future__ import annotations

import time
from typing import Any

from ..base import Robot, RobotError, RobotState, ToolResult
from .gripper import RobotiqGripper
from .transforms import compose, invert


class UR5Robot(Robot):
    name = "ur5"

    def __init__(
        self,
        *,
        ip: str,
        home_joints: list[float],
        joint_limits_rad: list[list[float]] | None = None,
        min_tcp_z_m: float | None = None,
        default_speed_m_s: float = 0.1,
        default_accel_m_s2: float = 0.3,
        default_joint_speed_rad_s: float = 0.3,
        default_joint_accel_rad_s2: float = 0.6,
        gripper: bool = True,
        gripper_port: int = 63352,
        camera: Any | None = None,
        tcp_offset: list[float] | None = None,
        flange_from_camera: list[float] | None = None,
        camera_intrinsics: dict[str, float] | None = None,
    ) -> None:
        self._ip = ip
        self._home_joints = list(home_joints)
        self._joint_limits_rad = joint_limits_rad
        self._min_tcp_z_m = min_tcp_z_m
        self._default_speed_m_s = default_speed_m_s
        self._default_accel_m_s2 = default_accel_m_s2
        self._default_joint_speed_rad_s = default_joint_speed_rad_s
        self._default_joint_accel_rad_s2 = default_joint_accel_rad_s2
        self._use_gripper = gripper
        self._gripper_port = gripper_port
        self._camera = camera
        self._tcp_offset = _pose_or_none("tcp_offset", tcp_offset)
        self._flange_from_camera = _pose_or_none("camera.flange_from_camera", flange_from_camera)
        self._camera_intrinsics = dict(camera_intrinsics) if camera_intrinsics else None
        self._active_tcp_offset: list[float] | None = None
        self._previous_tcp_offset: list[float] | None = None
        self._rtde_c: Any = None
        self._rtde_r: Any = None
        self._gripper_client: RobotiqGripper | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> UR5Robot:
        ip = config.get("ip")
        home_joints = config.get("home_joints")
        if not ip:
            raise RobotError("ur5 robot config requires 'ip'")
        if not home_joints or len(home_joints) != 6:
            raise RobotError("ur5 robot config requires 'home_joints' with 6 angles")
        camera = None
        camera_config = config.get("camera")
        if camera_config:
            from .camera import RealsenseCamera

            camera = RealsenseCamera.from_config(camera_config)
        return cls(
            ip=ip,
            home_joints=home_joints,
            joint_limits_rad=config.get("joint_limits_rad"),
            min_tcp_z_m=config.get("min_tcp_z_m"),
            default_speed_m_s=config.get("default_speed_m_s", 0.1),
            default_accel_m_s2=config.get("default_accel_m_s2", 0.3),
            default_joint_speed_rad_s=config.get("default_joint_speed_rad_s", 0.3),
            default_joint_accel_rad_s2=config.get("default_joint_accel_rad_s2", 0.6),
            gripper=config.get("gripper", True),
            gripper_port=config.get("gripper_port", 63352),
            camera=camera,
            tcp_offset=config.get("tcp_offset"),
            flange_from_camera=(camera_config or {}).get("flange_from_camera"),
            camera_intrinsics=(camera_config or {}).get("intrinsics"),
        )

    def connect(self) -> None:
        try:
            import rtde_control
            import rtde_receive
        except ImportError as exc:
            raise RobotError(
                "ur_rtde is not installed; run `pip install 'phyai-icl[ur5]'`"
            ) from exc
        self._rtde_c = rtde_control.RTDEControlInterface(self._ip)
        self._rtde_r = rtde_receive.RTDEReceiveInterface(self._ip)
        self._apply_tcp_offset()
        if self._use_gripper:
            self._gripper_client = RobotiqGripper(self._ip, self._gripper_port)
            self._gripper_client.connect()
            self._gripper_client.activate()
        if self._camera is not None:
            self._camera.open()

    def close(self) -> None:
        if self._gripper_client is not None:
            self._gripper_client.close()
            self._gripper_client = None
        if self._camera is not None:
            self._camera.close()
        if self._rtde_c is not None:
            if self._previous_tcp_offset is not None:
                self._rtde_c.setTcp(self._previous_tcp_offset)
                self._previous_tcp_offset = None
            self._rtde_c.stopScript()
            self._rtde_c = None
        self._rtde_r = None

    def get_state(self) -> RobotState:
        self._require_connected()
        gripper_position = self._gripper_client.position() if self._gripper_client else 1.0
        tcp_pose = list(self._rtde_r.getActualTCPPose())
        extra: dict[str, Any] = {
            "robot_mode": self._rtde_r.getRobotMode(),
            "safety_mode": self._rtde_r.getSafetyMode(),
        }
        if self._flange_from_camera is not None:
            flange = compose(tcp_pose, invert(self._active_tcp_offset))
            extra["camera_pose"] = compose(flange, self._flange_from_camera)
        if self._camera_intrinsics is not None:
            extra["camera_intrinsics"] = self._camera_intrinsics
        return RobotState(
            joint_positions_rad=list(self._rtde_r.getActualQ()),
            tcp_pose=tcp_pose,
            gripper_position=gripper_position,
            extra=extra,
        )

    def capture_image(self) -> bytes | None:
        if self._camera is None:
            return None
        return self._camera.capture_jpeg()

    def home(self) -> ToolResult:
        self._require_connected()
        self._guard_joint_limits(self._home_joints)
        ok = self._rtde_c.moveJ(
            self._home_joints, self._default_joint_speed_rad_s, self._default_joint_accel_rad_s2
        )
        if not ok:
            raise RobotError("moveJ to the configured home pose was rejected")
        if self._gripper_client is not None:
            self._gripper_client.move(1.0)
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
        ok = self._rtde_c.moveL(
            list(pose), speed_m_s or self._default_speed_m_s, accel_m_s2 or self._default_accel_m_s2
        )
        if not ok:
            raise RobotError(f"moveL rejected pose {pose} (unreachable or IK failure)")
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
        self._guard_joint_limits(positions)
        ok = self._rtde_c.moveJ(
            list(positions),
            speed_rad_s or self._default_joint_speed_rad_s,
            accel_rad_s2 or self._default_joint_accel_rad_s2,
        )
        if not ok:
            raise RobotError(f"moveJ rejected joint target {positions}")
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
        if self._gripper_client is None:
            raise RobotError("no gripper is configured for this robot")
        if not 0.0 <= position <= 1.0:
            raise RobotError("gripper position must be in [0, 1]")
        self._gripper_client.move(position, speed=speed, force=force)
        return ToolResult("set_gripper", self.get_state(), {"note": note})

    def _apply_tcp_offset(self) -> None:
        """Make the controller's TCP the configured one, remembering what it replaced."""
        if self._tcp_offset is None and self._flange_from_camera is None:
            return
        current = list(self._rtde_c.getTCPOffset())
        if self._tcp_offset is None:
            self._active_tcp_offset = current
            return
        if not self._rtde_c.setTcp(self._tcp_offset):
            raise RobotError(f"controller rejected tcp_offset {self._tcp_offset}")
        self._previous_tcp_offset = current
        self._active_tcp_offset = self._tcp_offset
        # The receive feed reports the new TCP a few control cycles later.
        time.sleep(0.1)

    def _require_connected(self) -> None:
        if self._rtde_c is None or self._rtde_r is None:
            raise RobotError("ur5 robot is not connected")

    def _guard_joint_limits(self, positions: list[float]) -> None:
        if self._joint_limits_rad is None:
            return
        for index, (value, (lower, upper)) in enumerate(zip(positions, self._joint_limits_rad)):
            if not (lower <= value <= upper):
                raise RobotError(
                    f"joint {index} target {value:.3f} rad is outside the configured limit "
                    f"[{lower:.3f}, {upper:.3f}]"
                )


def _pose_or_none(name: str, value: list[float] | None) -> list[float] | None:
    if value is None:
        return None
    if len(value) != 6:
        raise RobotError(f"{name} must have 6 elements: x, y, z, rx, ry, rz")
    return [float(v) for v in value]
