import math

import pytest

from phyai_icl.robots.base import RobotError
from phyai_icl.robots.ur5.driver import UR5Robot
from phyai_icl.robots.ur5.gripper import RobotiqGripper
from phyai_icl.robots.ur5.transforms import compose, invert

HOME = [0.0] * 6
DOWN = [0.4, 0.0, 0.2, math.pi, 0.0, 0.0]  # tool z pointing at the floor
OFFSET = [0.0, 0.0, 0.172, 0.0, 0.0, 0.0]
MOUNT = [0.0, -0.07, 0.05, 0.0, 0.0, 0.0]


class FakeControl:
    def __init__(self):
        self.offset = [0.0] * 6

    def getTCPOffset(self):
        return list(self.offset)

    def setTcp(self, offset):
        self.offset = list(offset)
        return True

    def stopScript(self):
        pass


class FakeReceive:
    def getActualQ(self):
        return HOME

    def getActualTCPPose(self):
        return DOWN

    def getRobotMode(self):
        return 7

    def getSafetyMode(self):
        return 1


def _connected(**kwargs):
    robot = UR5Robot(ip="unused", home_joints=HOME, gripper=False, **kwargs)
    robot._rtde_c, robot._rtde_r = FakeControl(), FakeReceive()
    robot._apply_tcp_offset()
    return robot


def test_compose_with_inverse_is_identity():
    pose = [0.1, -0.2, 0.3, 1.2, -0.7, 2.0]
    assert compose(pose, invert(pose)) == pytest.approx([0.0] * 6, abs=1e-9)


def test_compose_offset_along_downward_tool_lowers_z():
    assert compose(DOWN, OFFSET)[:3] == pytest.approx([0.4, 0.0, 0.028])


def test_tcp_offset_is_set_then_restored():
    robot = _connected(tcp_offset=OFFSET)
    control = robot._rtde_c
    assert control.offset == OFFSET
    robot.close()
    assert control.offset == [0.0] * 6


def test_state_reports_camera_pose_from_flange():
    robot = _connected(tcp_offset=OFFSET, flange_from_camera=MOUNT)
    # Flange is 0.172 above the tip; with the tool down, flange -y is base +y and +z is base -z.
    assert robot.get_state().extra["camera_pose"][:3] == pytest.approx([0.4, 0.07, 0.322])


def test_uncalibrated_config_leaves_controller_and_state_alone():
    robot = _connected()
    assert "camera_pose" not in robot.get_state().extra


def test_rejects_short_offset():
    with pytest.raises(RobotError):
        UR5Robot(ip="unused", home_joints=HOME, tcp_offset=[0.0, 0.0, 0.1])


def test_gripper_parses_echoed_register_reply(monkeypatch):
    gripper = RobotiqGripper("unused")
    monkeypatch.setattr(gripper, "_send", lambda command: "POS 255")
    assert gripper.position() == 0.0
    monkeypatch.setattr(gripper, "_send", lambda command: "?")
    with pytest.raises(RobotError):
        gripper.position()


def _scripted_gripper(monkeypatch, replies):
    """A gripper whose GETs answer from `replies`, one list per register."""
    gripper = RobotiqGripper("unused")

    def send(command):
        verb, register, *_ = command.split()
        if verb == "SET":
            return "ack"
        values = replies[register]
        return f"{register} {values.pop(0) if len(values) > 1 else values[0]}"

    monkeypatch.setattr(gripper, "_send", send)
    return gripper


def test_gripper_move_waits_until_fingers_stop(monkeypatch):
    # The first OBJ=3 is left over from the previous move: PRE has not caught up yet.
    replies = {"PRE": [0, 255], "OBJ": [0, 0, 2]}
    _scripted_gripper(monkeypatch, replies).move(0.0)
    assert replies == {"PRE": [255], "OBJ": [2]}


def test_gripper_move_times_out(monkeypatch):
    monkeypatch.setattr("phyai_icl.robots.ur5.gripper._MOTION_TIMEOUT_S", 0.05)
    gripper = _scripted_gripper(monkeypatch, {"PRE": [255], "OBJ": [0]})
    with pytest.raises(RobotError):
        gripper.move(0.0)
