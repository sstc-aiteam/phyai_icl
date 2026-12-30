import pytest

from phyai_icl.robots.base import RobotError
from phyai_icl.robots.mock import MockRobot


def _robot() -> MockRobot:
    robot = MockRobot(min_tcp_z_m=0.05)
    robot.connect()
    return robot


def test_home_resets_pose_and_gripper():
    robot = _robot()
    robot.move_joints([0.1] * 6, note="reposition")
    robot.set_gripper(0.0, note="close")
    result = robot.home()
    assert result.state.gripper_position == 1.0
    assert result.state.joint_positions_rad == robot.get_state().joint_positions_rad


def test_move_to_rejects_pose_below_floor():
    robot = _robot()
    with pytest.raises(RobotError):
        robot.move_to([0.3, 0.0, 0.01, 0, 3.1416, 0], note="too low")


def test_move_to_accepts_pose_above_floor():
    robot = _robot()
    result = robot.move_to([0.3, 0.0, 0.2, 0, 3.1416, 0], note="ok")
    assert result.state.tcp_pose == [0.3, 0.0, 0.2, 0, 3.1416, 0]


def test_set_gripper_rejects_out_of_range():
    robot = _robot()
    with pytest.raises(RobotError):
        robot.set_gripper(1.5, note="invalid")


def test_requires_connect_before_use():
    robot = MockRobot()
    with pytest.raises(RobotError):
        robot.get_state()
