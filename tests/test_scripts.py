import importlib.util
from pathlib import Path

import pytest

from phyai_icl.robots.base import RobotError
from phyai_icl.robots.mock import MockRobot


def _load(name):
    path = Path(__file__).parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LoggingRobot(MockRobot):
    """Mock that records commands; `held` is the opening reported after closing."""

    def __init__(self, held):
        super().__init__(min_tcp_z_m=0.05)
        self.log = []
        self._held = held
        self.connect()

    def move_to(self, pose, **kwargs):
        self.log.append(("move", [round(v, 3) for v in pose[:3]]))
        return super().move_to(pose, **kwargs)

    def set_gripper(self, position, **kwargs):
        self.log.append(("gripper", position))
        return super().set_gripper(self._held if position == 0.0 else position, **kwargs)

    def home(self):
        self.log.append(("home",))
        return super().home()


def test_move_object_goes_up_before_travelling_and_releases_low():
    robot = LoggingRobot(held=0.25)
    _load("move_object").move_object(robot, [0.4, 0.0, 0.07], [0.6, 0.1, 0.11], travel_z=0.2)
    assert robot.log == [
        ("gripper", 1.0),
        ("move", [0.4, 0.0, 0.2]),
        ("move", [0.4, 0.0, 0.07]),
        ("gripper", 0.0),
        ("move", [0.4, 0.0, 0.2]),
        ("move", [0.6, 0.1, 0.2]),
        ("move", [0.6, 0.1, 0.11]),
        ("gripper", 1.0),
        ("move", [0.6, 0.1, 0.2]),
        ("home",),
    ]


def test_move_object_stops_when_nothing_was_grasped():
    robot = LoggingRobot(held=0.098)
    with pytest.raises(RobotError):
        _load("move_object").move_object(robot, [0.4, 0.0, 0.07], [0.6, 0.1, 0.11], travel_z=0.2)
    assert robot.log[-1] == ("move", [0.4, 0.0, 0.2])


def test_base_point_at_known_height_under_downward_camera():
    # Camera 0.5 m up, looking straight down (a half turn about x).
    camera = [0.4, 0.0, 0.5, 3.141592653589793, 0.0, 0.0]
    point = _load("look").base_point(camera, [0.1, 0.2, 1.0], depth=0.0, z=0.1)
    assert point == pytest.approx([0.44, -0.08, 0.1])
