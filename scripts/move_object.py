#!/usr/bin/env python3
"""Pick an object up at one point and set it down at another, tool pointing down.

For resetting a scene between policy runs. THIS MOVES THE ARM: it prints the
plan and waits for confirmation unless `--yes` is given. It does not check for
obstacles, so keep `--travel-z` above everything in the way::

    python scripts/move_object.py --pick 0.457,0.012,0.0722 --place 0.587,-0.022,0.11

Coordinates are fingertip positions in the robot base frame (see
`scripts/look.py`). With `--yaw 0` the fingers close along base x. The arm
goes to the configured home pose afterwards.
"""

from __future__ import annotations

import argparse
import math

from phyai_icl.config import RunConfig
from phyai_icl.robots.base import Robot, RobotError
from phyai_icl.robots.registry import create_robot
from phyai_icl.robots.ur5.transforms import compose

_TOOL_DOWN = [0.0, 0.0, 0.0, math.pi, 0.0, 0.0]
_TRAVEL_SPEED = 0.06
_NEAR_SPEED = 0.02  # for the last stretch down to the object or surface
_EMPTY_OPENING = 0.11  # a 2F-85 closed on nothing reads about 0.10


def move_object(
    robot: Robot,
    pick: list[float],
    place: list[float],
    *,
    travel_z: float,
    yaw_deg: float = 0.0,
) -> None:
    """Run the sequence on a connected robot; raises `RobotError` and stops where it is."""
    rotation = compose(_TOOL_DOWN, [0.0, 0.0, 0.0, 0.0, 0.0, math.radians(yaw_deg)])[3:]

    def move(xyz: list[float], speed: float) -> None:
        robot.move_to([*xyz, *rotation], speed_m_s=speed)

    def above(xyz: list[float]) -> list[float]:
        return [xyz[0], xyz[1], travel_z]

    robot.set_gripper(1.0)
    move(above(pick), _TRAVEL_SPEED)
    move(pick, _NEAR_SPEED)
    robot.set_gripper(0.0)
    move(above(pick), _NEAR_SPEED)
    opening = robot.get_state().gripper_position
    if opening <= _EMPTY_OPENING:
        raise RobotError(f"nothing seems to be held (gripper opening {opening:.2f}); stopped above the pick point")
    move(above(place), _TRAVEL_SPEED)
    move(place, _NEAR_SPEED)
    robot.set_gripper(1.0)
    move(above(place), _NEAR_SPEED)
    robot.home()


def _xyz(text: str) -> list[float]:
    values = [float(part) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected X,Y,Z")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/my-ur5.json")
    parser.add_argument("--pick", type=_xyz, required=True, metavar="X,Y,Z")
    parser.add_argument("--place", type=_xyz, required=True, metavar="X,Y,Z")
    parser.add_argument("--travel-z", type=float, default=0.20)
    parser.add_argument("--yaw", type=float, default=0.0, help="Wrist turn about vertical, degrees.")
    parser.add_argument("--yes", action="store_true", help="Move without asking first.")
    args = parser.parse_args(argv)

    config = RunConfig.from_file(args.config).robot
    floor = config.get("min_tcp_z_m")
    lowest = min(args.pick[2], args.place[2])
    if floor is not None and lowest < floor:
        parser.error(f"z={lowest} is below min_tcp_z_m={floor}")
    if args.travel_z <= max(args.pick[2], args.place[2]):
        parser.error("--travel-z must be above both points")

    print(f"pick {args.pick} -> place {args.place}, travelling at z={args.travel_z}, then home")
    if not args.yes and input("Move the arm? [y/N] ").strip().lower() != "y":
        return 1

    robot = create_robot(config)
    robot.connect()
    try:
        move_object(robot, args.pick, args.place, travel_z=args.travel_z, yaw_deg=args.yaw)
    finally:
        robot.close()
    print("done; check the result with scripts/look.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
