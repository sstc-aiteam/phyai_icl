#!/usr/bin/env python3
"""Move the arm to the configured home joints. THIS MOVES THE ARM.

The path is a joint move, so start from somewhere clear of obstacles. The
gripper opens on arrival, which drops anything it is holding.
"""

from __future__ import annotations

import argparse

from phyai_icl.config import RunConfig
from phyai_icl.robots.registry import create_robot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/my-ur5.json")
    parser.add_argument("--yes", action="store_true", help="Move without asking first.")
    args = parser.parse_args(argv)

    if not args.yes and input("Move the arm home and open the gripper? [y/N] ").strip().lower() != "y":
        return 1
    robot = create_robot(RunConfig.from_file(args.config).robot)
    robot.connect()
    try:
        robot.home()
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
