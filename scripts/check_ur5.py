#!/usr/bin/env python3
"""Read-only UR5 connectivity and safety check: never commands motion.

Run this before using the `ur5` robot kind for the first time, or again
after any change to cabling or the controller profile::

    python scripts/check_ur5.py <robot-ip>
"""

from __future__ import annotations

import argparse
import sys

_NORMAL_SAFETY_MODE = 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip", help="UR controller IP address.")
    args = parser.parse_args(argv)

    try:
        import rtde_receive
    except ImportError:
        print("ur_rtde is not installed; run `pip install 'phyai-icl[ur5]'`", file=sys.stderr)
        return 1

    receive = rtde_receive.RTDEReceiveInterface(args.ip)
    try:
        mode = receive.getRobotMode()
        safety = receive.getSafetyMode()
        joints = receive.getActualQ()
        tcp = receive.getActualTCPPose()
    finally:
        receive.disconnect()

    print(f"robot_mode={mode} safety_mode={safety}")
    print(f"joint_positions_rad={joints}")
    print(f"tcp_pose={tcp}")
    if safety != _NORMAL_SAFETY_MODE:
        print(
            "WARNING: safety_mode is not NORMAL; check for a protective or emergency stop "
            "before connecting a control interface.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
