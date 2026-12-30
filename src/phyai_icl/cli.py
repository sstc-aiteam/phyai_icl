"""Command-line entry point: ``phyai-icl "<instruction>" --config <path>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import RunConfig
from .policies.registry import create_policy
from .recording import RunRecorder
from .reference import create_reference
from .robots.registry import create_robot
from .runtime import Runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phyai-icl", description="Run a VLM policy against a robot arm."
    )
    parser.add_argument("instruction", nargs="?", default=None, help="Task instruction for the policy.")
    parser.add_argument("--config", default="configs/default.json", help="Path to a run config JSON file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override config.max_steps.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load and validate the config, connect and close the robot, then exit.",
    )
    parser.add_argument(
        "--no-record", action="store_true", help="Disable run recording even if config.record_dir is set."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    config = RunConfig.from_file(args.config)
    robot = create_robot(config.robot)

    if args.check:
        robot.connect()
        try:
            state = robot.get_state()
        finally:
            robot.close()
        print(
            f"robot={config.robot.get('kind')} policy={config.policy.get('kind')} ok "
            f"joint_positions_rad={state.joint_positions_rad}"
        )
        return 0

    if not args.instruction:
        print("an instruction is required unless --check is given", file=sys.stderr)
        return 2

    policy = create_policy(config.policy)
    reference = create_reference(config.reference)
    recorder = None
    if config.record_dir and not args.no_record:
        recorder = RunRecorder(Path(config.record_dir), robot_name=robot.name, policy_name=policy.name)

    runner = Runner(
        robot, policy, recorder, max_steps=args.max_steps or config.max_steps, reference=reference
    )
    result = runner.run(args.instruction)
    print(f"outcome={result.outcome} steps={result.steps} detail={result.detail}")
    return 0 if result.outcome == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
