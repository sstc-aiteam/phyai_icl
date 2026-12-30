#!/usr/bin/env python3
"""Save a wrist-camera frame and turn image points into robot base coordinates.

Never commands motion (it does open the control interface, to set the
configured fingertip offset)::

    python scripts/look.py --config configs/my-ur5.json --out var/look.png
    python scripts/look.py --config configs/my-ur5.json --pixel 286,165
    python scripts/look.py --config configs/my-ur5.json --pixel 286,165 --z 0.075

`--pixel` uses the RealSense depth reading, which is only accurate from about
0.3-0.4 m away. With `--z` it instead intersects the pixel's ray with that
height, which is better when you already know the surface height.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phyai_icl.config import RunConfig
from phyai_icl.robots.registry import create_robot
from phyai_icl.robots.ur5.transforms import compose, invert

_WARMUP_FRAMES = 30
_MEDIAN_FRAMES = 30


def read_camera_pose(robot_config: dict) -> list[float]:
    """The camera's pose in the base frame, from the arm pose read through the UR5 driver.

    The driver is given no camera: starting and stopping its stream without
    reading a frame left the D405 delivering nothing to the next capture.
    """
    offset = robot_config["tcp_offset"]
    robot = create_robot({**robot_config, "gripper": False, "camera": None})
    robot.connect()
    try:
        tip = robot.get_state().tcp_pose
    finally:
        robot.close()
    return compose(compose(tip, invert(offset)), robot_config["camera"]["flange_from_camera"])


def capture(camera: dict):
    """Return (bgr image, median depth in metres, intrinsics) aligned to the colour image."""
    import numpy as np
    import pyrealsense2 as rs

    width, height, fps = camera.get("width", 640), camera.get("height", 480), camera.get("fps", 30)
    pipeline, config = rs.pipeline(), rs.config()
    if camera.get("serial"):
        config.enable_device(camera["serial"])
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        depths = []
        for index in range(_WARMUP_FRAMES + _MEDIAN_FRAMES):
            frames = align.process(pipeline.wait_for_frames())
            if index >= _WARMUP_FRAMES:
                depths.append(np.asanyarray(frames.get_depth_frame().get_data()) * scale)
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    finally:
        pipeline.stop()
    stack = np.ma.masked_equal(np.stack(depths), 0)  # 0 means no reading
    return color, np.ma.median(stack, axis=0).filled(0), intrinsics


def base_point(camera_pose: list[float], ray: list[float], *, depth: float, z: float | None) -> list[float]:
    """A point on a camera ray (given at unit depth), at a measured depth or a known height."""
    origin = camera_pose[:3]
    ahead = compose(camera_pose, [*ray, 0.0, 0.0, 0.0])[:3]
    if z is not None:
        depth = (z - origin[2]) / (ahead[2] - origin[2])
    return [o + depth * (a - o) for o, a in zip(origin, ahead)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/my-ur5.json")
    parser.add_argument("--out", default="var/look.png", help="Where to save the colour frame.")
    parser.add_argument("--pixel", action="append", default=[], metavar="U,V")
    parser.add_argument("--z", type=float, default=None, help="Known height of the pixels, metres.")
    args = parser.parse_args(argv)

    import pyrealsense2 as rs
    from PIL import Image

    robot_config = RunConfig.from_file(args.config).robot
    camera_pose = read_camera_pose(robot_config)
    color, depth, intrinsics = capture(robot_config["camera"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(color[:, :, ::-1]).save(args.out)
    print(f"saved {args.out}")
    print(f"camera_pose={[round(v, 3) for v in camera_pose]}")

    for pixel in args.pixel:
        u, v = (int(part) for part in pixel.split(","))
        if args.z is None and depth[v, u] == 0:
            print(f"pixel {u},{v}: no depth reading; pass --z")
            continue
        ray = rs.rs2_deproject_pixel_to_point(intrinsics, [float(u), float(v)], 1.0)
        point = base_point(camera_pose, ray, depth=float(depth[v, u]), z=args.z)
        print(f"pixel {u},{v}: base xyz={[round(p, 3) for p in point]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
