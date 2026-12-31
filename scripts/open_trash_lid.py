#!/usr/bin/env python3
"""Open the black trash can lid by retargeting a recorded demonstration.

The demonstration (LeRobot, UR7e, wrist camera) is turned into gripper poses,
aligned to where the can is now using a few image features of the lid, and
replayed with a small insertion offset. The gripper stays open: one finger goes
under the rim, one above. The lid is then swung just past upright about its
hinge and the gripper is pulled out in short steps so the lid stays open.

Run the steps in order, with the lid closed and someone at the e-stop::

    python scripts/open_trash_lid.py measure   # MOVES: four camera views
    # fill in var/trash_lid/picks.json (see demo_features.png)
    python scripts/open_trash_lid.py plan      # no motion: fit and IK check
    python scripts/open_trash_lid.py lift      # MOVES: catch the rim and lift
    # look at var/trash_lid/compare.png: is the lid resting on the finger?
    python scripts/open_trash_lid.py finish    # MOVES: swing, release, return

If the finger missed the rim, `backout` retraces the lift instead of `finish`.
`finish` stops if the depth image disagrees about the lid; run it again to resume.
Motion commands ask for confirmation unless `--yes` is given. There is no
obstacle checking. The force limits only watch for gross contact: the CB3 force
estimate is noisy. Needs the `ur5`, `realsense` and `lerobot` extras.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import look  # scripts/look.py
import numpy as np

from phyai_icl.config import RunConfig
from phyai_icl.robots.registry import create_robot

# Where the arm looks at the closed can from, and where every run starts and ends.
VIEW_Q = [0.20681, -1.15649, -1.33959, -1.42290, 1.48995, 0.02721]
VIEWS = ("now", "v0", "v1", "v2")
VIEW_OFFSETS = [(0.11, 0.0, -0.08), (0.04, -0.13, -0.08), (0.02, 0.11, -0.06)]  # from the first view

# The demonstration: only episode 2 starts with the lid closed and in view.
EPISODE = 2
# Lid features, as pixels in the episode's first frame scaled to 1280x960.
FEATURES = {
    "knob": ((1003, 55), "raised knob near the hinge side"),
    "dimple": ((716, 278), "dimple in the middle of the lid"),
    "uv1": ((752, 94), "upper end of the V-shaped crease"),
    "uv2": ((828, 176), "lower point of the same crease"),
    "ur": ((1005, 220), "outer right edge where the upper crease meets it"),
    "lb_r": ((773, 423), "lower-left rim corner, right one of the pair"),
    "lb_l": ((678, 462), "lower-left rim corner, left one of the pair"),
}
REQUIRED = ("knob", "dimple", "uv1", "uv2")
# The hinge line in the demonstration's base frame.
DEMO_HINGE = np.array([-0.1248, -0.5557, 0.2385])
DEMO_AXIS = np.array([-0.017, -0.9999, 0.0])

# Nominal DH (d, a) of the demonstration's arm (UR7e = UR5e kinematics) and of ours (UR5).
DEMO_DH = ([0.1625, 0, 0, 0.1333, 0.0997, 0.0996], [0, -0.425, -0.3922, 0, 0, 0])
UR5_DH = ([0.089159, 0, 0, 0.10915, 0.09465, 0.0823], [0, -0.425, -0.39225, 0, 0, 0])
_DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]

# Lift: (name, demo frames, speed m/s, force limit N).
LIFT = [
    ("approach", [40, 56, 64, 72, 80, 88], 0.06, 90),
    ("insert", [92, 96], 0.02, 80),
    ("hook", [104, 112, 120, 128, 136, 144], 0.02, 75),
    ("raise", [152, 156, 160], 0.02, 75),
]
CATCH_FRAME = 160
SWING_FRAMES = [168, 176, 184, 192, 200, 208]  # ends with the lid about upright
# Shift down and away from the hinge while inserting; without it the finger passed over the rim.
INSERT_OFFSET = np.array([0.0, 0.012, -0.012])
INSERT_WEIGHT = {80: 0.5, 168: 0.67, 176: 0.33}  # ramps in and out; 1 from frame 88 to 160

RELEASE_STEPS = 4
RELEASE_BACK_M = 0.045  # per step, back along the tool
RELEASE_SIDE_M = 0.015  # per step, easing the inner finger off the lid
RIM_RADIUS_LIMIT_M = 0.365  # the rim is about 0.34 m from the hinge; more means it is being dragged


# --- geometry ---------------------------------------------------------------


def matrix(pose) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(np.array(pose[3:], float))[0]
    m[:3, 3] = pose[:3]
    return m


def to_pose(m: np.ndarray) -> list[float]:
    return [float(v) for v in (*m[:3, 3], *cv2.Rodrigues(m[:3, :3])[0][:, 0])]


def fk(q, dh=DEMO_DH) -> np.ndarray:
    """The flange pose for joint angles."""
    m = np.eye(4)
    for angle, d, a, alpha in zip(q, *dh, _DH_ALPHA):
        c, s, ca, sa = np.cos(angle), np.sin(angle), np.cos(alpha), np.sin(alpha)
        m = m @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
    return m


def ray(view: dict, u: float, v: float) -> np.ndarray:
    """The ray through a pixel of a 640x480 frame, at unit depth, in the camera frame."""
    import pyrealsense2 as rs

    intrinsics = rs.intrinsics()
    intrinsics.width, intrinsics.height = 640, 480
    intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy = view["intr"]
    intrinsics.model = rs.distortion.inverse_brown_conrady
    intrinsics.coeffs = list(view["dist"])
    return np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [float(u), float(v)], 1.0))


def triangulate(views: dict, picks: dict) -> tuple[dict, dict]:
    """Base-frame point and worst reprojection error (px) of each picked feature."""
    points, errors = {}, {}
    for name, seen in picks.items():
        a, b, rays = np.zeros((3, 3)), np.zeros(3), []
        for view_name, (u, v) in seen.items():
            view = views[view_name]
            camera, unit = matrix(view["pose"]), ray(view, u / 2, v / 2)  # picks are on 2x images
            direction = camera[:3, :3] @ unit
            direction /= np.linalg.norm(direction)
            across = np.eye(3) - np.outer(direction, direction)
            a += across
            b += across @ camera[:3, 3]
            rays.append((camera, unit, view["intr"][0]))
        x = np.linalg.solve(a, b)
        worst = 0.0
        for camera, unit, focal in rays:
            in_camera = camera[:3, :3].T @ (x - camera[:3, 3])
            worst = max(worst, float(np.linalg.norm(in_camera[:2] / in_camera[2] - unit[:2]) * focal))
        points[name], errors[name] = x, worst
    return points, errors


def fit_alignment(points: dict, first_camera: np.ndarray, view: dict) -> tuple[np.ndarray, dict]:
    """The yaw and translation taking the demo's base frame to this one, and the fit error per feature.

    Found by reprojecting the measured features into the demo's first frame.
    """
    names = list(points)
    observed = np.array([points[n] for n in names])
    wanted = np.array([ray(view, FEATURES[n][0][0] / 2, FEATURES[n][0][1] / 2)[:2] for n in names])
    focal = view["intr"][0]

    def transform(p):  # p is yaw, x, y, z
        return matrix([*p[1:], 0.0, 0.0, p[0]])

    def residual(p):
        camera = transform(p) @ first_camera
        in_camera = (observed - camera[:3, 3]) @ camera[:3, :3]
        return ((in_camera[:, :2] / in_camera[:, 2:] - wanted) * focal).ravel()

    best = None
    for yaw in np.radians([90, 45, 135, 0, 180, -45, -135, -90]):  # 90 deg is where the can usually is
        p = np.array([yaw, -0.05, -0.09, -0.053])
        for _ in range(40):
            r = residual(p)
            jacobian = np.stack([(residual(p + 1e-6 * e) - r) / 1e-6 for e in np.eye(4)], 1)
            p = p - np.linalg.lstsq(jacobian, r, rcond=None)[0]
        camera = transform(p) @ first_camera
        in_front = np.all(((observed - camera[:3, 3]) @ camera[:3, :3])[:, 2] > 0)
        cost = np.sum(residual(p) ** 2)
        if in_front and np.isfinite(cost) and (best is None or cost < best[0]):
            best = (cost, p)
    if best is None:
        raise SystemExit("alignment fit failed; check the picks")
    errors = np.linalg.norm(residual(best[1]).reshape(-1, 2), axis=1)
    return transform(best[1]), {n: float(e) for n, e in zip(names, errors)}


def retarget(x: np.ndarray, states: np.ndarray, frame: int, robot_config: dict) -> list[float]:
    """The fingertip pose for one demo frame, in the current base frame."""
    tip = x @ fk(states[frame, :6]) @ matrix(robot_config["tcp_offset"])
    weight = INSERT_WEIGHT.get(frame, 1.0 if 88 <= frame <= CATCH_FRAME else 0.0)
    tip[:3, 3] += weight * INSERT_OFFSET
    return to_pose(tip)


def arc(start: list[float], hinge: np.ndarray, axis: np.ndarray, degrees: float) -> list[float]:
    """`start` rotated about the hinge; positive carries an upright lid further past upright."""
    m = matrix(start)
    turn = cv2.Rodrigues(axis * np.radians(degrees))[0]
    m[:3, 3] = hinge + turn @ (m[:3, 3] - hinge)
    m[:3, :3] = turn @ m[:3, :3]
    return to_pose(m)


def lid_angle(color_pose: list[float], depth: np.ndarray, view: dict, hinge: np.ndarray, axis: np.ndarray):
    """(degrees past upright, distance from the hinge) of the lid points in a depth image.

    Only meaningful with the camera close to the lifted lid, as during the swing
    and release. Returns None if no point could be on the lid.
    """
    camera = matrix(color_pose)
    past = np.array([axis[1], -axis[0], 0.0])  # horizontal, the way the lid tips once past upright
    angles, radii = [], []
    for v in range(20, 330, 10):
        for u in range(20, 330, 10):
            d = depth[v, u]
            if not 0.04 < d < 0.7:
                continue
            offset = camera[:3, 3] + d * (camera[:3, :3] @ ray(view, u, v)) - hinge
            across, up = offset @ past, offset[2]
            radius = np.hypot(across, up)
            if 0.25 < radius < 0.44 and abs(offset @ axis) < 0.22:
                angles.append(np.degrees(np.arctan2(across, up)))
                radii.append(radius)
    if not angles:
        return None
    return float(np.median(angles)), float(np.median(radii))


# --- demonstration and files ------------------------------------------------


def load_states(demo: Path) -> tuple[np.ndarray, np.ndarray]:
    """The episode's state rows and their frame indices in the dataset video."""
    import pandas as pd

    data = pd.read_parquet(demo / "data/chunk-000/file-000.parquet")
    episode = data[data.episode_index == EPISODE]
    return np.stack(episode["observation.state"].values), episode["index"].values


def demo_image(demo: Path, index: int) -> np.ndarray:
    video = cv2.VideoCapture(str(demo / "videos/observation.images.cam_wrist/chunk-000/file-000.mp4"))
    try:
        for _ in range(index + 1):
            ok, frame = video.read()
            if not ok:
                raise SystemExit(f"could not read demo frame {index}")
    finally:
        video.release()
    return frame


def load_view(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1))


def read_json(path: Path, hint: str):
    if not path.exists():
        raise SystemExit(f"{path} is missing; {hint}")
    return json.loads(path.read_text())


# --- hardware ---------------------------------------------------------------


@contextmanager
def connected(robot_config: dict, *, gripper: bool = False):
    """The arm without its camera (see `look.read_camera_pose` for why)."""
    robot = create_robot({**robot_config, "gripper": gripper, "camera": None})
    robot.connect()
    try:
        yield robot
    finally:
        robot.close()


def grab(robot_config: dict) -> dict:
    """A frame, its depth, the intrinsics and the camera's pose."""
    pose = look.read_camera_pose(robot_config)
    color, depth, i = look.capture(robot_config["camera"])
    return {
        "color": color,
        "depth": depth,
        "pose": np.array(pose),
        "intr": np.array([i.fx, i.fy, i.ppx, i.ppy]),
        "dist": np.array(i.coeffs),
    }


def check_safe(robot) -> None:
    mode = robot.get_state().extra["safety_mode"]
    if mode != 1:
        raise SystemExit(f"safety mode is {mode}, not normal; clear it on the pendant first")


def guarded_move(robot, path: list, force_limit: float, floor: float, what: str, accel: float = 0.15) -> None:
    """moveL along `path` of (pose, speed, blend), stopping on high force or a safety stop."""
    control, receive = robot._rtde_c, robot._rtde_r  # the driver's moveL cannot be interrupted
    check_safe(robot)
    for pose, _, _ in path:
        if pose[2] < floor:
            raise SystemExit(f"{what}: z={pose[2]:.3f} is below min_tcp_z_m={floor}")
    base = np.array(receive.getActualTCPForce()[:3])
    if len(path) == 1:
        started = control.moveL(path[0][0], path[0][1], accel, True)
    else:
        started = control.moveL([[*pose, speed, accel, blend] for pose, speed, blend in path], True)
    if not started:
        raise SystemExit(f"{what}: move rejected")
    begin, peak = time.time(), 0.0
    time.sleep(0.1)
    try:
        while control.getAsyncOperationProgressEx().isAsyncOperationRunning():
            force = float(np.linalg.norm(np.array(receive.getActualTCPForce()[:3]) - base))
            peak = max(peak, force)
            if force > force_limit or receive.getSafetyMode() != 1:
                raise SystemExit(f"STOP in {what}: force {force:.0f} N, safety mode {receive.getSafetyMode()}")
            if time.time() - begin > 60:
                raise SystemExit(f"STOP in {what}: timed out")
            time.sleep(0.01)
    except BaseException:  # including Ctrl-C
        control.stopL(0.5)
        raise
    check_safe(robot)
    short = np.linalg.norm(np.subtract(receive.getActualTCPPose()[:3], path[-1][0][:3]))
    if short > 0.01:
        raise SystemExit(f"{what}: stopped {short * 1000:.0f} mm short of the target")
    print(f"  {what}: done, peak force {peak:.0f} N")


def confirm(args, what: str) -> None:
    print(what)
    if not args.yes and input("Move the arm? [y/N] ").strip().lower() != "y":
        raise SystemExit(1)


# --- steps ------------------------------------------------------------------


def measure(args, robot_config: dict) -> None:
    indices = load_states(args.demo)[1]  # fail before moving if the demo is missing
    reference = cv2.resize(demo_image(args.demo, int(indices[0])), (1280, 960))
    confirm(args, "Measure: move to the viewing pose and three poses around it. The lid must be CLOSED.")
    args.work.mkdir(parents=True, exist_ok=True)
    for name in ("picks.json", "plan.json", "state.json"):  # all stale once the can is re-measured
        (args.work / name).unlink(missing_ok=True)
    floor = robot_config["min_tcp_z_m"]

    def save(name: str) -> None:
        view = grab(robot_config)
        np.savez(args.work / f"{name}.npz", **view)
        big = cv2.resize(view["color"], (1280, 960), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(args.work / f"{name}.png"), big)
        print(f"  saved {args.work / name}.png")

    with connected(robot_config) as robot:
        check_safe(robot)
        robot.move_joints(VIEW_Q, speed_rad_s=0.3)
        first = robot.get_state().tcp_pose
    save(VIEWS[0])
    for name, offset in zip(VIEWS[1:], VIEW_OFFSETS):
        pose = [*(p + o for p, o in zip(first[:3], offset)), *first[3:]]
        if pose[2] < floor:
            raise SystemExit(f"view {name} is below min_tcp_z_m={floor}")
        with connected(robot_config) as robot:
            check_safe(robot)
            robot.move_to(pose, speed_m_s=0.08)
        save(name)
    with connected(robot_config) as robot:
        robot.move_joints(VIEW_Q, speed_rad_s=0.3)

    for name, ((u, v), _) in FEATURES.items():
        cv2.circle(reference, (u, v), 8, (0, 255, 255), 2)
        cv2.putText(reference, name, (u + 10, v - 6), 0, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(args.work / "demo_features.png"), reference)
    write_json(args.work / "picks.json", {name: {view: None for view in VIEWS} for name in FEATURES})
    print(f"\nFill in {args.work / 'picks.json'} with [u, v] pixels from the 1280x960 images.")
    print(f"{args.work / 'demo_features.png'} shows which points are meant; leave hidden ones null.")
    for name, (_, description) in FEATURES.items():
        print(f"  {name:7s} {description}")


def plan(args, robot_config: dict) -> None:
    raw = read_json(args.work / "picks.json", "run `measure` first")
    picks = {n: {v: p for v, p in seen.items() if p} for n, seen in raw.items()}
    picks = {n: seen for n, seen in picks.items() if len(seen) >= 2}
    missing = [n for n in REQUIRED if n not in picks]
    if missing or len(picks) < 6:
        raise SystemExit(f"pick at least 6 features in 2+ views each, including {REQUIRED}; missing {missing}")
    views = {name: load_view(args.work / f"{name}.npz") for name in VIEWS}
    (args.work / "plan.json").unlink(missing_ok=True)

    points, errors = triangulate(views, picks)
    cloud = np.array(list(points.values()))
    normal = np.linalg.svd(cloud - cloud.mean(0))[2][2]
    tilt = float(np.degrees(np.arccos(abs(normal[2]))))
    states, indices = load_states(args.demo)
    first_camera = fk(states[0, :6]) @ matrix(robot_config["camera"]["flange_from_camera"])
    x, fit = fit_alignment(points, first_camera, views["now"])
    for name in points:
        print(f"  {name:7s} {np.round(points[name], 3)}  views {errors[name]:.1f} px, demo fit {fit[name]:.1f} px")
    yaw = float(np.degrees(np.arctan2(x[1, 0], x[0, 0])))
    print(f"lid tilt {tilt:.1f} deg; demo->here: yaw {yaw:.1f} deg, shift {np.round(x[:3, 3], 3)}")
    bad = [n for n in points if errors[n] > args.max_error_px or fit[n] > args.max_error_px]
    if bad:
        raise SystemExit(f"error above {args.max_error_px} px for {bad}; re-pick them")
    if tilt > 6:
        raise SystemExit("the measured lid is not level; a pick is wrong or the lid is not closed")

    hinge = x[:3, :3] @ DEMO_HINGE + x[:3, 3]
    axis = x[:3, :3] @ DEMO_AXIS
    lift = [
        {"name": name, "speed": speed, "force": force, "frames": frames,
         "poses": [retarget(x, states, f, robot_config) for f in frames]}
        for name, frames, speed, force in LIFT
    ]
    swing = [retarget(x, states, f, robot_config) for f in SWING_FRAMES]
    upright = swing[-1]
    swing += [arc(upright, hinge, axis, args.past_deg / 2), arc(upright, hinge, axis, args.past_deg)]

    floor = robot_config["min_tcp_z_m"]
    poses = [p for phase in lift for p in phase["poses"]] + swing
    low = min(p[2] for p in poses)
    if low < floor:
        raise SystemExit(f"path reaches z={low:.3f}, below min_tcp_z_m={floor}")
    with connected(robot_config) as robot:  # inverse kinematics only: nothing moves
        control = robot._rtde_c
        q = VIEW_Q
        for index, pose in enumerate(poses):
            after = list(control.getInverseKinematics(pose, q))
            tip = fk(after, UR5_DH) @ matrix(robot_config["tcp_offset"]) if len(after) == 6 else None
            if tip is None or np.linalg.norm(tip[:3, 3] - pose[:3]) > 0.005:
                raise SystemExit(f"waypoint {index} is unreachable: {np.round(pose, 3)}")
            jump = float(np.max(np.abs(np.subtract(after, q))))
            if jump > 0.8 or abs(after[2]) < 0.2:
                raise SystemExit(f"waypoint {index}: joint jump {jump:.2f} rad or elbow nearly straight")
            q = after
    write_json(args.work / "plan.json", {
        "made": time.time(), "past_deg": args.past_deg, "hinge": hinge.tolist(), "axis": axis.tolist(),
        "catch_demo_index": int(indices[CATCH_FRAME]), "lift": lift, "swing": swing,
    })
    write_json(args.work / "state.json", {"stage": "planned"})
    print(f"plan saved; {len(poses)} waypoints reachable. Next: lift")


def lift(args, robot_config: dict) -> None:
    planned = read_json(args.work / "plan.json", "run `plan` first")
    state = read_json(args.work / "state.json", "run `plan` first")
    if state["stage"] != "planned":
        raise SystemExit(f"stage is '{state['stage']}', not 'planned'; measure again before another lift")
    with connected(robot_config) as robot:
        check_safe(robot)
        away = np.max(np.abs(np.subtract(robot.get_state().joint_positions_rad, VIEW_Q)))
    if away > 0.02:
        raise SystemExit("the arm is not at the viewing pose; measure again")
    age = (time.time() - planned["made"]) / 60
    confirm(args, f"Lift: catch the rim and raise the lid (plan is {age:.0f} min old; the can must not have moved).")

    done: list = []  # waypoints reached, for `backout`
    with connected(robot_config, gripper=True) as robot:
        robot.set_gripper(1.0)
        for phase in planned["lift"]:
            for frame, pose in zip(phase["frames"], phase["poses"]):
                write_json(args.work / "state.json", {"stage": "lifting", "reached": done})
                guarded_move(robot, [(pose, phase["speed"], 0.0)], phase["force"],
                             robot_config["min_tcp_z_m"], f"{phase['name']} {frame}")
                done.append(pose)
    write_json(args.work / "state.json", {"stage": "lifted", "reached": done})

    color, _, _ = look.capture(robot_config["camera"])
    reference = demo_image(args.demo, planned["catch_demo_index"])
    for image, label in ((reference, "demo"), (color, "now")):
        cv2.putText(image, label, (5, 30), 0, 1, (0, 255, 255), 2)
    cv2.imwrite(str(args.work / "compare.png"), np.hstack([reference, color]))
    print(f"\nLook at {args.work / 'compare.png'} and at the arm.")
    print("Lid resting on the lower finger (dark can interior showing): run `finish`. Missed: run `backout`.")


def finish(args, robot_config: dict) -> None:
    planned = read_json(args.work / "plan.json", "run `plan` first")
    state = read_json(args.work / "state.json", "run `lift` first")
    if state["stage"] not in ("lifted", "swung"):
        raise SystemExit(f"stage is '{state['stage']}'; finish follows a successful lift")
    hinge, axis = np.array(planned["hinge"]), np.array(planned["axis"])
    floor = robot_config["min_tcp_z_m"]
    expected = state["reached"][-1] if state["stage"] == "lifted" else state["pose"]
    released = state.get("released", 0)
    with connected(robot_config) as robot:
        away = np.linalg.norm(np.subtract(robot.get_state().tcp_pose[:3], expected[:3]))
    if away > 0.01:
        raise SystemExit("the arm has moved since the last step; finish by hand")
    if state["stage"] == "lifted":
        what = f"Finish: swing to {planned['past_deg']:.0f} deg past upright, release, return to the viewing pose."
    else:
        what = f"Resume: {RELEASE_STEPS - released} release steps left, then return to the viewing pose."
    confirm(args, what)

    def swung(released: int) -> None:
        with connected(robot_config) as robot:
            pose = list(robot.get_state().tcp_pose)
        write_json(args.work / "state.json", {"stage": "swung", "pose": pose, "released": released})

    def reading(label: str):
        view = grab(robot_config)
        cv2.imwrite(str(args.work / f"{label}.png"), view["color"])
        result = lid_angle(view["pose"], view["depth"], view, hinge, axis)
        if result:
            print(f"  lid: {result[0]:.1f} deg past upright, {result[1]:.3f} m from the hinge")
        else:
            print("  lid: not found in the depth image")
        return result

    if state["stage"] == "lifted":
        swing = planned["swing"]
        blends = [0.012] * (len(swing) - 3) + [0.008, 0.008, 0.0]
        write_json(args.work / "state.json", {"stage": "swinging"})
        with connected(robot_config) as robot:
            guarded_move(robot, [(p, 0.2, b) for p, b in zip(swing, blends)], 110, floor, "swing", accel=0.6)
        swung(0)
        result = reading("swung")
        least = min(3.0, planned["past_deg"] / 2)
        if not args.ignore_lid_check and (result is None or result[0] < least):
            raise SystemExit(
                "the lid does not read as past upright; NOT releasing. Check by eye (see swung.png); "
                "if it is past upright, run `finish --ignore-lid-check`."
            )

    for step in range(released + 1, RELEASE_STEPS + 1):
        with connected(robot_config) as robot:
            m = matrix(robot.get_state().tcp_pose)
            m[:3, 3] -= RELEASE_BACK_M * m[:3, 2] + RELEASE_SIDE_M * m[:3, 0]
            guarded_move(robot, [(to_pose(m), 0.04, 0.0)], 100, floor, f"release {step}", accel=0.2)
        swung(step)
        result = reading("released")
        if not args.ignore_lid_check and (result is None or result[1] > RIM_RADIUS_LIMIT_M):
            raise SystemExit(
                "the rim may be caught on the gripper; stopped. Check by eye (see released.png); "
                "`finish --ignore-lid-check` continues the release."
            )

    with connected(robot_config) as robot:
        check_safe(robot)
        robot.move_joints(VIEW_Q, speed_rad_s=0.25)
    color, _, _ = look.capture(robot_config["camera"])
    cv2.imwrite(str(args.work / "final.png"), color)
    write_json(args.work / "state.json", {"stage": "finished"})
    print(f"done; check by eye that the lid stands open (also {args.work / 'final.png'})")


def backout(args, robot_config: dict) -> None:
    state = read_json(args.work / "state.json", "nothing to back out of")
    if state["stage"] not in ("lifting", "lifted"):
        raise SystemExit(f"stage is '{state['stage']}'; backout only undoes a lift")
    reached = state["reached"]
    if not reached:
        raise SystemExit("the lift had not reached its first waypoint; move the arm by hand or with go_home.py")
    confirm(args, f"Back out: retrace {len(reached)} waypoints of the lift, then return to the viewing pose.")
    with connected(robot_config) as robot:
        for index in range(len(reached) - 1, -1, -1):
            guarded_move(robot, [(reached[index], 0.03, 0.0)], 80, robot_config["min_tcp_z_m"], f"back {index}")
            write_json(args.work / "state.json", {"stage": "lifting", "reached": reached[: index + 1]})
        robot.move_joints(VIEW_Q, speed_rad_s=0.25)
    write_json(args.work / "state.json", {"stage": "backed out"})
    print("backed out; measure again before another attempt")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["measure", "plan", "lift", "finish", "backout"])
    parser.add_argument("--config", default="configs/my-ur5.json")
    parser.add_argument("--demo", type=Path, default=Path("var/ref/open_trashcan_black3"))
    parser.add_argument("--work", type=Path, default=Path("var/trash_lid"), help="Images, picks and plan.")
    parser.add_argument("--past-deg", type=float, default=9.0, help="How far past upright to swing (plan).")
    parser.add_argument("--max-error-px", type=float, default=6.0, help="Largest accepted feature error (plan).")
    parser.add_argument("--ignore-lid-check", action="store_true", help="Release even if the depth check fails.")
    parser.add_argument("--yes", action="store_true", help="Move without asking first.")
    args = parser.parse_args(argv)
    if not 0 <= args.past_deg <= 20:
        parser.error("--past-deg must be between 0 and 20 (the range that has been run)")

    robot_config = RunConfig.from_file(args.config).robot
    steps = {"measure": measure, "plan": plan, "lift": lift, "finish": finish, "backout": backout}
    steps[args.step](args, robot_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
