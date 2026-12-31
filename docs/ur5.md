# UR5 setup

The `ur5` robot kind drives a UR5 (CB3 or e-Series) over `ur_rtde`, with an
optional Robotiq 2F gripper on the controller's TCP port and an optional
RealSense wrist camera.

## Install

```bash
python -m pip install -e '.[ur5]'          # ur_rtde
python -m pip install -e '.[realsense]'    # only if you have a wrist camera
```

`ur_rtde` and `pyrealsense2` are optional extras; the rest of phyai_icl
imports and runs without them (see `MockRobot` for development and tests).

## Before the first run

| Item | Where | Notes |
| --- | --- | --- |
| Robot IP | `configs/robots/ur5.json` → `ip` | Reachable from this machine; the UR pendant shows it under Settings → Network. |
| Pendant | PolyScope | Remote control on, External Control program playing, safety planes and speed limits set. IK/`moveL` acceptance does not prove collision-free motion. |
| Home pose | `home_joints` | A safe joint configuration the arm starts every run from and returns to on `home`. |
| Joint limits | `joint_limits_rad` | Rejected before any `moveJ`/`home`, not just logged. |
| Workspace floor | `min_tcp_z_m` | Any `move_to` target with `pose[2]` below this is rejected before planning. Set it a few millimetres above the working surface. |
| Fingertip offset | `tcp_offset` | Flange-to-fingertip pose `[x, y, z, rx, ry, rz]`. Set as the controller's TCP on connect and restored on close, so `move_to` and `tcp_pose` refer to the fingertips and `min_tcp_z_m` is a fingertip floor. Omit to keep the controller's own TCP. `move_joints` and `home` are not checked against the floor. |
| Camera mounting | `camera.flange_from_camera` | Flange-to-camera pose from a hand-eye calibration. Adds `camera_pose` (base frame) to each observation. |
| Camera intrinsics | `camera.intrinsics` | `{"fx", "fy", "cx", "cy"}` in pixels at the configured resolution. Passed to the policy as `camera_intrinsics`. |
| Gripper | `gripper`, `gripper_port` | Robotiq driver on the controller, default TCP port `63352`. Set `gripper: false` if none is attached; `set_gripper` then always fails loudly instead of silently doing nothing. |
| Camera | `camera` | Omit entirely (or leave `null`) to run without images; the policy still runs, just blind. |

## Check before moving

```bash
python scripts/check_ur5.py <robot-ip>
```

This opens a **receive-only** RTDE connection: it reads robot mode, safety
mode, joint positions and TCP pose, and never uploads a control script or
commands motion. Run it again after any change to cabling, the controller
profile, or the pendant's safety configuration.

```bash
phyai-icl --check --config configs/examples/ur5_gpt_codex.json
```

`--check` goes one step further: it connects the real `UR5Robot` (opening
the RTDE control interface and, if configured, the gripper and camera),
reads one state, and disconnects — without calling a policy or commanding
any motion beyond what `ur_rtde`'s own connection setup does.

## Running

```bash
phyai-icl "pick up the block and place it in the bin" \
  --config configs/examples/ur5_gpt_codex.json   # Codex CLI
phyai-icl "pick up the block and place it in the bin" \
  --config configs/examples/ur5_gpt_api.json     # direct OpenAI API
```

Copy `configs/examples/ur5_gpt_codex.json` or `ur5_gpt_api.json` to a
machine-specific file and fill in `ip`, `home_joints` and `min_tcp_z_m`
before running for real.

## Helper scripts

For measuring a scene and resetting it between runs. They use the same driver
and run config as `phyai-icl` (default `configs/my-ur5.json`).

```bash
python scripts/look.py --out var/look.png --pixel 286,165 --z 0.075   # no motion
python scripts/move_object.py --pick 0.457,0.012,0.0722 --place 0.587,-0.022,0.11
python scripts/go_home.py
```

The last two move the arm and ask for confirmation first (`--yes` skips it).
`move_object.py` checks only the height floor, not obstacles.

### Opening the trash can lid

`open_trash_lid.py` repeats one specific task: lifting the black trash can lid
past upright by replaying a demonstration from `var/ref/open_trashcan_black3`
(not in the repository). It does not query a policy. It needs the `ur5`,
`realsense` and `lerobot` extras.

```bash
python scripts/open_trash_lid.py measure   # moves; then fill in var/trash_lid/picks.json
python scripts/open_trash_lid.py plan      # no motion
python scripts/open_trash_lid.py lift      # moves; then look at var/trash_lid/compare.png
python scripts/open_trash_lid.py finish    # moves; `backout` instead if the rim was missed
```

Keep someone at the emergency stop. The path is checked for reachability and
height, not for obstacles.

## Safety

This is a research control loop talking to a real arm. Verify calibration,
workspace limits, collision behaviour, camera placement and emergency-stop
procedures yourself before energizing a robot. A model's "done"/`give_up`
message and a successful `moveL`/`moveJ` call do not establish that a grasp
or placement actually succeeded — only an operator watching the arm does.
