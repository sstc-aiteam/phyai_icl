"""Load keyframes from a pre-compiled demo bundle (`demo.json` + images).

This reads the per-episode bundle produced by a demo-context compiler such
as the reference repo's (schema_version 1: `demo.json` listing `keyframes`,
each with an `images` map, a `state` block, an `action` sample sequence and
a `stage` label, alongside pre-extracted `images/kf-*.jpg` files and a
`conversion.json` for provenance). Unlike `lerobot_episode`, there is no
dataset to decode: the keyframes, images and state are already extracted,
so this loader has no third-party dependency at all.

`action` is intentionally left unset on each `ReferenceFrame`: a bundle's
`action` field is a short sequence of historical samples around the
keyframe, not a single vector, and flattening it here would misrepresent
the data. `state` comes from the keyframe's own `state` block for the
selected camera.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import ReferenceEpisode, ReferenceError, ReferenceFrame


def load_demo_bundle(config: dict[str, Any]) -> ReferenceEpisode:
    path = config.get("path")
    if not path:
        raise ReferenceError("reference.path is required for kind 'demo_bundle'")
    root = Path(path)
    demo_path = root / "demo.json"
    if not demo_path.is_file():
        raise ReferenceError(f"not a demo bundle (missing {demo_path})")
    demo = json.loads(demo_path.read_text(encoding="utf-8"))

    keyframes = demo.get("keyframes") or []
    if not keyframes:
        raise ReferenceError(f"demo bundle has no keyframes: {demo_path}")

    camera = config.get("camera") or _default_camera(keyframes[0])
    num_keyframes = config.get("num_keyframes")
    positions = (
        _select_keyframe_positions(len(keyframes), int(num_keyframes))
        if num_keyframes
        else list(range(len(keyframes)))
    )

    frames = [_load_frame(root, keyframes[position], camera, order, len(positions))
              for order, position in enumerate(positions)]

    description = demo.get("title") or demo.get("summary") or f"Demo bundle {root.name}"
    return ReferenceEpisode(description=description, frames=frames)


def _load_frame(
    root: Path, keyframe: dict[str, Any], camera: str, order: int, total: int
) -> ReferenceFrame:
    image_rel = (keyframe.get("images") or {}).get(camera)
    if not image_rel:
        raise ReferenceError(f"keyframe has no image for camera {camera!r}: {keyframe.get('images')}")
    image_path = root / image_rel
    if not image_path.is_file():
        raise ReferenceError(f"keyframe image not found: {image_path}")

    stage = keyframe.get("stage", "")
    timestamp = keyframe.get("t_s")
    caption = f"reference frame {order + 1}/{total}: {stage}"
    if timestamp is not None:
        caption += f" (t={float(timestamp):.2f}s)"

    state_block = (keyframe.get("state") or {}).get(camera, {})
    return ReferenceFrame(
        caption=caption,
        image_jpeg=image_path.read_bytes(),
        state=_as_list(state_block.get("joint_measured_rad")),
        action=None,
    )


def _default_camera(keyframe: dict[str, Any]) -> str:
    images = keyframe.get("images") or {}
    if not images:
        raise ReferenceError(f"keyframe has no 'images' map: {keyframe}")
    return min(images)


def _select_keyframe_positions(num_rows: int, num_keyframes: int) -> list[int]:
    if num_keyframes <= 1 or num_rows <= 1:
        return [0]
    count = min(num_keyframes, num_rows)
    positions = {round(i * (num_rows - 1) / (count - 1)) for i in range(count)}
    return sorted(positions)


def _as_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [float(v) for v in value]
    except TypeError:
        return None
