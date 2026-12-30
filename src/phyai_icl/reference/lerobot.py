"""Load keyframes from a LeRobot dataset episode as reference context.

Minimal by design: a fixed number of evenly spaced keyframes (first and
last always included), no gripper-change detection, no stage labeling, no
demo-mode selection. Supports both LeRobot on-disk layouts:

- **v2.0/v2.1**: one parquet file and one video file per episode, under
  `meta/info.json`'s `data_path`/`video_path` templates
  (`.../episode_{episode_index:06d}...`).
- **v3.0**: many episodes packed into shared chunked files. Which file
  holds a given episode, and where its video frames start, comes from
  `meta/episodes/chunk-*/file-*.parquet`; the packed data file is then
  filtered by its own `episode_index` column, and video frames are
  located by timestamp (`row timestamp + episode's video from_timestamp`)
  rather than by a per-episode frame index, since the video file is
  shared across episodes.

Third-party deps (`pandas`, `opencv-python`) are optional (extra
"lerobot") and imported lazily inside the functions that need them, so the
rest of the framework keeps importing and testing fine without them.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import ReferenceEpisode, ReferenceError, ReferenceFrame

_DEFAULT_V2_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
_DEFAULT_V2_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
_DEFAULT_V2_CHUNKS_SIZE = 1000

_DEFAULT_V3_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_DEFAULT_V3_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"

FrameIndexFn = Callable[[dict[str, Any], int], int]


def load_lerobot_episode(config: dict[str, Any]) -> ReferenceEpisode:
    path = config.get("path")
    if not path:
        raise ReferenceError("reference.path is required for kind 'lerobot_episode'")
    root = Path(path)
    episode_index = int(config.get("episode_index", 0))
    num_keyframes = int(config.get("num_keyframes", 6))

    info = _read_info(root)
    camera = config.get("camera") or _default_camera(info)
    codebase_version = str(info.get("codebase_version", "v2.0"))

    if codebase_version.startswith("v3"):
        rows, video_path, frame_index_fn, tasks = _locate_v3_episode(
            root, info, episode_index, camera
        )
    else:
        rows, video_path, frame_index_fn, tasks = _locate_v2_episode(
            root, info, episode_index, camera
        )

    if not rows:
        raise ReferenceError(f"episode {episode_index} has no rows")
    positions = _select_keyframe_positions(len(rows), num_keyframes)
    frames = _extract_frames(video_path, rows, positions, frame_index_fn)

    description = config.get("description") or _default_description(
        root, episode_index, camera, tasks
    )
    return ReferenceEpisode(description=description, frames=frames)


def _default_description(
    root: Path, episode_index: int, camera: str, tasks: list[Any] | None
) -> str:
    base = f"Episode {episode_index} (camera {camera!r}) from LeRobot dataset {root.name}"
    if tasks:
        return f"{base}: {', '.join(str(task) for task in tasks)}"
    return base


def _read_info(root: Path) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise ReferenceError(f"not a LeRobot dataset (missing {info_path})")
    return json.loads(info_path.read_text(encoding="utf-8"))


def _default_camera(info: dict[str, Any]) -> str:
    features = info.get("features", {})
    cameras = sorted(key for key in features if key.startswith("observation.images."))
    if not cameras:
        raise ReferenceError("dataset info.json has no 'observation.images.*' feature")
    return cameras[0]


def _select_keyframe_positions(num_rows: int, num_keyframes: int) -> list[int]:
    if num_keyframes <= 1 or num_rows <= 1:
        return [0]
    count = min(num_keyframes, num_rows)
    positions = {round(i * (num_rows - 1) / (count - 1)) for i in range(count)}
    return sorted(positions)


# --- v2.0/v2.1: one file per episode ----------------------------------------


def _locate_v2_episode(
    root: Path, info: dict[str, Any], episode_index: int, camera: str
) -> tuple[list[dict[str, Any]], Path, FrameIndexFn, None]:
    chunks_size = int(info.get("chunks_size", _DEFAULT_V2_CHUNKS_SIZE))
    episode_chunk = episode_index // chunks_size

    data_path = root / str(info.get("data_path", _DEFAULT_V2_DATA_PATH)).format(
        episode_chunk=episode_chunk, episode_index=episode_index
    )
    video_path = root / str(info.get("video_path", _DEFAULT_V2_VIDEO_PATH)).format(
        episode_chunk=episode_chunk, episode_index=episode_index, video_key=camera
    )
    if not data_path.is_file():
        raise ReferenceError(f"episode data file not found: {data_path}")
    if not video_path.is_file():
        raise ReferenceError(f"episode video file not found: {video_path}")

    rows = _read_parquet_records(data_path)

    def frame_index_fn(row: dict[str, Any], position: int) -> int:
        return int(row.get("frame_index", position))

    return rows, video_path, frame_index_fn, None


# --- v3.0: episodes packed into shared chunked files -------------------------


def _locate_v3_episode(
    root: Path, info: dict[str, Any], episode_index: int, camera: str
) -> tuple[list[dict[str, Any]], Path, FrameIndexFn, list[Any] | None]:
    episode_meta = _find_v3_episode_meta(root, episode_index)

    data_chunk = int(episode_meta["data/chunk_index"])
    data_file = int(episode_meta["data/file_index"])
    data_path = root / str(info.get("data_path", _DEFAULT_V3_DATA_PATH)).format(
        chunk_index=data_chunk, file_index=data_file
    )
    if not data_path.is_file():
        raise ReferenceError(f"episode data file not found: {data_path}")

    video_chunk_key = f"videos/{camera}/chunk_index"
    video_file_key = f"videos/{camera}/file_index"
    if video_chunk_key not in episode_meta or video_file_key not in episode_meta:
        raise ReferenceError(
            f"episode {episode_index} metadata has no video location for camera {camera!r}"
        )
    video_chunk = int(episode_meta[video_chunk_key])
    video_file = int(episode_meta[video_file_key])
    video_path = root / str(info.get("video_path", _DEFAULT_V3_VIDEO_PATH)).format(
        video_key=camera, chunk_index=video_chunk, file_index=video_file
    )
    if not video_path.is_file():
        raise ReferenceError(f"episode video file not found: {video_path}")

    from_timestamp = float(episode_meta.get(f"videos/{camera}/from_timestamp", 0.0))
    fps = _video_fps(info, camera)

    rows = [
        row
        for row in _read_parquet_records(data_path)
        if int(row.get("episode_index", -1)) == episode_index
    ]
    rows.sort(key=lambda row: int(row.get("frame_index", 0)))

    def frame_index_fn(row: dict[str, Any], position: int) -> int:
        return round((float(row.get("timestamp", 0.0)) + from_timestamp) * fps)

    tasks = episode_meta.get("tasks")
    tasks = list(tasks) if tasks is not None else None
    return rows, video_path, frame_index_fn, tasks


def _find_v3_episode_meta(root: Path, episode_index: int) -> dict[str, Any]:
    episodes_dir = root / "meta" / "episodes"
    files = sorted(episodes_dir.rglob("*.parquet"))
    if not files:
        raise ReferenceError(f"no episode metadata files found under {episodes_dir}")
    for file in files:
        for record in _read_parquet_records(file):
            if int(record.get("episode_index", -1)) == episode_index:
                return record
    raise ReferenceError(f"episode {episode_index} not found under {episodes_dir}")


def _video_fps(info: dict[str, Any], camera: str) -> float:
    fps = info.get("fps")
    if fps:
        return float(fps)
    camera_info = info.get("features", {}).get(camera, {}).get("info", {})
    fps = camera_info.get("video.fps")
    if fps:
        return float(fps)
    raise ReferenceError(f"dataset info.json has no fps for camera {camera!r}")


# --- shared parquet/video reading --------------------------------------------


def _read_parquet_records(data_path: Path) -> list[dict[str, Any]]:
    import pandas as pd  # lazy: optional dependency (extra "lerobot")

    return pd.read_parquet(data_path).to_dict("records")


def _extract_frames(
    video_path: Path,
    rows: list[dict[str, Any]],
    positions: list[int],
    frame_index_fn: FrameIndexFn,
) -> list[ReferenceFrame]:
    import cv2  # lazy: optional dependency (extra "lerobot")
    from PIL import Image

    capture = cv2.VideoCapture(str(video_path))
    try:
        frames: list[ReferenceFrame] = []
        for order, position in enumerate(positions):
            row = rows[position]
            frame_index = frame_index_fn(row, position)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = capture.read()
            if not ok:
                raise ReferenceError(f"could not read frame {frame_index} from {video_path}")
            rgb = bgr[:, :, ::-1]  # BGR -> RGB
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
            caption = f"reference frame {order + 1}/{len(positions)} (episode step {position})"
            timestamp = row.get("timestamp")
            if timestamp is not None:
                caption += f", t={float(timestamp):.2f}s"
            frames.append(
                ReferenceFrame(
                    caption=caption,
                    image_jpeg=buffer.getvalue(),
                    state=_as_list(row.get("observation.state")),
                    action=_as_list(row.get("action")),
                )
            )
        return frames
    finally:
        capture.release()


def _as_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [float(v) for v in value]
    except TypeError:
        return None
