"""Loader tests against synthetic LeRobot v2.1- and v3.0-layout episodes.

Skipped unless the optional `lerobot` extra (pandas, opencv) is installed,
matching this project's rule that the dev test suite never requires a
heavy optional dependency to be present.
"""

import json
from typing import Any

import pytest

from phyai_icl.reference import ReferenceError, create_reference
from phyai_icl.reference.lerobot import load_lerobot_episode

pd = pytest.importorskip("pandas")
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _write_dataset(root, *, num_rows=10):
    (root / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "chunks_size": 1000,
        "features": {"observation.images.front": {"dtype": "video"}},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "frame_index": list(range(num_rows)),
            "timestamp": [i / 10 for i in range(num_rows)],
            "observation.state": [[float(i)] * 3 for i in range(num_rows)],
            "action": [[float(i)] * 3 for i in range(num_rows)],
        }
    )
    frame.to_parquet(data_dir / "episode_000000.parquet")

    video_dir = root / "videos" / "chunk-000" / "observation.images.front"
    video_dir.mkdir(parents=True)
    video_path = video_dir / "episode_000000.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (16, 16))
    for i in range(num_rows):
        color = int(255 * i / max(num_rows - 1, 1))
        writer.write(np.full((16, 16, 3), color, dtype="uint8"))
    writer.release()


def test_load_lerobot_episode_selects_keyframes(tmp_path):
    _write_dataset(tmp_path)
    episode = load_lerobot_episode({"path": str(tmp_path), "episode_index": 0, "num_keyframes": 4})
    assert 1 <= len(episode.frames) <= 4
    assert episode.frames[0].state == [0.0, 0.0, 0.0]
    assert episode.frames[0].action == [0.0, 0.0, 0.0]
    assert all(frame.image_jpeg for frame in episode.frames)


def test_load_lerobot_episode_always_includes_first_and_last(tmp_path):
    _write_dataset(tmp_path, num_rows=20)
    episode = load_lerobot_episode({"path": str(tmp_path), "num_keyframes": 5})
    assert episode.frames[0].state == [0.0, 0.0, 0.0]
    assert episode.frames[-1].state == [19.0, 19.0, 19.0]


def test_create_reference_dispatches_to_lerobot_loader(tmp_path):
    _write_dataset(tmp_path)
    episode = create_reference({"kind": "lerobot_episode", "path": str(tmp_path), "num_keyframes": 3})
    assert episode is not None
    assert episode.description


def _write_v3_dataset(root, *, episode_lengths=(10, 8), fps=10, camera="observation.images.front"):
    """A v3-layout dataset: all episodes packed into one shared data file
    and one shared video file, as a real LeRobot v3 dataset does."""
    (root / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": {camera: {"dtype": "video"}},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    columns: dict[str, list[Any]] = {
        "observation.state": [],
        "action": [],
        "timestamp": [],
        "frame_index": [],
        "episode_index": [],
        "index": [],
    }
    global_index = 0
    for episode_index, length in enumerate(episode_lengths):
        for i in range(length):
            value = float(episode_index * 100 + i)
            columns["observation.state"].append([value] * 3)
            columns["action"].append([value] * 3)
            columns["timestamp"].append(i / fps)
            columns["frame_index"].append(i)
            columns["episode_index"].append(episode_index)
            columns["index"].append(global_index)
            global_index += 1
    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    pd.DataFrame(columns).to_parquet(data_dir / "file-000.parquet")

    video_dir = root / "videos" / camera / "chunk-000"
    video_dir.mkdir(parents=True)
    writer = cv2.VideoWriter(
        str(video_dir / "file-000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (16, 16)
    )
    total_frames = sum(episode_lengths)
    for i in range(total_frames):
        color = int(255 * i / max(total_frames - 1, 1))
        writer.write(np.full((16, 16, 3), color, dtype="uint8"))
    writer.release()

    episode_rows = []
    from_timestamp = 0.0
    for episode_index, length in enumerate(episode_lengths):
        to_timestamp = from_timestamp + length / fps
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": ["synthetic task"],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": 0,
                f"videos/{camera}/chunk_index": 0,
                f"videos/{camera}/file_index": 0,
                f"videos/{camera}/from_timestamp": from_timestamp,
                f"videos/{camera}/to_timestamp": to_timestamp,
            }
        )
        from_timestamp = to_timestamp
    episodes_dir = root / "meta" / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    pd.DataFrame(episode_rows).to_parquet(episodes_dir / "file-000.parquet")


def test_load_lerobot_v3_episode_reads_its_slice_of_the_packed_file(tmp_path):
    _write_v3_dataset(tmp_path, episode_lengths=(10, 8))
    episode = load_lerobot_episode({"path": str(tmp_path), "episode_index": 1, "num_keyframes": 3})
    assert episode.description.startswith("Episode 1")
    assert "synthetic task" in episode.description
    assert episode.frames[0].state == [100.0, 100.0, 100.0]
    assert episode.frames[-1].state == [107.0, 107.0, 107.0]


def test_load_lerobot_v3_first_episode_starts_at_zero(tmp_path):
    _write_v3_dataset(tmp_path, episode_lengths=(10, 8))
    episode = load_lerobot_episode({"path": str(tmp_path), "episode_index": 0, "num_keyframes": 3})
    assert episode.frames[0].state == [0.0, 0.0, 0.0]
    assert episode.frames[-1].state == [9.0, 9.0, 9.0]


def test_load_lerobot_v3_rejects_unknown_episode(tmp_path):
    _write_v3_dataset(tmp_path, episode_lengths=(5,))
    with pytest.raises(ReferenceError):
        load_lerobot_episode({"path": str(tmp_path), "episode_index": 7})
