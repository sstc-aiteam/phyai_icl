import json

import pytest

from phyai_icl.reference import ReferenceError, create_reference
from phyai_icl.reference.demo_bundle import load_demo_bundle


def _write_bundle(root, *, num_keyframes=6):
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    keyframes = []
    for i in range(num_keyframes):
        image_name = f"kf-{i:02d}-left.jpg"
        (images_dir / image_name).write_bytes(b"not a real jpeg, just bytes " + str(i).encode())
        keyframes.append(
            {
                "t_s": float(i),
                "stage": "start" if i == 0 else ("end" if i == num_keyframes - 1 else "transit"),
                "images": {"left": f"images/{image_name}"},
                "state": {"left": {"joint_measured_rad": [float(i)] * 6}},
                "action": {"kind": "historical_measured_state_sequence", "samples": []},
            }
        )
    (root / "demo.json").write_text(
        json.dumps({"schema_version": 1, "title": "test demo", "keyframes": keyframes})
    )


def test_load_demo_bundle_reads_all_keyframes_by_default(tmp_path):
    _write_bundle(tmp_path, num_keyframes=6)
    episode = load_demo_bundle({"path": str(tmp_path)})
    assert episode.description == "test demo"
    assert len(episode.frames) == 6
    assert episode.frames[0].state == [0.0] * 6
    assert episode.frames[0].action is None
    assert b"0" in episode.frames[0].image_jpeg


def test_load_demo_bundle_subsamples_with_num_keyframes(tmp_path):
    _write_bundle(tmp_path, num_keyframes=20)
    episode = load_demo_bundle({"path": str(tmp_path), "num_keyframes": 5})
    assert len(episode.frames) == 5
    assert episode.frames[0].state == [0.0] * 6
    assert episode.frames[-1].state == [19.0] * 6


def test_load_demo_bundle_requires_path():
    with pytest.raises(ReferenceError):
        load_demo_bundle({})


def test_load_demo_bundle_rejects_missing_bundle(tmp_path):
    with pytest.raises(ReferenceError):
        load_demo_bundle({"path": str(tmp_path / "does-not-exist")})


def test_load_demo_bundle_rejects_empty_keyframes(tmp_path):
    (tmp_path / "demo.json").write_text(json.dumps({"keyframes": []}))
    with pytest.raises(ReferenceError):
        load_demo_bundle({"path": str(tmp_path)})


def test_create_reference_dispatches_to_demo_bundle_loader(tmp_path):
    _write_bundle(tmp_path)
    episode = create_reference({"kind": "demo_bundle", "path": str(tmp_path)})
    assert episode is not None
    assert episode.description == "test demo"
