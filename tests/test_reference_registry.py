import pytest

from phyai_icl.reference import ReferenceError, create_reference
from phyai_icl.reference.lerobot import load_lerobot_episode


def test_create_reference_returns_none_without_config():
    assert create_reference(None) is None


def test_create_reference_rejects_unknown_kind():
    with pytest.raises(ReferenceError):
        create_reference({"kind": "nope"})


def test_load_lerobot_episode_requires_path():
    with pytest.raises(ReferenceError):
        load_lerobot_episode({})


def test_load_lerobot_episode_rejects_missing_dataset(tmp_path):
    with pytest.raises(ReferenceError):
        load_lerobot_episode({"path": str(tmp_path / "does-not-exist")})


def test_load_lerobot_episode_rejects_dataset_without_camera_feature(tmp_path):
    import json

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "features": {}}))
    with pytest.raises(ReferenceError):
        load_lerobot_episode({"path": str(tmp_path)})
