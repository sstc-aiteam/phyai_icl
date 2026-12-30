import json

import pytest

from phyai_icl.config import RunConfig


def test_from_dict_rejects_missing_robot_kind():
    with pytest.raises(ValueError):
        RunConfig.from_dict({"policy": {"kind": "gpt_api"}})


def test_from_dict_rejects_missing_policy_kind():
    with pytest.raises(ValueError):
        RunConfig.from_dict({"robot": {"kind": "mock"}})


def test_from_dict_applies_defaults():
    config = RunConfig.from_dict({"robot": {"kind": "mock"}, "policy": {"kind": "gpt_api"}})
    assert config.max_steps == 30
    assert config.record_dir is None


def test_from_dict_defaults_reference_to_none():
    config = RunConfig.from_dict({"robot": {"kind": "mock"}, "policy": {"kind": "gpt_api"}})
    assert config.reference is None


def test_from_dict_accepts_reference():
    config = RunConfig.from_dict(
        {
            "robot": {"kind": "mock"},
            "policy": {"kind": "gpt_api"},
            "reference": {"kind": "lerobot_episode", "path": "x"},
        }
    )
    assert config.reference == {"kind": "lerobot_episode", "path": "x"}


def test_from_dict_rejects_reference_without_kind():
    with pytest.raises(ValueError):
        RunConfig.from_dict(
            {
                "robot": {"kind": "mock"},
                "policy": {"kind": "gpt_api"},
                "reference": {"path": "x"},
            }
        )


def test_from_file_round_trips(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps({"robot": {"kind": "mock"}, "policy": {"kind": "gpt_api"}, "max_steps": 5})
    )
    config = RunConfig.from_file(path)
    assert config.max_steps == 5
    assert config.robot == {"kind": "mock"}
