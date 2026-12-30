import subprocess

from phyai_icl.policies.base import Observation
from phyai_icl.policies.gpt.codex_backend import GPTCodexPolicy


def test_codex_gets_closed_stdin_and_a_separated_prompt(monkeypatch, tmp_path):
    seen = {}

    def run(command, **kwargs):
        seen.update(command=command, **kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    GPTCodexPolicy()._run_codex("the prompt", [tmp_path / "frame.jpg"])
    assert seen["stdin"] == subprocess.DEVNULL
    assert seen["command"][-2:] == ["--", "the prompt"]


def test_prompt_says_when_the_live_frame_is_attached():
    policy = GPTCodexPolicy()
    seen = Observation(instruction="x", step=1, state={}, image_jpeg=b"jpeg", previous_result=None)
    blind = Observation(instruction="x", step=1, state={}, image_jpeg=None, previous_result=None)
    assert "attached as the last image" in policy._render_prompt(seen)
    assert "attached as the last image" not in policy._render_prompt(blind)
