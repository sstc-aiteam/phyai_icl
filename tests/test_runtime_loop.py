from phyai_icl.policies.base import Observation, Policy, ToolCall
from phyai_icl.recording import RunRecorder
from phyai_icl.robots.mock import MockRobot
from phyai_icl.runtime import Runner


class ScriptedPolicy(Policy):
    """A fixed sequence of decisions, used to drive the loop in tests."""

    name = "scripted"

    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = list(calls)
        self.started = False
        self.received_reference = None

    @classmethod
    def from_config(cls, config):  # pragma: no cover - not exercised via the registry here
        raise NotImplementedError

    def start(self, system_prompt: str, *, reference=None) -> None:
        self.started = True
        self.received_reference = reference

    def decide(self, observation: Observation) -> ToolCall:
        return self._calls.pop(0)

    def close(self) -> None:
        self.started = False


def test_runner_stops_on_done():
    robot = MockRobot()
    policy = ScriptedPolicy(
        [
            ToolCall("move_joints", {"positions": [0.0] * 6, "note": "reposition"}),
            ToolCall("set_gripper", {"position": 0.0, "note": "close"}),
            ToolCall("done", {"summary": "grasped"}),
        ]
    )
    runner = Runner(robot, policy, max_steps=10)
    result = runner.run("pick up the block")
    assert result.outcome == "done"
    assert result.steps == 3
    assert policy.started is False  # closed after the run


def test_runner_stops_on_give_up():
    robot = MockRobot()
    policy = ScriptedPolicy([ToolCall("give_up", {"reason": "unreachable"})])
    runner = Runner(robot, policy, max_steps=10)
    result = runner.run("pick up the block")
    assert result.outcome == "give_up"
    assert result.steps == 1


def test_runner_exhausts_step_budget():
    robot = MockRobot()
    policy = ScriptedPolicy([ToolCall("home", {"note": "wait"}) for _ in range(3)])
    runner = Runner(robot, policy, max_steps=3)
    result = runner.run("pick up the block")
    assert result.outcome == "step_budget_exhausted"
    assert result.steps == 3


def test_runner_recovers_from_a_rejected_action():
    robot = MockRobot(min_tcp_z_m=0.05)
    policy = ScriptedPolicy(
        [
            ToolCall("move_to", {"pose": [0.3, 0.0, 0.0, 0, 3.1416, 0], "note": "too low"}),
            ToolCall("done", {"summary": "gave up on that move but finished anyway"}),
        ]
    )
    runner = Runner(robot, policy, max_steps=10)
    result = runner.run("pick up the block")
    assert result.outcome == "done"
    assert result.steps == 2


def test_runner_passes_reference_to_policy_start():
    from phyai_icl.reference import ReferenceEpisode, ReferenceFrame

    robot = MockRobot()
    policy = ScriptedPolicy([ToolCall("done", {"summary": "ok"})])
    reference = ReferenceEpisode(
        description="example pick", frames=[ReferenceFrame(caption="frame 1", image_jpeg=b"x")]
    )
    runner = Runner(robot, policy, max_steps=5, reference=reference)
    runner.run("pick up the block")
    assert policy.received_reference is reference


def test_runner_records_a_transcript(tmp_path):
    robot = MockRobot()
    policy = ScriptedPolicy([ToolCall("done", {"summary": "ok"})])
    recorder = RunRecorder(tmp_path, robot_name=robot.name, policy_name=policy.name)
    runner = Runner(robot, policy, recorder, max_steps=5)
    runner.run("pick up the block")
    transcript = recorder.run_dir / "transcript.jsonl"
    assert transcript.exists()
    assert transcript.read_text().strip() != ""
