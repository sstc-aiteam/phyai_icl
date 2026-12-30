# phyai_icl

An in-context VLM policy framework for robot arms: a vision-language model
observes a robot's camera and state, picks one tool call per step from a
small shared catalog (`move_to`, `move_joints`, `set_gripper`, `home`,
`done`, `give_up`), the robot executes it, and the loop repeats until the
model declares the task done or gives up.

- **Robot:** UR5 is the primary, fully-implemented arm (via `ur_rtde` +
  Robotiq). A dependency-free `MockRobot` is included for development and
  tests, and doubles as the reference example for adding another arm.
- **Policy:** GPT is the primary, fully-implemented VLM, with two
  interchangeable backends: the **Codex CLI** (`codex exec`) and the
  **direct OpenAI API** (Chat Completions tool-calling). A **Claude**
  backend (direct Anthropic API) is included as proof the policy seam
  extends past GPT.
- **Extending:** both seams are a single small interface — see
  [`docs/extending.md`](docs/extending.md) for adding a new arm or a new
  VLM (Gemini, a local model, anything else).

## Architecture

```
            Runner (runtime.py)
   ┌──────────────┬──────────────────┐
   │              │                  │
Observation ──▶ Policy.decide() ──▶ ToolCall ──▶ Robot.execute() ──▶ ToolResult
(state, image,     (Codex CLI /                 (move_to, move_joints,
 instruction,       OpenAI API /                 set_gripper, home)
 previous result)   Claude API)
```

`Runner` (`src/phyai_icl/runtime.py`) is the only place the loop lives. It
knows nothing about which robot or which policy is plugged in — both sides
talk only through `phyai_icl.robots.base.Robot` and
`phyai_icl.policies.base.Policy`, and both sides render the one tool
catalog in `phyai_icl.tools.schema`.

## Quick start (no hardware, no API key)

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
phyai-icl --check --config configs/default.json
```

`configs/default.json` uses `MockRobot`, so `--check` works with nothing
installed beyond this package.

## Running against UR5 + GPT

```bash
python -m pip install -e '.[ur5,openai]'      # or '.[ur5]' for the Codex CLI backend
cp configs/examples/ur5_gpt_api.json configs/my-ur5.json   # fill in ip, home_joints, min_tcp_z_m
python scripts/check_ur5.py <robot-ip>                       # read-only safety check
phyai-icl "pick up the block and place it in the bin" --config configs/my-ur5.json
```

See [`docs/ur5.md`](docs/ur5.md) for hardware bring-up and
[`docs/policies.md`](docs/policies.md) for Codex vs. direct-API setup
(including Claude).

A run can optionally show the policy a few reference frames from a past
episode before the live loop starts — see [`docs/reference.md`](docs/reference.md).

## Repository layout

```text
src/phyai_icl/
  runtime.py          the observe -> decide -> act loop (robot/policy-agnostic)
  recording.py        JSON + image run recorder
  config.py           run config loading/validation
  cli.py              `phyai-icl` entry point
  tools/schema.py      the shared tool catalog (single source of truth)
  robots/              Robot interface + MockRobot + UR5Robot
  policies/            Policy interface + GPT (Codex/API) + Claude (API)
  reference/           optional demo-context loaders: raw LeRobot episode or a compiled demo bundle -> keyframes
configs/              robot/policy/reference config snippets and full example run configs
docs/                  UR5 bring-up, policy setup, reference context, extension guide
scripts/check_ur5.py   read-only UR5 connectivity/safety check
scripts/               also: look.py (camera frame + pixel to base point), move_object.py, go_home.py
tests/                 loop, schema, config, reference and MockRobot tests (no hardware/keys needed)
```

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m compileall -q src
```

All tests run against `MockRobot` and a scripted stub policy; none need
hardware, API keys, or the Codex CLI installed.

## Origin and licensing note

This framework's shape (a VLM agent choosing one robot tool per step from a
shared catalog, driven by a run config) follows the general pattern used by
in-context robot-learning research such as *GPT-Policy*
([arXiv:2609.19138](https://arxiv.org/abs/2609.19138)). All code in this
repository is an original implementation written for this project; no
source, prompts or calibration data were copied from that or any other
codebase. No license has been chosen for this repository yet — add one
before sharing or reusing it elsewhere.

## Safety

This drives a real robot arm. Verify calibration, workspace limits,
collision behaviour and emergency-stop procedures yourself before running
against hardware — see [`docs/ur5.md`](docs/ur5.md). A model's `done`
message and a successful motion command do not establish that a task
actually succeeded.
