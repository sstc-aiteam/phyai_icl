# Extending phyai_icl

phyai_icl has exactly two seams. Everything else — the run loop, recording,
prompting, config loading, the CLI — is shared and does not change when you
add a robot or a policy. There is also one optional, orthogonal piece:
reference context, which is independent of both seams and covered last.

## Add a new robot arm

1. Read `src/phyai_icl/robots/base.py`. A robot implements `connect`,
   `close`, `get_state`, `capture_image`, `home`, `move_to`, `move_joints`,
   `set_gripper`, and a `from_config` classmethod. `Robot.execute()` is
   already implemented on the base class and dispatches the shared tool
   catalog to these methods — you do not override it.
2. Look at `src/phyai_icl/robots/mock.py` for the simplest possible
   implementation (no hardware, no kinematics) and
   `src/phyai_icl/robots/ur5/driver.py` for a real one (via `ur_rtde`).
3. Put your driver under `src/phyai_icl/robots/<name>/`. Keep any
   third-party SDK import inside a method (`connect`, `open`, ...), not at
   module top level, so the rest of the framework keeps importing and
   testing fine without that SDK installed.
4. Register it in `src/phyai_icl/robots/registry.py`:
   ```python
   _REGISTRY["your_arm"] = (".your_arm.driver", "YourArmRobot")
   ```
5. Add a config snippet under `configs/robots/your_arm.json` with a `kind`
   field matching the registry key.

Every existing policy (Codex, OpenAI API, Claude API) now works with your
arm unchanged, because policies only ever see `Observation`/`ToolCall`
objects built from the shared tool catalog.

## Add a new VLM policy

1. Read `src/phyai_icl/policies/base.py`. A policy implements `start`,
   `decide`, `close`, and a `from_config` classmethod. `decide` takes one
   `Observation` (instruction, step, robot state, optional camera JPEG,
   previous tool result) and returns one `ToolCall` (`name` + `arguments`).
2. For an API with OpenAI-style function-calling (a local VLM behind an
   OpenAI-compatible server, for example), copy the shape of
   `src/phyai_icl/policies/gpt/api_backend.py` — it already renders the
   shared tool catalog via `phyai_icl.tools.schema.openai_tools()` and
   builds the image content block; usually only the client construction and
   model name need to change. A local VLM is normally just this file with
   `base_url` pointed at the local server and no API key required.
3. For an API with its own tool-use conventions (Gemini, say), copy the
   shape of `src/phyai_icl/policies/claude/api_backend.py` instead, and
   render the catalog with a new `phyai_icl.tools.schema.<vendor>_tools()`
   function alongside the existing `openai_tools()`/`anthropic_tools()`.
4. For a CLI-driven agent (like Codex), see
   `src/phyai_icl/policies/gpt/codex_backend.py`: there is no typed
   tool-calling, so the catalog is described in the prompt
   (`phyai_icl.tools.schema.prompt_catalog()`) and the reply is parsed as
   JSON.
5. Register it in `src/phyai_icl/policies/registry.py`:
   ```python
   _REGISTRY["your_vlm"] = (".your_vlm.api_backend", "YourVlmPolicy")
   ```
6. Add a config snippet under `configs/policies/your_vlm.json`.

Every existing robot (UR5, Mock) now works with your VLM unchanged, for the
same reason in reverse: robots only ever see tool names and arguments from
the shared catalog, never which policy produced them.

## Add a tool

Edit `src/phyai_icl/tools/schema.py` only: add a `ToolSpec` to `TOOLS`. It
is automatically rendered into the OpenAI tool list, the Anthropic tool
list, and the Codex prompt text. If the tool is not terminal (like `done`/
`give_up`), also add a branch to `Robot.execute()` in
`src/phyai_icl/robots/base.py` and a matching method on every robot.

## Add reference context

A run can optionally show the policy a demonstration before the live loop
starts — see `src/phyai_icl/reference/__init__.py` (`ReferenceEpisode`,
`ReferenceFrame`) and `docs/reference.md` for how to use the two built-in
sources, `lerobot_episode` (a raw LeRobot v2.x or v3.0 dataset) and `demo_bundle`
(an already-compiled `demo.json` + keyframe-image bundle, which needs no
third-party dependency since nothing is decoded).

This is the minimal counterpart to the original reference repo's
demo-context compiler: a fixed number of evenly spaced keyframes from one
episode, no gripper-change detection, no stage labeling, no `auto`/`video`/
`video+action` mode selection, and no mixing of multiple context types
(human video, target image, self history, ...). If you want one of those,
add it as a new `kind` the same way a robot or policy is added:

1. Write a loader function `your_source(config: dict) -> ReferenceEpisode`
   under `src/phyai_icl/reference/your_source.py`, lazily importing any
   heavy third-party dependency inside it (see `lerobot.py`'s `pandas`/
   `cv2` imports for the pattern).
2. Register it in `src/phyai_icl/reference/__init__.py`:
   ```python
   _REGISTRY["your_kind"] = (".your_source", "your_source")
   ```
3. Add a config snippet under `configs/reference/your_kind.json`.

Every policy backend already renders `ReferenceEpisode.frames` as extra
images plus captions before the live loop's first observation (see each
backend's `start()`/`_reference_message()`), so a new reference source
needs no changes there.
