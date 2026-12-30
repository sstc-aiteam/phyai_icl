"""GPT via the Codex CLI (`codex exec`), run as a subprocess per decision.

The Codex CLI has no custom function-calling schema of its own, so the tool
catalog and the required one-tool-call-per-turn response shape are
described in the system prompt (see `phyai_icl.policies.prompting` and
`phyai_icl.tools.schema.prompt_catalog`), and the reply is parsed as JSON.

Each call resends the running conversation as plain text rather than
relying on Codex's own session-resume flags, so this backend behaves the
same way across Codex CLI versions, at the cost of a growing prompt over a
long run — acceptable for the short, step-budgeted tasks this loop runs.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ...reference import ReferenceEpisode
from ..base import Observation, Policy, PolicyError, ToolCall

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_HISTORY_WINDOW = 20


class GPTCodexPolicy(Policy):
    name = "gpt_codex"

    def __init__(
        self, *, executable: str = "codex", model: str | None = None, timeout_s: float = 180.0
    ) -> None:
        self._executable = executable
        self._model = model
        self._timeout_s = timeout_s
        self._system_prompt = ""
        self._history: list[str] = []
        self._reference: ReferenceEpisode | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GPTCodexPolicy:
        return cls(
            executable=config.get("executable", "codex"),
            model=config.get("model"),
            timeout_s=config.get("timeout_s", 180.0),
        )

    def start(self, system_prompt: str, *, reference: ReferenceEpisode | None = None) -> None:
        self._system_prompt = system_prompt
        self._history = []
        self._reference = reference

    def decide(self, observation: Observation) -> ToolCall:
        prompt = self._render_prompt(observation)
        images = [frame.image_jpeg for frame in (self._reference.frames if self._reference else [])]
        if observation.image_jpeg is not None:
            images.append(observation.image_jpeg)
        image_paths = self._write_temp_images(images)
        try:
            raw_output = self._run_codex(prompt, image_paths)
        finally:
            for image_path in image_paths:
                image_path.unlink(missing_ok=True)
        call = self._parse_tool_call(raw_output)
        self._history.append(f"Observation: {self._observation_text(observation)}")
        self._history.append(
            f"Decision: {json.dumps({'name': call.name, 'arguments': call.arguments}, ensure_ascii=False)}"
        )
        return call

    def close(self) -> None:
        self._history = []
        self._reference = None

    def _render_prompt(self, observation: Observation) -> str:
        parts = [self._system_prompt]
        if self._reference is not None:
            parts.append("Reference episode:\n" + self._reference_text(self._reference))
        if self._history:
            parts.append("Conversation so far:\n" + "\n".join(self._history[-_HISTORY_WINDOW:]))
        parts.append(f"New observation: {self._observation_text(observation)}")
        if observation.image_jpeg is not None:
            # Say so: the history above is text only, which reads as "no camera".
            parts.append(
                "The live camera frame for this new observation is attached as the last image. "
                "Images from earlier steps are not resent."
            )
        parts.append(
            'Respond with exactly one JSON object: {"name": "...", "arguments": {...}}. No other text.'
        )
        return "\n\n".join(parts)

    @staticmethod
    def _reference_text(reference: ReferenceEpisode) -> str:
        lines = [reference.description]
        for index, frame in enumerate(reference.frames):
            lines.append(
                f"- image {index + 1}: {frame.caption} state={frame.state} action={frame.action}"
            )
        lines.append(
            f"(The first {len(reference.frames)} attached image(s) are these reference frames, "
            "in order; the live camera observation, if any, is the last attached image.)"
        )
        return "\n".join(lines)

    @staticmethod
    def _observation_text(observation: Observation) -> str:
        return json.dumps(
            {
                "step": observation.step,
                "state": observation.state,
                "previous_result": observation.previous_result,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _write_temp_images(jpegs: list[bytes]) -> list[Path]:
        paths = []
        for jpeg in jpegs:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
                handle.write(jpeg)
            paths.append(Path(handle.name))
        return paths

    def _run_codex(self, prompt: str, image_paths: list[Path]) -> str:
        command = [self._executable, "exec", "--json"]
        if self._model:
            command += ["--model", self._model]
        for image_path in image_paths:
            command += ["--image", str(image_path)]
        # "--" stops the variadic --image from taking the prompt as another file.
        command += ["--", prompt]
        try:
            # codex exec appends piped stdin to the prompt, so it waits for EOF
            # forever if it inherits a stream the caller never closes.
            completed = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise PolicyError(f"codex executable not found: {self._executable!r}") from exc
        except subprocess.TimeoutExpired as exc:
            raise PolicyError(f"codex exec timed out after {self._timeout_s}s") from exc
        if completed.returncode != 0:
            raise PolicyError(f"codex exec exited {completed.returncode}: {completed.stderr.strip()}")
        return completed.stdout

    @staticmethod
    def _parse_tool_call(raw_output: str) -> ToolCall:
        texts = []
        for line in raw_output.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            text = GPTCodexPolicy._extract_text(event)
            if text:
                texts.append(text)
        search_space = "\n".join(texts) if texts else raw_output
        match = None
        for match in _JSON_OBJECT_RE.finditer(search_space):
            pass  # keep the last match: the model's final answer, not an echoed schema
        if match is None:
            raise PolicyError(f"codex exec produced no JSON tool call:\n{raw_output[-2000:]}")
        try:
            payload = json.loads(match.group(0))
        except ValueError as exc:
            raise PolicyError(f"codex exec produced invalid JSON: {match.group(0)!r}") from exc
        name = payload.get("name")
        if not isinstance(name, str):
            raise PolicyError(f"codex exec tool call is missing 'name': {payload!r}")
        return ToolCall(name=name, arguments=dict(payload.get("arguments") or {}))

    @staticmethod
    def _extract_text(event: dict[str, Any]) -> str | None:
        # Codex's --json event stream nests message text under a few
        # possible shapes across versions; take whichever text-ish field is
        # present, recursing once into a nested "item" if that is the shape.
        for key in ("text", "content", "message"):
            value = event.get(key)
            if isinstance(value, str):
                return value
        item = event.get("item")
        if isinstance(item, dict):
            return GPTCodexPolicy._extract_text(item)
        return None
