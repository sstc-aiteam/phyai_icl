"""Claude via direct Anthropic API calls (Messages API, tool use).

This exists to prove the policy seam works for a second VLM: it mirrors
`phyai_icl.policies.gpt.api_backend` closely, but against the Anthropic
Messages API's own tool-use and image-block conventions, and against its
stricter requirement that `user`/`assistant` turns alternate (so the
pending tool result is folded into the *next* user turn rather than
appended as a turn of its own). Adding Gemini or a local VLM behind an
OpenAI-compatible endpoint should follow the GPT template instead; adding
another Anthropic-shaped backend should follow this one.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from ...reference import ReferenceEpisode
from ...tools import schema
from ..base import Observation, Policy, PolicyError, ToolCall


class ClaudeApiPolicy(Policy):
    name = "claude_api"

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-5-6",
        api_key: str | None = None,
        max_output_tokens: int = 1024,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._max_output_tokens = max_output_tokens
        self._client: Any = None
        self._system_prompt = ""
        self._messages: list[dict[str, Any]] = []
        self._pending_tool_use_id: str | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ClaudeApiPolicy:
        return cls(
            model=config.get("model", "claude-sonnet-5-6"),
            api_key=config.get("api_key"),
            max_output_tokens=config.get("max_output_tokens", 1024),
        )

    def start(self, system_prompt: str, *, reference: ReferenceEpisode | None = None) -> None:
        from anthropic import Anthropic  # lazy: optional dependency

        self._client = Anthropic(api_key=self._api_key)
        self._system_prompt = system_prompt
        self._messages = []
        self._pending_tool_use_id = None
        if reference is not None:
            # A plain user/assistant pair, closed before the live loop's
            # first user turn, so role alternation stays valid throughout.
            self._messages.append(self._reference_message(reference))
            self._messages.append({"role": "assistant", "content": "Reference noted."})

    def decide(self, observation: Observation) -> ToolCall:
        if self._client is None:
            raise PolicyError("policy.start() must be called before decide()")
        self._messages.append(self._user_message(observation))
        response = self._client.messages.create(
            model=self._model,
            system=self._system_prompt,
            messages=self._messages,
            tools=schema.anthropic_tools(),
            tool_choice={"type": "any"},
            max_tokens=self._max_output_tokens,
        )
        self._messages.append({"role": "assistant", "content": response.content})
        tool_use = next((block for block in response.content if block.type == "tool_use"), None)
        if tool_use is None:
            text = next((block.text for block in response.content if block.type == "text"), "")
            raise PolicyError(f"model returned no tool use: {text!r}")
        self._pending_tool_use_id = tool_use.id
        return ToolCall(name=tool_use.name, arguments=dict(tool_use.input or {}))

    def close(self) -> None:
        self._client = None
        self._messages = []
        self._pending_tool_use_id = None

    def _user_message(self, observation: Observation) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if self._pending_tool_use_id is not None:
            # The previous turn's tool_use must be closed by a tool_result in
            # the next user turn, folded in here rather than sent as its own
            # message, since the API requires strictly alternating roles.
            content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": self._pending_tool_use_id,
                    "content": "acknowledged; result follows in this observation",
                }
            )
            self._pending_tool_use_id = None
        content.append(
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "step": observation.step,
                        "instruction": observation.instruction,
                        "state": observation.state,
                        "previous_result": observation.previous_result,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        if observation.image_jpeg is not None:
            encoded = base64.b64encode(observation.image_jpeg).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded},
                }
            )
        return {"role": "user", "content": content}

    @staticmethod
    def _reference_message(reference: ReferenceEpisode) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Reference episode (not the live robot): {reference.description}. "
                    "The following images are example frames, in order, for context only."
                ),
            }
        ]
        for frame in reference.frames:
            content.append({"type": "text", "text": frame.caption})
            encoded = base64.b64encode(frame.image_jpeg).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded},
                }
            )
        return {"role": "user", "content": content}
