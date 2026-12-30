"""GPT via direct OpenAI API calls (Chat Completions, function-calling).

Unlike the Codex CLI backend, this one uses the API's own typed
tool-calling and keeps the conversation as a normal `messages` list. It is
also the template every other API-based policy
(`phyai_icl.policies.claude.api_backend`, and any future Gemini or local-VLM
backend behind an OpenAI-compatible endpoint) follows.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from ...reference import ReferenceEpisode
from ...tools import schema
from ..base import Observation, Policy, PolicyError, ToolCall


class GPTApiPolicy(Policy):
    name = "gpt_api"

    def __init__(
        self,
        *,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        max_output_tokens: int = 1024,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._max_output_tokens = max_output_tokens
        self._client: Any = None
        self._messages: list[dict[str, Any]] = []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GPTApiPolicy:
        return cls(
            model=config.get("model", "gpt-4o"),
            api_key=config.get("api_key"),
            base_url=config.get("base_url"),
            max_output_tokens=config.get("max_output_tokens", 1024),
        )

    def start(self, system_prompt: str, *, reference: ReferenceEpisode | None = None) -> None:
        from openai import OpenAI  # lazy: optional dependency

        self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        self._messages = [{"role": "system", "content": system_prompt}]
        if reference is not None:
            self._messages.append(self._reference_message(reference))
            self._messages.append({"role": "assistant", "content": "Reference noted."})

    def decide(self, observation: Observation) -> ToolCall:
        if self._client is None:
            raise PolicyError("policy.start() must be called before decide()")
        self._messages.append(self._user_message(observation))
        response = self._client.chat.completions.create(
            model=self._model,
            messages=self._messages,
            tools=schema.openai_tools(),
            tool_choice="required",
            max_tokens=self._max_output_tokens,
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            raise PolicyError(f"model returned no tool call: {message.content!r}")
        call = tool_calls[0]
        self._messages.append(
            {"role": "assistant", "content": message.content, "tool_calls": [call.model_dump()]}
        )
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except ValueError as exc:
            raise PolicyError(
                f"model returned invalid tool arguments: {call.function.arguments!r}"
            ) from exc
        # Close the tool-call turn immediately so the next request stays
        # valid even though phyai_icl executes the action outside this chat
        # loop (the robot result arrives as a fresh observation, not here).
        self._messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": "acknowledged; result follows in the next observation",
            }
        )
        return ToolCall(name=call.function.name, arguments=arguments)

    def close(self) -> None:
        self._client = None
        self._messages = []

    @staticmethod
    def _user_message(observation: Observation) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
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
        ]
        if observation.image_jpeg is not None:
            encoded = base64.b64encode(observation.image_jpeg).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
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
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
            )
        return {"role": "user", "content": content}
