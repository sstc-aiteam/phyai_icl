"""Policy abstraction: the one seam every VLM backend implements.

A new VLM policy only needs a subclass of `Policy` that turns one
`Observation` into one `ToolCall` from the shared catalog
(`phyai_icl.tools.schema`). The run loop (`phyai_icl.runtime.Runner`),
recording and robot execution are unaffected by which policy is plugged in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..reference import ReferenceEpisode


class PolicyError(RuntimeError):
    """Raised when a policy backend fails to produce a usable tool call."""


@dataclass
class Observation:
    instruction: str
    step: int
    state: dict[str, Any]
    image_jpeg: bytes | None
    previous_result: dict[str, Any] | None


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


class Policy(ABC):
    """One VLM backend, decoding one `Observation` into one `ToolCall` per step."""

    name: str = "policy"

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> Policy:
        """Build this policy from its config block (the `policy` object in a run config)."""

    @abstractmethod
    def start(self, system_prompt: str, *, reference: ReferenceEpisode | None = None) -> None:
        """Open the session with the fixed system prompt and optional reference context.

        `reference`, when given, is demonstration material (see
        `phyai_icl.reference`) to show once before the live loop's first
        observation — not a per-step input.
        """

    @abstractmethod
    def decide(self, observation: Observation) -> ToolCall:
        """Return exactly one tool call for this observation."""

    @abstractmethod
    def close(self) -> None:
        """Release the session."""
