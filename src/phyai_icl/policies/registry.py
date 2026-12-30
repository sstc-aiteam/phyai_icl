"""Factory for turning a policy config block into a `Policy` instance.

Adding a new VLM: write a `Policy` subclass (see `phyai_icl.policies.base`
and `phyai_icl.policies.gpt.api_backend` for the shape), then add one line
here mapping its config `kind` to a (module, class) pair. Nothing else in
the framework changes.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import Policy

_REGISTRY: dict[str, tuple[str, str]] = {
    "gpt_codex": (".gpt.codex_backend", "GPTCodexPolicy"),
    "gpt_api": (".gpt.api_backend", "GPTApiPolicy"),
    "claude_api": (".claude.api_backend", "ClaudeApiPolicy"),
}


def create_policy(config: dict[str, Any]) -> Policy:
    kind = config.get("kind")
    if kind not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown policy kind {kind!r}; known kinds: {known}")
    module_name, class_name = _REGISTRY[kind]
    module = import_module(module_name, __package__)
    policy_cls = getattr(module, class_name)
    return policy_cls.from_config(config)
