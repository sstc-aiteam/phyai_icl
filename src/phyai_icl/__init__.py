"""phyai_icl: an in-context VLM policy framework for robot arms.

UR5 is the primary robot and GPT (via the Codex CLI or the OpenAI API) is
the primary policy; both are implemented against the small `Robot` and
`Policy` interfaces in `phyai_icl.robots.base` and `phyai_icl.policies.base`,
so a new arm or a new VLM only has to implement that one interface each.
"""

__version__ = "0.1.0"
