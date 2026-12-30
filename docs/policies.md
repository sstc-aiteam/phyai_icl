# GPT, Codex and Claude setup

There are two GPT backends and one extra VLM, selected by `policy.kind` in
a run config.

## GPT via the Codex CLI (`gpt_codex`)

```json
{"kind": "gpt_codex", "executable": "codex", "model": null, "timeout_s": 180}
```

- Install and authenticate the [Codex CLI](https://github.com/openai/codex)
  yourself; credentials stay outside this repository.
- `model: null` uses Codex's own default model; set it to pick a specific
  one.
- Each decision runs `codex exec --json` as a fresh subprocess. This
  backend resends the running conversation as plain text each call instead
  of relying on Codex's session-resume flags, so it behaves the same way
  across Codex CLI versions — at the cost of a growing prompt on a very
  long run. `timeout_s` bounds each subprocess call.
- No API key is read from the config; whatever the `codex` CLI itself is
  authenticated with is what runs.

## GPT via the direct OpenAI API (`gpt_api`)

```json
{"kind": "gpt_api", "model": "gpt-4o", "api_key": null, "base_url": null, "max_output_tokens": 1024}
```

- `api_key: null` reads `OPENAI_API_KEY` from the environment (the
  `openai` package's own default); set a string here only to override it
  per-config.
- `base_url: null` talks to the real OpenAI API. Point it at any
  OpenAI-compatible endpoint (a local vLLM/Ollama server, for example) to
  run a different model through the exact same backend — this is the
  template for a "local VLM" policy; see `docs/extending.md`.
- Uses Chat Completions' native tool-calling (`tools=[...]`,
  `tool_choice="required"`), so there is no prompt-side JSON parsing to get
  wrong.

Install with: `python -m pip install -e '.[openai]'`.

## Claude via the direct Anthropic API (`claude_api`)

```json
{"kind": "claude_api", "model": "claude-sonnet-5-6", "api_key": null, "max_output_tokens": 1024}
```

- `api_key: null` reads `ANTHROPIC_API_KEY` from the environment.
- Uses the Messages API's native tool use
  (`tools=[...]`, `tool_choice={"type": "any"}`).
- This backend exists mainly to prove the policy seam works for a second
  vendor; see `src/phyai_icl/policies/claude/api_backend.py` and
  `docs/extending.md` for the pattern to follow for Gemini or another VLM.

Install with: `python -m pip install -e '.[anthropic]'`.

## Choosing a backend

- **Codex CLI** needs no API key in this repo's config and reuses whatever
  authentication/billing the `codex` CLI already has, but adds subprocess
  and CLI-parsing overhead and has no native image/tool-calling support.
- **Direct API calls** (OpenAI or Anthropic) are faster per step, use
  native tool-calling and image inputs, and need an API key either in the
  environment or the config — but bill directly against that key rather
  than through whatever the CLI tool is wired to.
