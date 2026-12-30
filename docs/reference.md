# Reference context (optional)

A run can show the policy a demonstration once, before the live loop's
first observation: a few example frames from a past episode, captioned,
so the model has some in-context grounding for the task beyond the text
instruction. This is entirely optional — omit `reference` from the run
config and nothing changes.

It is deliberately minimal. The original reference repo this project's
architecture is inspired by had an elaborate multi-mode demo-context
compiler (keyframe selection with gripper-change detection, stage
labeling, `auto`/`video`/`video+action` mode selection, five different
context types — human video, robot video, target image, self history,
human-robot interaction). None of that is here. What's here: pick N
evenly spaced frames from one episode and show them to the model as-is.
See `docs/extending.md` for how to add a fuller version, or a different
source, later.

There are two built-in sources, for two different things you might have on
disk: a raw LeRobot dataset (`lerobot_episode`), or an already-compiled demo
bundle (`demo_bundle`) such as the ones a demo-context compiler like the
reference repo's produces.

## `lerobot_episode`: a raw LeRobot dataset

Reads one episode out of a [LeRobot](https://github.com/huggingface/lerobot)
dataset on disk. Both on-disk layouts are supported, detected from
`meta/info.json`'s `codebase_version`:

- **v2.0/v2.1** — one parquet file and one video file per episode.
- **v3.0** — many episodes packed into shared chunked files. Which file
  holds a given episode, and where its video frames start, is looked up
  from `meta/episodes/chunk-*/file-*.parquet`; the packed data file is
  then filtered by its own `episode_index` column, and video frames are
  located by timestamp (`row timestamp + that episode's recorded video
  `from_timestamp``) rather than a per-episode frame index, since the
  video file is shared across episodes. The episode's `tasks` list, if
  present in its metadata, is folded into the default `description`.

Install the extra:

```bash
pip install -e '.[lerobot]'   # pandas, pyarrow, opencv-python-headless
```

Config (the `reference` block in a run config, see
`configs/reference/lerobot_episode.json` and
`configs/examples/ur5_gpt_api_with_reference.json`):

```json
{
  "kind": "lerobot_episode",
  "path": "/path/to/dataset_root",
  "episode_index": 0,
  "num_keyframes": 6,
  "camera": null,
  "description": null
}
```

- `path` — the dataset root (the directory containing `meta/`, `data/`,
  `videos/`). Required.
- `episode_index` — which episode to read. Default `0`.
- `num_keyframes` — how many frames to extract, evenly spaced across the
  episode (first and last frame are always included). Default `6`.
- `camera` — which `observation.images.<name>` feature to read frames
  from. Default: the first camera feature found in `meta/info.json`,
  sorted by name.
- `description` — free text shown to the model alongside the frames.
  Default: `"Episode <index> (camera '<camera>') from LeRobot dataset
  <path.name>"`.

Each extracted frame also carries `observation.state`/`action` from the
dataset's parquet row, if present, and is captioned with its position and
timestamp (e.g. `reference frame 3/6 (episode step 41), t=4.10s`).

## `demo_bundle`: an already-compiled demo

Some tools compile a raw dataset episode into a self-contained bundle
before you ever see it: a `demo.json` (schema_version 1) listing
`keyframes`, each with an `images` map (camera name -> JPEG path), a
`state` block, a `stage` label and a timestamp, plus the pre-extracted
`images/kf-*.jpg` files themselves. The reference repo this project's
architecture is inspired by produces exactly this. If you have the raw
dataset `demo.json.source` points at, `lerobot_episode` now reads it
directly (v2.x and v3.0 both); use `demo_bundle` instead when you only
have the already-compiled bundle, or specifically want its pre-selected
keyframes/stage labels rather than evenly spaced ones. No extra dependency
is needed for `demo_bundle` either way, since nothing is decoded, only
read:

```json
{
  "kind": "demo_bundle",
  "path": "/path/to/episode-0000",
  "camera": null,
  "num_keyframes": null
}
```

- `path` — the episode directory (containing `demo.json` and `images/`).
  Required.
- `camera` — which key of each keyframe's `images` map to use. Default:
  the first one found, sorted by name (e.g. `"left"`).
- `num_keyframes` — if set, evenly subsample this many of the bundle's own
  keyframes (first/last always included); default: use every keyframe the
  bundle already has.
- `description` comes from the bundle's own `title`, falling back to
  `summary`.

Each frame's `state` comes from the keyframe's own `state` block for the
selected camera (`joint_measured_rad`). `action` is left unset: a bundle's
`action` field is a short sequence of historical samples around the
keyframe, not one vector, and flattening it here would misrepresent it.

## How each backend uses it

`Runner` loads the reference once per run (via `create_reference`) and
passes it to `Policy.start(system_prompt, reference=...)`, not into the
per-step `Observation` — it is static context, shown once, not re-sent
every step (except the Codex backend, see below).

- **`gpt_api` / `claude_api`** — one extra user turn before the live loop,
  containing a short text note plus each frame as a captioned image, and a
  synthetic assistant turn acknowledging it (so role alternation to the
  Anthropic API stays valid). This costs input tokens once per run.
- **`gpt_codex`** — the Codex CLI has no persistent session here (see
  `docs/policies.md`), so the reference text (description + per-frame
  captions/state/action) is included in the prompt it resends every step,
  and the reference images are passed via repeated `--image` flags
  alongside the live camera frame, with a note in the prompt saying which
  attached images are reference vs. live. This repeats the reference cost
  every step — fine for the short, step-budgeted tasks this loop runs, but
  worth knowing if you're watching API spend on a long run.

## What it does not do

- No automatic keyframe selection by gripper state or motion — just even
  spacing.
- No video-vs-image mode switching; frames are always extracted as still
  images.
- No support for more than one reference episode, or non-LeRobot sources,
  without writing a new loader (see `docs/extending.md`).
