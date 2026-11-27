# ADR 0008 — Config base file and role parts for new runs

**Status:** Accepted (2026-11-27, owner in chat: "draw a line, anything after this moment, is focused on what we replicate from now on").

## Context

Each YAML in `configs/` was complete, with no inheritance. On 2026-11-27 the folder had 59 files and 1,709 lines. A typical generator config had about 26 keys, and 9 to 16 of them differed from `default.yaml`. The data paths changed to the 60 fps HumanML3D folder, and the same 3 lines had to change in 46 files.

Each run already stores its fully resolved config in its run manifest (`app/runtime/run_log.py`, `build_manifest`). So the record of a run does not depend on a complete YAML file.

## Decision

1. `configs/base.yaml` holds seed, device, data, the shared paths and the avatar. It holds no checkpoint paths.
2. A run from 2026-11-27 passes `--parts <role>/<name> ...` instead of `--config`. The roles are `data`, `tokenizer` (with `rvq_baseline`), `generator` (with `text_encoder`) and `train`; each has a folder in `configs/parts/`.
3. A part may set only the sections of its role. Two parts of one role fail. `--config` with `--parts` fails. Unknown keys fail as before. Sections merge key by key; a list replaces the base list.
4. The CLI (`app/config/parts.py`) writes the merged config to `runs/configs/parts_<hash>.yaml` and passes it on as `--config`. Every stage, the service and the overfit gate keep reading one config file. The name follows the content, so the workflow cache sees a changed part.
5. Older configs stay complete and unchanged, and load with `--config`; there is no migration.
6. `scripts/maintenance/show_config.py --parts ...` prints the merged config.

The first version of this ADR (same day) used a `base:` key inside each experiment file. The owner chose a base that is always loaded plus role parts on the command line instead; the `base:` key was removed before any config used it.

## Consequences

- A shared change, such as a data path, is one edit for all new runs.
- A run is named by its parts, so two runs are easy to compare, and both twins always share the same parts.
- To read the full settings of a run, run `show_config.py` or open the run manifest.
- A change to `configs/base.yaml` changes every new run. Finished runs keep their record in their manifests.
