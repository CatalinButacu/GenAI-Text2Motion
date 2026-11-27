# ADR 0008 — Config base file for new runs

**Status:** Accepted (2026-11-27, owner in chat: "draw a line, anything after this moment, is focused on what we replicate from now on").

## Context

Each YAML in `configs/` was complete, with no inheritance. On 2026-11-27 the folder had 59 files and 1,709 lines. A typical generator config had about 26 keys, and 9 to 16 of them differed from `default.yaml`. The data paths changed to the 60 fps HumanML3D folder, and the same 3 lines had to change in 46 files.

Each run already stores its fully resolved config in its run manifest (`app/runtime/run_log.py`, `build_manifest`). So the record of a run does not depend on a complete YAML file.

## Decision

1. A config may start with `base: <path>`. The loader merges the experiment file over the base, section by section. A list replaces the base list.
2. One level only: a base file cannot name a base. A missing base fails. Unknown keys fail as before.
3. `configs/base.yaml` holds seed, device, data, the shared paths and the avatar. It holds no checkpoint paths.
4. Every config created from 2026-11-27 uses `base: configs/base.yaml`. Older files stay complete and unchanged; there is no migration.
5. `scripts/maintenance/show_config.py <file>` prints the merged config.

## Consequences

- A shared change, such as a data path, is one edit for all new runs.
- An experiment file shows only what makes that experiment different, so two twin configs are easy to compare.
- To read the full settings of a new config, run `show_config.py` or open the run manifest.
- A change to `configs/base.yaml` changes every new config that names it. Finished runs keep their record in their manifests.
