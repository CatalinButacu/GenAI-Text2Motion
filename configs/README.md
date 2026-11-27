# configs/ -- layout

## From 2026-11-27: base file plus small experiment files

A new config starts with `base: configs/base.yaml` and holds only what differs: usually the
`tokenizer`, `generator` and `train` sections. `configs/base.yaml` holds what every new run shares:
seed, device, data, the shared paths and the avatar. Checkpoint paths stay out of the base; a twin run
names its files with `--run_name` and `--tokenizer_ckpt`.

```yaml
base: configs/base.yaml
generator:
  d_model: 320
  mamba_n_layers: 15
```

- One level only: a base file cannot name a base of its own. Sections merge key by key; a list
  replaces the base list. Unknown keys fail, as before.
- `python scripts/maintenance/show_config.py <file>` prints the merged config.
- Each run stores its fully merged config in its run manifest, so a later change to the base does
  not change the record of a finished run.
- Files from before 2026-11-27 are complete files without `base:`. They stay as they are and load
  as before (ADR 0008).

## Before 2026-11-27

Sorted into subfolders by role (2026-06-29). All path references in scripts/src/deploy/paper were
updated to match. Base configs stay at the root.

```
configs/
  default.yaml              base config; each experiment file is complete on its own (no inheritance)
  aws.yaml                  cloud run config (relative paths, portable for the g5 launch)
  generator/               Contribution B
    gen_pilot_fsq8x1024.yaml    34M pilot (the local bs8 twin)
    final100m_fsq8x1024.yaml    100M final twin (transformer 98M / mamba 100M), the headline config
    final100m.yaml              earlier 100M (pre FSQ-8x1024 freeze)
    eval_pilot31m.yaml          31M evaluation pilot
  tokenizer/               Contribution A
    fsq_g8_v1024.yaml           the frozen winner (recon-FID 0.0170); feeds every generator run
    fsq_g{4,6,8}_v{512,1024}.yaml   FSQ grid sweep
    rvq_l{4,6,8}_v{512,1024}.yaml   strong-RVQ baseline sweep
    tokenizer_isovocab.yaml     iso-vocab 6x512 confound (test recon-FID 0.0871)
    tok_*.yaml                  older pre-rename configs (provenance)
```

Note: a config's internal `paths:` are relative to the repo root (cwd), not the file location, so
moving configs does not change how they resolve.
