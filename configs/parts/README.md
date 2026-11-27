# configs/parts/ -- one file per role

A run from 2026-11-27 uses `configs/base.yaml` plus one part for each role it changes:

```
text2motion train-generator --parts tokenizer/<name> generator/<name> --backbone mamba
make twins PARTS='tokenizer/<name> generator/<name>' NAME=<run>
```

## The thesis run

| part                         | what it sets                                                           |
| ---------------------------- | ---------------------------------------------------------------------- |
| `tokenizer/causal_heading`   | causal Grouped-FSQ, width 1024, 8 groups of [8, 8, 4, 4], heading 0.01 |
| `generator/end_token_kernel` | end token on, Mamba CUDA kernel on; size from the code defaults        |

```
make twins PARTS='tokenizer/causal_heading generator/end_token_kernel' NAME=causal
```

## Rules

| folder       | the part may set only       |
| ------------ | --------------------------- |
| `data/`      | `data`                      |
| `tokenizer/` | `tokenizer`, `rvq_baseline` |
| `generator/` | `generator`, `text_encoder` |
| `train/`     | `train`                     |

- Write only the keys that differ from the base. A key that is not in the part keeps its base value.
  A part that sets a key to the same value as the base fails with "already in base".
- One part per role. The order on the command line does not matter.
- The CLI writes the merged config to `runs/configs/parts_<hash>.yaml` and runs with it. The hash
  follows the content, so a changed part gives a new file and the workflow does not skip its steps.
- `python scripts/maintenance/show_config.py --parts <role>/<name> ...` prints the full config.
