# Pipeline (state on 2026-12-10)

From raw motion to a streaming avatar. Each stage reads the one split registry.

## 1. Data

- Sources: AMASS recordings (HumanML3D sources and MotionOnly), HumanAct12, HuMMan. BABEL adds labels on AMASS recordings, not new motion.
- Masters are stored at 120 fps. Views at 20, 30, 40, 60 and 120 fps are built from them (`data/views`).
- Each clip is 263 numbers per frame (HumanML3D format): root motion, joint positions, joint rotations, joint velocities, foot contacts.

## 2. Split registry (`src/text2motion/dataset/registry`, `data/splits/registry_v3`)

- One split per recording, shared by every stage.
- Official protocol: a recording is test if any HumanML3D clip of it is test, else validation if any is validation, else train. The HumanML3D clip lists stay unchanged for the benchmark (730 validation, 2,192 test clips).
- Strict protocol: each person gets one split from a fixed hash, 80 / 5 / 15 (697 people).
- A clip is legal for training only if its recording is train in both protocols. Mirrors follow their original.
- Lists per view: `train_legal.txt`, `val_strict.txt`, `test_strict.txt` (`scripts/dataset/write_registry_lists.py`).
- Data part `data/legal20` trains on legal clips (7,870 HumanML3D clips; 10,545 under the official rule alone).
- Caption overlap is reported, not forced: 6.6 to 9.8 % of held-out captions appear word for word in legal training.
- Build: `scripts/dataset/build_split_registry.py` (records input fingerprints). Validate: `scripts/dataset/validate_split_registry.py` (alignment, freshness, recordings, coverage, benchmark, collisions, joins, every view, the real training loader). A new motion source fails a test until it has a collector in `registry/collect.py` or a reasoned exemption; a new view folder fails until it is in `VIEW_PREFIXES`. Tests: `tests/dataset/test_split_registry*.py`.

## 3. Tokenizer

- Causal grouped FSQ: 8 groups x 1,024 codes; today 20 fps, 2 frames per token (10 tokens per second).
- Current checkpoint `tg_fsq_20fps_100ms_e500`: reconstruction FID 0.032, joint error 62.6 mm, code use 89.8 %, decoder 16.5M parameters, under 1 ms per token on CPU.
- It was trained before the registry: its window loader read the full training list, so it saw 1,147 clips whose recordings also feed validation or test. Fixed on 2026-12-10: the window loader reads `data.train_list`.
- Grid (prepared, `scripts/research/token_grid_legal.py`, `configs/grid/`, queue `scripts/research/token_grid_legal.ps1`): 20, 30, 60, 120 fps x 0.1 to 0.5 s per token (20 cells), on legal clips of HumanML3D, MotionOnly and HuMMan (all AMASS plus HuMMan; BABEL adds labels, not motion). Stop when the validation `feature_mse_norm` (mean square error in normalized units) reaches 0.001, or after 10 checks without a better recon FID, or at the epoch cap.
- Training pools every source in `data.sources` (`PooledWindowDataset`); validation and test stay HumanML3D. The AMASS mixing path now reads the legal list (it read `train.txt` before).

## 4. Generator

- Twins of about 15M parameters: transformer (rotary positions) and Mamba; the current focus is Mamba.
- Every run: overfit gate first, seed 2026, a validation check every 5 epochs, stop after 10 checks without a better FID.
- `--keep_checks` saves every check; `scripts/evaluation/select_checkpoint.py` picks the best R@3 within FID + 0.5.
- Options: motion prior (no text), full map, frozen map, text mapper (a text block in front of a frozen motion model).

## 5. Long sequences (`src/text2motion/dataset/long`)

- Strategies picked by name: gluers (cut, blend, rest), matchers (random, nearest), builders (glued, real), loss weightings (uniform, soft seams, real transitions).
- Whole BABEL recordings (`scripts/dataset/build_babel_whole.py`, `data/BABELWhole_120fps`): 3,675 recordings, 14.4 h, 227 over 35 s, 115 over 60 s, no joins; split per recording from the registry (2,692 legal for training); timed action labels in `labels.json`; `WholeLongSource` feeds `RealTimeline`. Held-out whole recordings are the long-memory test set.
- Seam check (`scripts/dataset/glue_check.py`): blend with nearest matching is closest to real motion; rest is too calm; cut is unusable.

## 6. Streaming

- The stream loop makes one token at a time; memory policies: full context, a 35-token window (same memory as the Mamba state), resets.
- `scripts/evaluation/long_stream.py` scores each segment: FID, R@1, text distance, foot skate, jerk, joint speed, still share, root speed.

## 7. Evaluation

- Two axes, never merged: realism (FID) and text match (R@1, R@3, multimodal distance).
- 20 sampling runs on validation; the test split is scored once per selected model.
- Official protocol for comparison with papers; strict protocol (`test_strict.txt`) for generalisation to new people. Wiring the strict lists into the evaluator is still open.

## 8. Avatar

- The generator runs as a service in a second process; the studio fits a SMPL-X body and shows it. Unity is the target engine.
