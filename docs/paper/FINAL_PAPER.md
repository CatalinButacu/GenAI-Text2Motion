# Streaming text-to-motion: final paper record

Status: working master record. Last update: 2026-11-23.
This file is the single source for the final paper. The status log (docs/project/STATUS.md) is a diary. Use this file for every result that goes into the paper.

Rules that apply to every number here:

- Seed 2026 only.
- Model selection uses validation only.
- The test split is read once per selected checkpoint.
- Comparisons use equal steps.
- A result that uses the official HumanML3D split is marked provisional (limitation L1).

## 1. Question

Does a text-to-motion model that generates motion token by token keep bounded error and bounded state over long streams?

The thesis compares two sequence mixers with matched parameter counts: Mamba (fixed-size state) and a transformer (growing key-value cache). The tokenizer is causal, so it can run on a stream.

## 2. Related work (checked 2026-11-23, one web search; claims are the authors' own)

- Gu and Dao (2023), Mamba: selective state spaces, arXiv 2312.00752. Bibliography key gu2023mamba.
- Guo et al. (2022), HumanML3D, the dataset and the text-motion evaluator. Bibliography key guo2022humanml3d.
- MotionStream (ICCVW 2025): causal motion tokenizer for streaming. Link: https://openaccess.thecvf.com/content/ICCV2025W/I-HFM/html/Jiang_Causal_Motion_Tokenizer_for_Streaming_Motion_Generation_ICCVW_2025_paper.html
- MotionStreamer (arXiv 2503.15451): diffusion in a causal continuous latent.
- MOGO (arXiv 2506.05952): causal residual transformer for infinite-length motion.
- CMDM (arXiv 2602.22594, February 2026): causal VAE with causal diffusion transformer.
- PRISM (arXiv 2603.08590, March 2026): causal motion VAE with flow matching.

Our position: a discrete, causal tokenizer and a token generator, compared as matched twins. The main measured claim is about state size and error over time, not only about quality.

## 3. Data

### 3.1 Sources

- HumanML3D: 14616 base clips, 20 frames per second, 263 features (standard contract, file motion/representation.py).
- AMASS corpus (our processing): 12377 clips, 40.68 hours, 20 frames per second. Raw AMASS folders were removed on 2026-11-23 (147 GB). The processed copy is kept.
- AMASS native rates (clock check on the 10364 clips linked to HumanML3D): 120 frames per second for 5049 clips, 100 for 4634, 60 for 681, no clear match for 94, folder rate for 2. Source: docs/notes/amass_clock_check.csv.

### 3.2 Split (contribution C1)

The official HumanML3D split assigns clips by base clip. Source files therefore appear in more than one split (limitation L1):

| Split | Source files shared with training (official) |
|---|---|
| Test | 639 of 2122 source files; 1336 of 4384 clips |
| Validation | 224 of 720 source files; 458 of 1460 clips |

We adopted a grouped split on 2026-11-22 (owner decision). Each source file belongs to one split only.

| Split | Base clips | Lines (with mirrored copies) |
|---|---|---|
| Train | 10230 | 20460 |
| Validation | 2192 | 4384 |
| Test | 2192 | 4384 |

- Checks: zero shared source files between splits; zero shared clip ids. The checks use a method separate from the build function.
- Record: docs/project/protocol_split_grouped.json. Build: text2motion.dataset.preparation.write_grouped_split.
- Consequence: 80.7 percent of the grouped validation and 81.5 percent of the grouped test clips were in the official training split. The models were retrained on the grouped training split.

### 3.3 AMASS as an extension (contribution C2)

- Each AMASS pose file links to a HumanML3D source by path. Links: 6590 to training, 1869 to validation, 1905 to test.
- No pose file links to two splits. Copies of validation or test sequences among unlinked files: 0.
- Usable for training: 9417 clips. Blocked (linked to validation or test): 2960. The list is data/processed/amass_263/train.txt.
- AMASS clips have no text labels. They can extend a tokenizer, not a text-to-motion generator.
- Result: at equal steps (15400), AMASS share 0.25 is worse (validation 0.116 against 0.092). AMASS is not used in the current design.

### 3.4 Frame rate (decision pending)

- Evidence 2026-12-11 (section 5.1.1): at equal bits per second, 20 fps was best or tied; 60 and 120 fps cost more and scored worse at the same network size.
- Option B (owner choice, long-term): both sources at 60 frames per second.
- Blocked: the raw source must be downloaded again by the owner (MPI login). The disk has 129.9 GB free, and the raw AMASS data needs about 147 GB.
- The contract is partly done: a test shows that the root velocity per frame at 60 frames per second is one third of the value at 20 (within 2 percent). Test file: tests/motion/test_hml3d_263_contract.py.
- Open cost: the frame rate is a constant in 112 places in the source code. Each place must read the rate from the configuration.

## 4. Method

### 4.1 Tokenizer (contribution C3)

- Grouped finite scalar quantisation: 8 groups, levels [8, 8, 4, 4], 1024 codes per group.
- Causal encoder and decoder: left padding only. A test checks that no output reads a later frame.
- Heading correction: a learned, zero-initialised correction on the turning feature. Heading loss weight 0.01 (chosen from weights 0.1, 0.03 and 0.01).
- Windows of 256 frames, batch 128, 100 epochs, width 1024.

### 4.2 Generator

- Text encoder: CLIP ViT-B/32 text encoder, last layer unfrozen.
- Backbone: Mamba (15 layers, state size 16) or transformer (matched parameter count, not yet trained).
- Loss: token cross-entropy, plus decode losses on the motion (root, rotation, foot).
- Mamba selective scan on GPU: compiled kernel (contribution C4), 17 times faster than the Python scan (see 5.4).
- Selection: validation FID every 5 epochs. Early stop when validation cross-entropy does not fall for 10 epochs (owner decision, 2026-11-23).

### 4.3 Evaluator

- Guo et al. text-motion matcher, frozen. Metrics: FID, R-precision (top 1, 2, 3), diversity, multimodality, matching distance.
- Sanity checks (2026-11-22, validation split): real-versus-real FID floor on halves is 0.68 (range 0.29 to 1.15). Generated FID 2.03 on 765 segments. No copy of a validation clip among the generated motions (6.4 percent of generated segments lie closer than half the real median). Generated and real mean length: 143 frames.

## 5. Results

Provisional results are marked P. They use the official split (L1).

### 5.1 Tokenizer, reconstruction

| Run | Split | Recon-FID | MPJPE (mm) | Status |
|---|---|---|---|---|
| FSQ vs RVQ, 100 epochs (validation / test) | official | 0.0318 / 0.0240 (FSQ); 0.0335 / 0.0249 (RVQ) | not recorded here | P |
| Causal, heading weight 0.1 (r10) | official | test 0.5399 | 130.9 | P |
| Causal, heading weight 0.03 (r12) | official | test 0.1623 | 94.7 | P |
| Causal, heading weight 0.01 (r11) | official | test 0.0887 | 83.2 | P |
| Grouped E1 (chosen), 100 epochs | grouped | validation 0.0917; test 0.0777 | test 72.3 | final |
| Grouped E2, AMASS share 0.25, 15400 steps | grouped | validation 0.1158; test 0.0925 | test 71.8 | final |

Long-sequence check (official r11, 800 frames or more, 200-frame bins): heading error 2.4, 5.5, 5.2, 5.9 degrees (flat). Root-aligned error 57, 78, 66, 69 mm (flat). A non-causal control grows: 63 to 132 mm.

### 5.1.1 Frame rate, token length and capacity (pilot, 2026-12-11)

Question (owner premise): do all tokenizers reach the same error once the learning rate is right, and do more frames per second help?
Design: 14 FSQ tokenizers, walk and run clips only (1,851 legal train, 173 validation), 200 epochs, bf16, cosine, no early stop, seed 2026, window 4.8 s, scored at 20 fps. Each group of 1,024 codes carries 10 bits per token. Data: docs/paper/pics/pilot_walkrun_tokenizers.csv. Ranked by joint error; FID on 173 clips is noisy.

Learning rate (20 fps, 0.3 s tokens, 8 groups, 267 bits/s): 2e-4 gives 140.4 mm; 5e-4 gives 145.4 mm; 1e-3 collapses (1,177 mm).

Axis 1, same 0.2 s token, more frames (8 groups, 400 bits/s):

| fps | frames per token | joint error (mm) | recon FID |
|---|---|---|---|
| 20 | 4 | 134.6 | 0.234 |
| 30 | 6 | 134.3 | 0.220 |
| 60 | 12 | 159.0 | 0.669 |
| 120 | 24 | 203.6 | 1.329 |

Axis 2, same 4 frames per token, higher frame rate (8 groups):

| fps | token (s) | bits/s | joint error (mm) | recon FID |
|---|---|---|---|---|
| 20 | 0.200 | 400 | 134.6 | 0.234 |
| 30 | 0.133 | 600 | 123.4 | 0.174 |
| 60 | 0.067 | 1,200 | 114.8 | 0.265 |
| 120 | 0.033 | 2,400 | 120.6 | 0.668 |
| 120, 2 groups (control) | 0.033 | 600 | 183.4 | 1.775 |

Capacity at 800 bits/s (20 fps): 0.1 s with 8 groups 113.1 mm; 0.2 s with 16 groups 123.3 mm; 0.4 s with 32 groups 158.7 mm.

Findings:
1. The learning rate does not equalize the tokenizers; 2e-4 is best and higher rates only hurt.
2. More bits per second help, but long tokens stay harder at equal bits (0.4 s with 4x the groups is still worse than 0.2 s).
3. At a fixed token length, more frames per token hurt from 12 frames on (60 and 120 fps).
4. The gain along axis 2 comes from bits, not from frames: at an equal 600 bits/s, 120 fps scores 183 mm against 123 mm at 30 fps.
5. Agrees with the 50-epoch grid screen (2026-12-03): at every token rate the lowest frame rate wins.

Quotable result: "At equal bits per second, a higher frame rate never helped the tokenizer; the best rate-distortion point is 20 fps with short tokens (0.1 s)."

Limits: walk and run only, one seed, 200 epochs, one network size for every frame rate (high frame rates may need a larger encoder or longer training). The full-data legal grid (20 cells) is the confirmation.

### 5.2 Generator, text-to-motion

| Run | Tokenizer | Validation FID (best, epoch) | Stop | Test | Status |
|---|---|---|---|---|---|
| Probe, non-causal (2 epochs) | official r6 | 38.6 | 2 epochs | none | P |
| Probe, causal (2 epochs) | official r11 | 33.9 | 2 epochs | none | P |
| T2 kernel run (patience 6) | official r11 | 2.13 (epoch 20) | epoch 25 | none | P |
| Grouped Mamba, patience 6 | grouped E1 | 2.50 (epoch 25) | epoch 25 | none (test read stopped) | superseded |
| Grouped Mamba, patience 10 | grouped E1 | 2.10 (epoch 25) | epoch 30 | pending | candidate |

- Overfit gate for each generator: PASS (cross-entropy below 0.001 within 26 steps).
- Training and validation cross-entropy gap grows after epoch 15 in every run.

### 5.3 Transformer twin

Not trained yet. Config needs a matched parameter count check (scripts/benchmarks/param_count_100m.py).

### 5.4 Speed of the Mamba scan (one training step, batch 64, length 64)

| Scan | Median step | Worst step | Peak GPU memory |
|---|---|---|---|
| Python | 49.9 s | 58.8 s | 10.6 GB (6 GB card: spill to system memory) |
| Compiled kernel | 2.9 s | 3.8 s | 1.7 GB |

The kernel matches the reference scan to about 1e-6 relative error (forward and gradients, lengths 128 to 1000).

### 5.5 Streaming claim

Not measured yet. Planned: state size and latency per frame against stream length, for both twins (step 10 of the plan).

## 6. Contributions

| ID | Contribution | Where |
|---|---|---|
| C1 | Grouped split with zero shared source files, with a protocol record | docs/project/protocol_split_grouped.json; text2motion.dataset.preparation.write_grouped_split |
| C2 | AMASS source mapping and blocked-clip list; AMASS extension loader that reads a list | data/processed/amass_263/train.txt; dataset/datasets.py |
| C3 | Causal grouped tokenizer with heading correction, and causality tests | motion and tokenization packages; tests/tokenization |
| C4 | Mamba CUDA kernel for Python 3.14 on the RTX 4050, with MSVC port: no ROCm branch, template dispatch instead of nested lambdas | third_party/mamba_ssm-2.3.2.post1-msvc/MSVC_PORT.md |
| C5 | Protocol guard: seed 2026, frozen split hashes, selection on validation, one test read | app/training.py |
| C6 | Equal-step control for every comparison | step limit in the tokenizer schedule |
| C7 | Run guard, run logs, local MLflow workflow, idempotent backfill | scripts/training/local_guard.ps1; app/run_log.py; scripts/maintenance/backfill_mlflow.py |
| C8 | Evaluator sanity checks (floor, copies, lengths, source overlap effect) | section 4.3 and 3.2 |

## 7. Limitations (register: docs/project/LIMITATIONS.md)

- L1: official HumanML3D split shares source files across splits. Results on it are provisional.
- L2: AMASS mapping verified; AMASS does not help at equal steps in the current design.
- L3: the tokenizer was frozen by an earlier rule. It was retrained on the grouped split with owner approval.
- L4 (new): the validation subset is 600 clip ids (628 segments) in training, but all clips for test reads. Sample sizes differ.
- L5 (new): generated sequences are limited to 196 frames in training. Longer generation is not tested.
- L6 (new): the frame rate is 20 per second in all results so far. Option B (60 per second) is not done.
- L7 (new): the streaming claim is not measured.

## 8. Open decisions

1. Raw source download (owner, MPI login) and disk space (owner): needed for Option B.
2. Evaluator for 60 frames per second: recommended to score at 20 frames per second with the existing matcher.
3. Test reads: one per twin, on the final checkpoint. Transformer twin first.

## 9. Reproduction

Commands are in the README and in scripts/README.md. The grouped split and the tokenizer and generator configs are in configs/tokenizer/grouped and configs/generator/grouped. Environment: Python 3.14 (project file says 3.12; the venv runs 3.14), PyTorch 2.12 with CUDA 13.2, RTX 4050. Mamba kernel: third_party/mamba_kernel (git-ignored binary, checksum in SHA256SUMS).

## 10. Next steps (ordered)

1. Owner: raw sources and disk (blocking for Option B).
2. Transformer twin: config with matched parameter count, same recipe, train.
3. Test reads for the two twins, one each.
4. Streaming benchmark: state size and latency per frame against length, both twins.
5. Long-generation test: heading and root error per window on generated motion, test split only.
6. Option B rebuild, when the raw sources are present.
