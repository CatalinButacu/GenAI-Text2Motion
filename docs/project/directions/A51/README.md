# A51 | How much history should a generator keep when the prompt changes?

Both A50 pilots independently selected one token (100 ms). On 64 fresh paired draws each, the one-token setting improved joint success over 16 tokens for Mamba (25 vs 3) and Transformer (18 vs 3). The seven-trial difference between models is inconclusive (exact paired p = 0.230). The Transformer produced less boundary jerk and sliding at one token.

| Model | Tokens | Both cues /64 | Walk /64 | Stand /64 | Jerk (cm/frame³) | Sliding (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mamba | 0 | 28 | 30 | 62 | 1.909 | 0.343 |
| Mamba | 1 | 25 | 26 | 63 | 1.094 | 0.303 |
| Mamba | 16 | 3 | 5 | 55 | 0.430 | 0.170 |
| Transformer | 0 | 36 | 39 | 59 | 1.187 | 0.323 |
| Transformer | 1 | 18 | 19 | 61 | 0.693 | 0.218 |
| Transformer | 16 | 3 | 4 | 60 | 0.414 | 0.165 |

Against a full reset, one token reduced mean boundary jerk by 43% for Mamba and 42% for Transformer. The Mamba sliding difference was uncertain (95% interval −0.103 to +0.028 m/s). Transformer lost 18 successful trials relative to a reset. Keep Studio unchanged pending broader evidence.

## Design

Run study.ps1 from the repository root using the A50 pilots and then run report.py. The experiment verifies checkpoint hashes. The local raw output is runs/outputs/A51/study-result.json. The tracked trials.csv contains the 832 paired observations for independent analysis.

After four seconds of a standing prompt, ask the generator to walk forward or keep the same standing cue. Apply the same retention intervention to both branches. Reuse sampling draws across branches and settings. Assert equal pre-switch token histories within each model. Vary retention at token 40 only. Other anchors use capacity 16 every eight tokens. Each branch lasts eight seconds. Reuse A50 velocity thresholds. Joint success requires both branches to pass on the same draw. Jerk and sliding here cover the walking branch only, unlike the pooled A50 results.

Screen 0, 1, 2, 4, 8, 12 and 16 on 32 draws. Prefer partial settings exceeding 16 on joint success with lower jerk and sliding than zero. Rank by joint success then lower jerk and sliding. Freeze each choice before 64 disjoint draws. The initial evaluation stopped when a shared floor detected no contact. Re-run the same draws with missing shared-floor scores excluded only from that sensitivity analysis. Matched counts were 63 and 64. Contact counts are foot-frame observations. The main per-clip floor metric includes all trials.

Scores are conditional on two fixed checkpoints and one English command pair. The two-sided exact McNemar tests and 20,000 paired bootstrap percentile intervals are exploratory and unadjusted. Sampling draws quantify generation variability, with no replication across training seeds. The one-token setting gave finite moving SMPL-X meshes on all three bodies for frames 76–83 of the first held-out walk per model. The six checks do not establish full-stream avatar quality.
