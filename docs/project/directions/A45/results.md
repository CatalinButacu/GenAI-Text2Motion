# A45 | Real and mixed histories

Neither adaptation met the integration criteria in [relay.md](relay.md). Keep both original Studio models. The [full table](summary.csv) includes per-block forward counts, seam jerk in cm/frame³ and sliding in m/s.

| Model | Training | Paired /32 | Starts /16 | Stops /16 | FID | Validation CE |
|---|---|---:|---:|---:|---:|---:|
| Mamba | Original | 2 | 1 | 13 | 8.358 | 6.300 |
| Mamba | Real | 8 | 5 | 11 | 9.420 | 5.540 |
| Mamba | Mixed | 9 | 4 | 12 | 9.006 | 5.513 |
| Transformer | Original | 0 | 0 | 16 | 12.558 | 5.379 |
| Transformer | Real | 5 | 0 | 11 | 12.964 | 5.086 |
| Transformer | Mixed | 3 | 0 | 15 | 12.909 | 5.038 |

The training set had 32 examples per transition class, matched by pose and velocity. Frozen rollouts passed the compatibility screen on 113 Mamba and 101 Transformer histories. Replacement counts were 28 and 25 of 128, respectively. All four one-example checks reached perfect token accuracy. Both arms trained for five epochs from the same original weights per model. The scheduled validation FID check used 135 segments. The short sample makes FID noisy. CE was evaluated separately on the saved bundles using 32 A39 validation crops. It did not determine selection.

Both prompts were evaluated from each of 32 fresh validation prefixes, with identical draws and 0.8 seconds allowed for response. Paired success requires both requests to pass on the same prefix during the following 3.2 seconds. For low-motion inputs, original, real and mixed Mamba passed 1, 4 and 4 pairs. For moving inputs they passed 1, 4 and 5. Mixed gained six and lost five versus real across both groups. Its sliding rose from 0.230 to 0.275 m/s versus original. All Transformer paired successes were on moving inputs. Mixed gained one and lost three versus real.

The small mixed versus real differences do not establish a benefit from generated-history exposure. The training labels proxy forward motion and low motion. Starting state was determined by root speed. These are Studio diagnostics, separate from dissertation experiments.

Reproduce with windows.py, trial.ps1, crossentropy.ps1 and summary.py using an empty output location for new runs. Preserve existing bundles. Evidence in runs/outputs/A45 includes trial-20261221-174445_v2.log, crossentropy-20261221-175849_v2.log, compatibility audits and six per-clip CSVs. Both jobs completed in 862.7 seconds combined.
