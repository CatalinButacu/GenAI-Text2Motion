# Studio pilot results

Both jobs finished in 847 seconds combined. Studio retains the original A1 checkpoints and 16 tokens of history. No dissertation result changed.

| Model | Original validation FID | Adapted validation FID | First to last validation CE |
|---|---:|---:|---:|
| Mamba | 8.358 | 9.655 | 4.93 to 5.18 |
| Transformer | 12.558 | 15.942 | 5.00 to 5.31 |

The evaluator scored 135 segments per arm. The covariance is rank deficient at this sample size. Use this comparison only as a pilot selection check. Both gates reached perfect token accuracy on one example. Training CE fell while validation CE rose. The labels describe root speed and forward movement, so stationary roots can still include gestures.

[Paired results](results.csv) use 32 seeds per setting. Each seed starts with four seconds prompted to stand. The next four seconds request either walking or continued standing with identical draws. The both column counts seeds that passed both requests. Context 0 clears history once in both branches. Context 16 retains normal history. Jerk is the mean across three differences spanning the switch in cm/frame³. Skate is mean foot sliding in m/s after the switch. Different amounts of walking can affect sliding. These are continuous sequence decodes. The separate headless service check accepted steering after 21 tokens at token 24 and decoded 64 finite frames for both originals. The graphical viewer was not tested.

The strongest paired response was adapted Mamba with reset at 16/32. Compared with original Mamba at normal history, jerk rose from 0.303 to 0.922 and sliding from 0.186 to 0.274. Neither candidate passes selection. The next useful test would be to retain a short history at switches and train with paired captions on matched prior motion. This needs a new plan.

Evidence in runs/outputs/A39 includes train-20261221-160315_v2.log, evaluate-20261221-161458_v2.log, train-result.json and evaluate-result.json. Run report.py from the repository root to reproduce the CSV. Preserve these files before any fresh run.
