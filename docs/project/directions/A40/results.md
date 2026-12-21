# A40 | Studio steering results

Keep the original A1 checkpoints and 16-token history. Neither adaptation passed validation. The app launch improvements from A39 remain. This work concerns the demo only.

| Backbone | Validation FID before and after | Validation CE before and after | Correct caption before and after |
|---|---|---|---|
| Mamba | 8.358 to 9.574 | 6.042 to 5.229 | 60 to 70 of 128 |
| Transformer | 12.558 to 18.298 | 5.403 to 5.030 | 93 to 102 of 128 |

Both gates reached perfect token accuracy. Mean absolute logit discrepancies between teacher forcing and incremental replay stayed below 0.002 on two examples per model across four history lengths. Caption scores count 32 validation crops repeated at four lengths. FID uses 135 validation segments with rank-deficient covariance. Treat these numbers as pilot checks.

The [sweep](sweep.csv) used A39 seeds. The [fresh comparison](held.csv) used 32 new seeds and identical original motion prefixes within each backbone. Replaying all original 16-token controls reproduced the native rollout exactly. Each seed has one stand and one walk branch. Both counts seeds that passed both requests. Jerk is in cm/frame³ and sliding is in m/s. See A39 results for scoring details.

At eight tokens, Mamba improved from 1 to 6 paired successes and from 1 to 7 walks. Standing remained at 30. Jerk rose from 0.282 to 0.310 and sliding from 0.184 to 0.209. The adapted Transformer never reached the walking threshold. Improved caption ranking on recorded motions did not reliably transfer to live generation. The best setting was identified after comparing four lengths and requires independent confirmation.

The next proposed check is to compare candidate continuations at a prompt change with the generator frozen. Measure whether any of a small number of samples satisfies both velocity and transition quality before building a selector. Include latency and avoid claiming improvement from access to future motion.

The three guarded jobs ran for 1065.5 seconds combined. See runs/outputs/A40/sweep-20261221-161943_v2.log, adapt-20261221-162432_v2.log and verify-20261221-163456_v2.log. Run results.py from the repository root to reproduce both summary tables.
