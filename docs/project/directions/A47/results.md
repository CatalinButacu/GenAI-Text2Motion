# A47 | Does the speed input work without a walking instruction?

Neither frozen A46 model reliably followed the requested speeds. Under "a person", changing the target from zero to 1 m/s raised mean forward velocity by 0.138 m/s for Mamba and 0.022 m/s for Transformer. The achieved mean speeds at a target of 1 m/s were only 0.224 and 0.042 m/s respectively.

| Model | Caption | Mean forward speed at targets 0 / 0.5 / 1 (m/s) | Faster at 1 than 0 | Increased at both steps | Passed stop and walk |
|---|---|---|---:|---:|---:|
| Mamba | a person | 0.086 / 0.127 / 0.224 | 24 | 9 | 5 |
| Mamba | a person moves | 0.032 / 0.055 / 0.084 | 25 | 8 | 1 |
| Mamba | explicit forward walk | 0.282 / 0.355 / 0.373 | 21 | 9 | 3 |
| Transformer | a person | 0.020 / 0.056 / 0.042 | 16 | 5 | 2 |
| Transformer | a person moves | 0.098 / 0.135 / 0.070 | 13 | 4 | 0 |
| Transformer | explicit forward walk | 0.114 / 0.175 / 0.248 | 21 | 10 | 3 |

Each count is out of 32 matched prefixes. Under the primary caption, Mamba passed both thresholds on 1/16 low-motion starts and 4/16 moving starts. Transformer passed on 0/16 and 2/16. The corresponding changes in mean forward velocity were +0.043 and +0.233 m/s for Mamba, and -0.061 and +0.104 m/s for Transformer. These are exploratory subgroups with one draw per clip.

The [summary](summary.csv) uses state 0 for mean horizontal root speed at most 0.24 m/s during the preceding second and 1 for at least 0.55 m/s. Endpoint gain is the mean within-prefix difference in achieved forward velocity between targets 1 and 0. Strict increases require both successive differences to be positive on that prefix. Passing both thresholds requires horizontal speed below 0.30 at zero and forward velocity above 0.50 at one. This is less demanding than reaching the requested speed. The model maps absent speed to the midpoint. The three captions and repeated draws do not constitute independent samples.

The 32 nonmirrored validation IDs exclude A39 training and validation windows, A42 starts, A45 steering clips and FID selection IDs. Seed 2026. A preflight stopped on the Windows desktop shell before GPU work. After checking its executable path, the guarded replay finished in 132.6 seconds. Evidence under runs/outputs/A47 includes replay-20261221-212533_v2.log and the two model CSVs. The 576 outputs passed seed, count, finite-value and pairing checks. No training, Studio changes or dissertation edits.
