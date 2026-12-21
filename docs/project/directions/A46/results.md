# A46 | Explicit forward velocity

Retain both original Studio models. Mamba improved paired responses on these 32 validation prefixes but missed the stopping, FID and sliding criteria. Transformer lost paired responses. No service changes or dissertation claims.

| Model | Input | Paired /32 | Starts /16 | Stops /16 | Continued /16 | Generic FID | Slide m/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Mamba | Original | 2 | 1 | 13 | 2 | 8.358 | 0.230 |
| Mamba | Text training | 7 | 2 | 13 | 6 | 9.381 | 0.261 |
| Mamba | Velocity training, neutral | 7 | 3 | 12 | 7 | 10.089 | 0.260 |
| Mamba | Velocity training, active | 10 | 5 | 12 | 7 | 10.089 | 0.274 |
| Transformer | Original | 0 | 0 | 16 | 0 | 12.558 | 0.265 |
| Transformer | Text training | 5 | 1 | 14 | 5 | 12.511 | 0.237 |
| Transformer | Velocity training, neutral | 5 | 2 | 15 | 3 | 14.651 | 0.245 |
| Transformer | Velocity training, active | 3 | 2 | 14 | 2 | 14.651 | 0.250 |

Generic FID is a single measurement per checkpoint with control absent. Active and neutral share that measurement. The speed input adds a learned vector to the projected text at each step. The scalar is measured from the real target during training and requested explicitly at inference. The token objective is unchanged. The two prompts are strongly correlated with speed during training. This limits conclusions about arbitrary captions.

## Same caption and draws

Changing only the requested speed from 0 to 1 m/s increased mean forward velocity on 24 of 32 walk prompts for each model. Average changes were +0.157 m/s for Mamba and +0.198 m/s for Transformer. Raising the target did not consistently override a stand caption. Average changes were -0.014 and -0.023 m/s. Under walk, just five Mamba cases and one Transformer case crossed both the low-speed standing and high-speed walking thresholds at opposite settings. This is partial sensitivity, insufficient for calibrated control.

Against text-only training, active Mamba gained seven paired successes and lost four. Transformer gained three and lost five. The set was reused from A45 with one draw per clip. PyTorch warned of nondeterministic attention. The repeated text-only Mamba control scored seven here versus eight in A45. Treat small differences cautiously.

[Protocol](relay.md), [metrics](summary.csv) and [fixed-caption responses](response.csv). The first launch stopped on a caption shape check before training. The corrected run reproduced the original A45 paired counts and passed four overfit checks and the incremental alignment checks. Evidence in runs/outputs/A46/velocity-20261221-180625_v2.log and velocity-result.json. Combined elapsed time 807 seconds. The saved models use the experimental projection wrapper and are separate from the Studio registry.

A low-cost follow-up is to replay the existing checkpoints on new validation prefixes using 0, 0.5 and 1 m/s with a neutral movement caption. Measure the effect of explicitly naming walking versus leaving the action open before training again.
