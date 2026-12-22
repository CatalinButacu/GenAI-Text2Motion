# A55 | Turn response and heading stability

Both A34 generator checkpoints start from the same frozen RVQ tokenizer with its learned heading correction. Compare each adaptation with its own parent. Require more successful turns and no increase in mean absolute heading drift for walking or standing separately. Check walk and stand success too. A model that stays still on walk cues cannot demonstrate stable walking. Keep Studio unchanged pending evidence.

## Training

Use windows.py with the PYTHONPATH in adapt.ps1. Select 64 turn windows from A52 with net rotation between 130 and 220 degrees. Add 64 straight walks and 32 stationary examples with matching captions, kinematic checks and less than 10 degrees of rotation. Replay 96 general English examples. All windows span 80 frames. Use a separate 32 validation examples for CE. The samples file lists IDs and offsets. Cached captions stay under runs/outputs/A55.

Both generators use seed 2026, AdamW at 0.000002 and 16 examples per batch. Restore parent weights after each overfit gate. For each of five epochs minimize token CE plus 0.1 times smooth L1 of cumulative yaw error in radians (beta 0.25). Compute expected vectors from each codebook distribution, then run the frozen decoder and heading head. This differentiable estimate uses teacher forcing. It cannot establish how sampled sequences behave.

Run adapt.ps1, evaluate.ps1 and report.py in that order. The only checkpoint check is epoch five, before ten-check patience could trigger. CE is diagnostic. Compare validation FID against reruns of both parents on 670 strict segments using the corrected decoder throughout. The evaluation override is local to the experiment. Historical scores used a different decoding path. CUDA warned that exact numerical reproducibility is not guaranteed.

## Motion checks

Generate four seconds per prompt with the Studio decoder. Use two new prompt sets with 32 different draws each. Share the draws across turn, walk and stand, both architectures and both versions. Use the A52 kinematic thresholds. A turn must rotate at least 90 degrees with mean horizontal speed below 0.5 m/s. Absolute heading change uses shoulder orientation over the first and last eight frames. For paired differences use 20,000 bootstrap resamples and two-sided exact McNemar tests for turns. Intervals describe sampling uncertainty within these prompts and checkpoints. Results are exploratory. Each adapted model also drives the three SMPL-X bodies on one eight-frame sample per cue.

## Outcome

| Model | Turn hits /64 | Walk drift | Standing drift | Strict FID | Top-one text retrieval | Foot sliding m/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mamba parent | 13 | 66.7° | 21.1° | 1.093 | 20.78% | 0.284 |
| Mamba adapted | 12 | 73.2° | 24.4° | 1.250 | 20.47% | 0.318 |
| Transformer parent | 4 | 28.4° | 13.7° | 1.001 | 22.19% | 0.269 |
| Transformer adapted | 7 | 58.7° | 17.5° | 1.090 | 23.28% | 0.335 |

Neither adaptation met the joint criterion. The Transformer turn difference was inconclusive (exact p = 0.508). Mean walking drift rose 30.2 degrees (paired bootstrap interval 9.7 to 51.5 degrees). All 18 body samples produced finite moving meshes, with errors of 3.8 to 5.5 cm. The two adapted weights remain local in runs/outputs/A55. Studio is unchanged.

## Exploratory wording check

The main prompt variants used different draws. For a separate check, wording.ps1 holds 32 new draws fixed within each checkpoint and varies only the suffix after "a person walks directly ahead". Mean absolute heading change in degrees follows.

| Model | No suffix | without turning | in a straight line |
| --- | ---: | ---: | ---: |
| Mamba parent | 63.7 | 103.7 | 43.8 |
| Mamba adapted | 82.4 | 117.4 | 85.3 |
| Transformer parent | 30.3 | 62.5 | 24.2 |
| Transformer adapted | 67.7 | 85.5 | 49.6 |

The negated cue increased mean rotation for all four checkpoints. This single sentence family cannot establish a general failure of negation. A next experiment could train with matched positive and negative descriptions of the same straight motion and contrast them with actual turns. Use new sentence families for evaluation and retain the corrected A34 parents as controls.
