# A56 case study: caption contrast for "walk without turning"

## Question

Can five epochs of caption contrast teach the A34 twins to tell "turn" from "walk without turning"?

## Method

Both twins start from the corrected A34 parent, with heading decoding enabled (`mamba:a34-heading`, `transformer:a34-heading`). The RVQ tokenizer stays frozen. A56 fine-tunes each twin for five epochs. It schedules equivalent captions and adds a contrast penalty, on the A55 split of 256 training windows and 32 validation windows. One evaluation scored A34, A55 and A56 for each twin on the same 64 seeds. That gives 32 draws per prompt family and six four-second motions per draw: three actions, each affirmative and negated. Example pair: "someone turns around without walking" against "someone walks straight ahead without turning".

The checks are kinematic proxies:

- Turn: at least 90° net shoulder rotation, with speed below 0.5 m/s.
- Walk: forward speed between 0.5 and 2.0 m/s.
- Stand: horizontal speed below 0.30 m/s.
- Drift: mean absolute net heading change.

"Joint" means one draw passes both turn and walk.

## Results (negated prompts, out of 64)

| Twin        | Version | Joint | Turn | Walk | Walk drift (°) | Stand drift (°) |
| ----------- | ------- | ----- | ---- | ---- | -------------- | --------------- |
| Mamba       | A34     | 2     | 3    | 39   | 60.4           | 60.2            |
| Mamba       | A55     | 5     | 5    | 37   | 73.5           | 57.6            |
| Mamba       | A56     | 3     | 4    | 42   | 47.8           | 57.9            |
| Transformer | A34     | 2     | 5    | 35   | 43.2           | 47.7            |
| Transformer | A55     | 2     | 5    | 33   | 62.3           | 54.8            |
| Transformer | A56     | 2     | 5    | 38   | 66.3           | 57.5            |

Source: [scores.csv](scores.csv). Contrasts are A56 minus the reference, from [paired.csv](paired.csv), using 20,000 paired bootstrap resamples and an exact McNemar test. None is adjusted for multiple comparisons.

Negated joint success did not improve for either twin.

- Mamba: +1/64 against A34, 95% interval [−4.7, +7.8] pp, p = 1.0. It is −2/64 against A55.
- Transformer: 2/64 in all three versions.
- The two prompt families agree. Mamba negated joint is 2 and 1 in A56, against 1 and 1 in A34.
- Affirmative Mamba joint rose from 7 to 13 of 64 (+9.4 pp, [−1.6, +20.3], p = 0.18). Each family gained 3. The interval still crosses zero.

The regression is consistent across both twins.

- Affirmative standing drift rose against A34: Mamba +26.8° [4.9, 51.7], Transformer +30.9° [10.7, 52.2].
- Affirmative stand hits fell: Mamba 50 → 45, Transformer 50 → 42.

On validation ([validation.csv](validation.csv)), A34 to A56:

| Twin        | FID         | Top-1         | Foot skate    |
| ----------- | ----------- | ------------- | ------------- |
| Mamba       | 1.09 → 1.05 | 0.208 → 0.191 | 0.284 → 0.311 |
| Transformer | 1.00 → 1.24 | 0.222 → 0.217 | 0.269 → 0.322 |

SMPL-X fits on all three bodies, neutral, male and female, gave a finite fit error of 3.9–6.2 cm in all 18 short samples ([fits.csv](fits.csv)). Each sample covers frames 36–43 of one draw. This is a mesh-compatibility check only.

## Limitations

1. Base rates of 2–5/64 are too low to detect modest gains. There is one training seed, and two sentence families do not cover English in general.
2. A56 changes two things at once, caption scheduling and the contrast penalty, so their effects cannot be separated. The checks are kinematic proxies, not semantic judgments.

## Decision

A56 does not meet its goal for either architecture. Neither checkpoint is promoted, and Studio stays on the A34 heading entries. Next question for the owner: should a matched ablation separate caption augmentation from the contrast loss? Turn generation is near zero, so consider fixing it first.
