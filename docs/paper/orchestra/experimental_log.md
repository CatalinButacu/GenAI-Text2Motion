# Experimental log

Only numbers recomputed from raw files on 2026-12-20 are listed. Paths are under D:/thesis/runs/outputs (local archive).

## Setup

- Data: strict HumanML3D at 20 fps. Selection on 356 validation segments. Seed 2026, TF32.
- Tokenizer: causal, 8 codes of 1,024 per 2 frames (10 tokens/s, 800 bits/s). RVQ won selection over FSQ on validation FID (0.03857 vs 0.04629).
- Generators: Mamba and transformer, width 320, epoch 80, 18,640 updates (A34/T10/lock.json).
- Long streams: 96 synthetic streams of 600 s, 16 per model and policy, from 8 paired timelines (A34/T13). Not validation or test.

## Short clips, strict test, one pass per checkpoint (A34/T12/results.json)

Paired differences, first minus second, 95% intervals by recording. 4,502 segments, R@1 on 4,480.

| Endpoint                             | First | Second | Difference [95% CI]                 |
| ------------------------------------ | ----- | ------ | ----------------------------------- |
| Joint error mm, FSQ vs RVQ           | 62.77 | 53.10  | 9.67 [8.59, 10.71]                  |
| FID, Mamba vs transformer            | 2.011 | 1.971  | 0.040 [-0.213, 0.300], inconclusive |
| R@1 %, Mamba vs transformer          | 21.14 | 23.86  | -2.72 [-4.29, -1.05]                |
| Foot slide m/s, Mamba vs transformer | 0.296 | 0.283  | 0.013 [0.006, 0.020]                |

## Ten-minute streams, minute 1 and minute 10 (A34/T13/minutes.csv)

| Cell                   | Jerk cm/frame^3 m1 / m10 | Foot slide m/s m1 / m10 | R@1 m1 / m10 |
| ---------------------- | ------------------------ | ----------------------- | ------------ |
| Mamba continuous       | 1.98 / 2.18              | 0.394 / 0.406           | 0.19 / 0.07  |
| Mamba window           | 0.79 / 0.92              | 0.213 / 0.292           | - / 0.43     |
| Mamba reset            | 0.80 / 0.98              | 0.200 / 0.331           | - / 0.31     |
| Transformer continuous | 0.53 / 0.60              | 0.173 / 0.183           | 0.48 / 0.53  |
| Transformer window     | -                        | -                       | - / 0.62     |
| Transformer reset      | -                        | -                       | - / 0.57     |

No intervals and no real-motion reference yet.

## Recall of an early cue at minute 10 (A34/T13/results.json, final)

8 paired timelines per cell. Gain is continuous recall minus the reset control.

| Cell                   | Recall [95% CI]     | Gain [95% CI]       | Outcome             |
| ---------------------- | ------------------- | ------------------- | ------------------- |
| Mamba continuous       | 0.625 [0.25, 0.875] | 0.125 [0.0, 0.375]  | inconclusive        |
| Mamba window           | 0.625 [0.25, 0.875] | 0.125 [-0.5, 0.625] | inconclusive        |
| Transformer continuous | 1.0 [1.0, 1.0]      | 0.75 [0.375, 1.0]   | above both controls |
| Transformer window     | 0.25 [0.0, 0.5]     | 0.0 [-0.5, 0.5]     | inconclusive        |

Caveat: recent motion was not held identical, so the transformer result may be motion persistence, not memory.

## Cost per stream at minute 10 (A34/T14/isolated/minutes.csv, batch 16)

| Cell                   | Peak state bytes | Median ms/token | Median ms per 8-frame chunk |
| ---------------------- | ---------------- | --------------- | --------------------------- |
| Mamba continuous       | 769,984          | 8.66            | 39.7                        |
| Mamba window           | 733,120          | 12.17           | 53.2                        |
| Transformer continuous | 123,291,392      | 58.97           | 239.6                       |
| Transformer window     | 1,478,080        | 7.65            | 37.2                        |
| Transformer reset      | 739,584          | 7.86            | 37.4                        |

Transformer continuous grew from 12,330,752 bytes and 8.09 ms/token at minute 1. No chunk exceeded 400 ms.

## Memory interventions (A35, validation, exploratory)

55 tasks tested reminders, caption retrieval, learned output adjustments and motion replay. None beat its matched control on both cues without more jerk or slide. Example, T54: two motion tokens instead of 40 with the retrieved caption, combined sample. Mamba hand sign +7.8 points [-0.8, 17.2], walk +0.8 [-8.6, 9.4]. Transformer walk -10.9 [-18.8, -3.1], jerk +0.15.
