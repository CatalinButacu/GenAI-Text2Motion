# Experimental log

Every number was recomputed from raw files and checked by a script, as of 22 December 2026. One training seed (2026), TF32, RTX 4050 Laptop GPU. The test split was scored once per checkpoint. All selection used validation.

## Setup

- Data: strict HumanML3D at 20 fps, separated by source recording. Selection used 356 validation segments.
- Tokenizer: causal residual vector quantizer, 8 codes of 1,024 per 2 frames (10 tokens/s). It won selection over FSQ on validation FID (0.03857 against 0.04629).
- Causality check: on the trained tokenizer and 32 validation clips, changing future input never changed past tokens, and changing future tokens never changed past decoded frames, with or without the heading head. 9 exact checks.
- Generators: Mamba (15 layers) and transformer (8 layers), width 320, epoch 80. Parameters 15,553,480 and 15,269,000 (1.86% apart).
- Long streams: 16 streams per model, from 8 paired timelines with the same seeds and prompts. Three memory policies: continuous, sliding window, periodic reset.

## Result 1. Memory per stream is exact

- Transformer cache: 2 (key, value) x 8 layers x 320 width x 4 bytes = 20,480 bytes per token. At 602 tokens per minute, it grows by exactly 12,328,960 bytes per minute, which holds in every minute through minute 18.
- Mamba state: 15 layers x 640 inner width x (16 state + conv columns) x 4 bytes. This is 768,000 bytes with the 4-column GPU step, and 729,600 bytes with the 3-column rebuild. The value is constant for the whole stream.
- At minute 10: Mamba holds 0.77 MB per stream and the full-history transformer 123 MB.

## Result 2. Real-time horizon (batch of 16 streams)

- Each playback chunk supplies 400 ms of motion.
- The prediction was written before the run: a line fit on minutes 1 to 10 gives 9.43 + 22.88 ms per minute for the transformer median chunk.

| Minute | Mamba median ms | Transformer median ms | Fit ms |
| ------ | --------------- | --------------------- | ------ |
| 1      | 44.2            | 38.1                  | 32.3   |
| 10     | 43.0            | 241.1                 | 238.2  |
| 15     | 42.4            | 356.0                 | 352.6  |
| 17     | 42.9            | 401.7                 | 398.4  |
| 18     | 42.7            | 424.4                 | 421.3  |

- The transformer's median first exceeds the budget in minute 17. The fit error at minute 18 is 0.7%.
- The prediction said minute 18, so it missed by one minute.
- Both cold first chunks exceeded 400 ms, because the run had no warm-up.
- Bounded-history transformer policies stay near 37 ms per chunk and below 2 MiB.

## Result 3. Motion smoothness after ten minutes, against real motion

- The real reference is 531 strict-validation clips from 366 recordings, with recordings weighted equally.
- Ratio = generated minute-10 value / real value. 95% intervals from 20,000 resamples of timelines and recordings.
- The pass mark of 1.5 times real was fixed before the run.

| Policy                 | Jerk ratio                   | Foot slide ratio             |
| ---------------------- | ---------------------------- | ---------------------------- |
| Mamba continuous       | 3.99 [3.56, 4.49] fail       | 2.63 [2.38, 2.94] fail       |
| Mamba window           | 1.67 [1.00, 2.55] unresolved | 1.90 [1.04, 3.14] unresolved |
| Mamba reset            | 1.79 [1.45, 2.17] unresolved | 2.15 [1.64, 2.68] fail       |
| Transformer continuous | 1.10 [0.82, 1.38] pass       | 1.18 [0.70, 1.72] unresolved |
| Transformer window     | 0.89 [0.65, 1.16] pass       | 0.81 [0.55, 1.09] pass       |
| Transformer reset      | 0.95 [0.74, 1.19] pass       | 0.94 [0.68, 1.25] pass       |

Limitation: the real clips are 4 to 10 seconds long, while the generated bins are 60 seconds. Both measures are per-frame averages.

## Result 4. Short clips, strict test, one pass per checkpoint

Paired differences, first minus second, 95% intervals by recording. 4,502 segments, R@1 on 4,480.

| Endpoint                             | First | Second | Difference [95% CI]               |
| ------------------------------------ | ----- | ------ | --------------------------------- |
| Joint error mm, FSQ vs RVQ           | 62.77 | 53.10  | 9.67 [8.59, 10.71]                |
| FID, Mamba vs transformer            | 2.011 | 1.971  | 0.040 [-0.213, 0.300], unresolved |
| R@1 %, Mamba vs transformer          | 21.14 | 23.86  | -2.72 [-4.29, -1.05]              |
| Foot slide m/s, Mamba vs transformer | 0.296 | 0.283  | 0.013 [0.006, 0.020]              |

## Result 5. A decoding fix

- Historical token decoding skipped the trained heading head of the tokenizer.
- Restoring the head recovered 72 of 88 strict-validation turns in reconstruction, against 7 without it.
- This is reconstruction, not generation.

## Limitations: weak or negative results for both models (report with exact counts, not as findings)

- Current instruction over shuffled captions: small gains in 3 of 6 cells (+1.4 to +2.5 points of rank-one retrieval). Mamba continuous showed none.
- A new instruction at 588 seconds (three actions in order): 0 of 16 for both models, with or without the switch.
- Recall of an earlier cue: the continuous transformer kept the cue ordering in 8 of 8 pairs. This measures the order of two scores, not recall of the action. A direct delayed test scored 0 of 16 for both models and their controls.
- Memory interventions (reminders, caption retrieval, output adjustments, motion replay): none beat its matched control on both cues without more jerk or sliding.
- Turning on command is rare and depends little on the prompt. Generated rotation of 90 degrees or more appears about as often on walk and stand prompts as on turn prompts.

## Script for each number (repository paths)

docs/paper/audit/memory_law.py, tests/evaluation/test_state_memory_law.py, docs/paper/audit/realtime_score.py, docs/paper/audit/q1_reference.py, docs/paper/audit/tokenizer_causality.py, docs/paper/audit/results_numbers.py.
