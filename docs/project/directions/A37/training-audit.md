# A37-T11 | What did the generators practise?

## Evidence from the selected training runs

The [configuration extract](training-config.csv) comes from each named run's manifest.json in runs/logs/train. Both record commit 234d96b. The audit also checked the following files from that revision and the local A34 archive.

| Question | Measured or verified evidence |
|---|---|
| Did the models see comparable data? | Both T8 order hashes match 14,924 IDs when each original is followed by its mirror. The 100 epoch sampler hashes in T9/mamba.log and T9/transformer.log match pairwise. The sorted file view/fit_ids.txt has the hash in protocol.json. |
| How long was the context? | Each run capped clips at 196 frames at 20 Hz. The crop is applied in src/text2motion/dataset/training/captioned.py line 110. This allows at most 98 motion steps at two frames per step. Longer source recordings do not remove the cap. |
| When did text enter? | The same dataset returns one caption per crop. In src/text2motion/generation/training/generator_batch.py line 61 the ordinary path encodes that caption. Both manifests disable timeline and per-step text. The generator prepends one text position in src/text2motion/generation/model/generator.py line 104. A caption may describe several actions. The training input still has no second text insertion partway through the clip. |
| What motion did training consume? | The batch code encodes recorded motion and randomly replaces individual input indices with probability 0.20. The target stays clean. This produces local corruption without exposing the generator to its own prolonged stationary rollout. |
| What changes in streaming? | T13/live.py injects later text into a populated state. Training includes an end target, while the streaming sampler suppresses it with stop_at_end disabled. The delay experiment also forces periodic motion tokens. Each of these changes can influence control. |

The earliest sweep request arrives at 6 + 4 = 10 seconds, already outside the 9.8-second training cap. Every request follows at least one earlier text update. The fresh-state check removes both history and the need to switch. It cannot isolate context length from a midstream text insertion. The shared training procedure is a plausible contributor. The comparison does not establish a training bug or identify a unique cause.

## What would justify retraining?

First separate three possibilities using the same response draws. Compare a prompt at startup, a prompt after a short standing history that fits inside the training horizon including the answer, and a prompt at the same late position after rebuilding a short history. Include a continuation without a prompt. Evaluate on separate development draws before selecting any change.

If the short switch also fails, test a matched pilot with one timed instruction change in training. Pair uninterrupted and switching examples, match motion tokens, update counts and prompt positions, and train both generators on the same splits. Use recorded transitions with verified action boundaries. Keep ordinary single-caption examples as a retention check. Mask inserted text positions from the motion target loss. Confirm with an overfit gate that the second instruction predicts the intended next motion token.

If only the long history fails, compare bounded replay against the continuous history first. A length curriculum should follow evidence that longer exposure helps. Keep seed 2026, paired validation and existing selection rules. Measure walk success, standing false starts, foot sliding, onset jerk and short-clip quality. The A35/T11/summary.csv walking rows show why the motion checks matter. The earlier intervention raised Mamba reversal counts from 5 to 67 and Transformer from 8 to 13 while mean sliding rose from 0.396 to 0.410 and 0.411 to 0.508 m/s respectively. These are separate reversal trials.

No training change or new GPU allocation is part of this audit.
