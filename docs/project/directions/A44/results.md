# A44 | History and prompt control

All 37 validation starts per backbone use matched draws for walk and stand. Each entry counts forward speed above 0.50 m/s under walk in one 0.8-second block. The onset condition receives the first block of recorded motion. The refreshed condition replaces history before every block with 16 tokens encoded from the recorded prefix only. It cannot run live without reference motion.

| Input | 0–0.8 s | 0.8–1.6 s | 1.6–2.4 s | 2.4–3.2 s | 3.2–4 s |
|---|---:|---:|---:|---:|---:|
| Recording | 37 | 36 | 33 | 32 | 27 |
| Mamba free | 15 | 15 | 3 | 2 | 0 |
| Mamba onset | — | 30 | 19 | 6 | 4 |
| Mamba refreshed | 15 | 30 | 28 | 26 | 27 |
| Transformer free | 6 | 3 | 3 | 2 | 3 |
| Transformer onset | — | 25 | 14 | 11 | 4 |
| Transformer refreshed | 6 | 25 | 24 | 23 | 20 |

The first opportunity for refresh to change the onset condition is the third block. It gained 14 and lost five walking cases for Mamba, and gained 11 and lost one for Transformer. In the last block, 21 Mamba and 20 Transformer refreshed histories exceeded the forward threshold even under stand. Only five and six respectively fell below 0.30 m/s horizontal speed. Neither refreshed model passed both prompts on the same clip in that block. Stand is an immediate change after observed motion, so some continued movement can reflect braking time.

This isolates sensitivity to history. It cannot establish why the models learned this behavior. The repeated history intervention changes both motion and tokenization boundaries. One draw per clip and speed thresholds limit generalization. Each block is decoded from 16 history and eight predicted tokens without future blocks. Full sequence replay separately matched all 296 A43 default cases within 0.00001 on each recorded metric. Prefix masking and paired checks passed. See [summary](summary.csv) and [relay](relay.md). The 80.3-second job produced runs/outputs/A44/measures.csv and history-20261221-173209_v2.log. No weights or dissertation claims changed.

## Proposed A45 | Training comparison pending approval

1. Build train-only examples balanced across start, stop, continued walking and continued low motion. Match initial speed and pose across opposite requests. Require real transition labels and audit the targets before training.
2. Compare frozen originals, real-history training and mixed-history training on both generators. Hold crops, steps, seed 2026 and optimizer fixed between training arms. In the mixed arm replace one quarter of eligible prefixes with short detached rollouts from the frozen original. Check end pose and root velocity against training-only tolerances. Retain the real prefix when the target is no longer compatible. Report actual replacement rates. Freeze the tokenizer and text encoder.
3. Require overfit gates. Run five epochs with validation FID selection, patience ten and CE patience zero. Stop if no compatible replacements exist. Record FID, jerk, sliding, per-block response and paired successes on matched fresh validation cases. Allow a braking interval before judging stop requests.
4. Require the mixed arm to beat both controls on late paired success without losing start or stop accuracy or increasing validation FID, jerk or sliding. Use free generation for deployment decisions. No real history refresh after initial conditioning. Proposed cap 45 GPU minutes, 60 elapsed minutes and four short Claude Code reviews.
