# Thesis chain

Read this first in every session. Update the Now section at every step.

## Root question (owner, 2026-12-08)

Can a text-to-motion system stream motion without end, at bounded cost, and still remember the past?

The means: two matched twins share one causal RVQ tokenizer at 20 fps. They differ only in the sequence mixer.

- Mamba keeps a fixed state (15,553,480 parameters).
- Transformer keeps a growing cache (15,269,000 parameters).

## Sub-questions and their state (docs/paper/CLAIMS.csv, 62.5% done)

- Q6 short-clip quality: C01 to C04 audited, all unguided. The guided test pass changes C02 and C04. The owner decides.
- Q5 cost: the Mamba state is 0.77 MB and constant. The cache grows 12.3 MB per minute (C05, C21). The Transformer misses real time from minute 17 (C22). C22 was measured unguided and needs a guided rerun.
- Q1 continuity at minute 10: Mamba fails (C08). The Transformer passes on jerk (C09).
- Q2 prompt memory: holds in 3 of 6 cells (C10).
- Q3 story memory: a new instruction at 588 s is not executed (C11).
- Q4 history memory: delayed recall fails for both twins (C12 to C14).
- System: tokenizer causal (C15), twins matched (C16), heading restored (C17).
- Demo: Studio live (C18, measuring). Writing: citations (C19) and 40 pages (C20) open.

## Why the current work exists

The owner said "B, improve first" on 2026-12-22. The generator was weak (validation FID 1.2, R@1 21%), so every answer above rested on it. Epic A58 asks how far the twins can move toward published HumanML3D quality.

## What A58 found

1. Guidance 6, with no training, cut validation FID from 1.2 to 0.25 and lifted R@1 from 21% to 37-42%. Real motion reaches R@1 49%.
2. On the guided test pass, FID is 0.891 for Mamba and 0.754 for the Transformer. R@1 is 39.8% and 43.7%.
3. The weakness left is jerk: 1.10-1.13 cm/frame³, against the tokenizer floor of 0.68 and real motion at 0.56. The generator causes most of it, not guidance.

## Now

A58: fix the training stage. The generator does not yet have thesis quality (owner, 2026-12-23).

- Suspected fault: the 8 residual codes of a step are predicted independently, although each one corrects the ones before it. Validation loss per code rises from 2.4 to 6.4 (random is 6.93).
- Test 1, half done: a small head where each code sees the earlier ones, against an equal-size control. Transformer at guidance 4: jerk 1.184 against 1.195, FID 0.323 against 0.276. No clear gain yet. Mamba is running. The Transformer cell at guidance 6 was lost when the laptop slept and will be scored again.
- Rule: the head wins if, at guidance 6 in both twins, jerk falls by at least 0.05 and FID does not rise.
- Test 2, queued: where the jitter enters. It compares true history with own history, and true codes with sampled codes per level.
- Paused at epoch 22: the smoothness-loss fine-tune of Mamba. It can resume.
  log: D:/thesis/runs/outputs/A58/depth_pilot/mamba.log
  log: D:/thesis/runs/outputs/A58/jitter_source/probe_transformer.log
- Next: if the head wins, build it into both twins and retrain them. If not, treat the source that test 2 finds.

## Open owner questions

1. Report both test passes (unguided first, guided second) and update C02 and C04?
