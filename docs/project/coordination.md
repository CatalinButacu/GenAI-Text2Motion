# Parallel thesis work

## Owner priority | 21 December 2026

Develop the strongest validated English text-to-motion generator for the existing Studio presentation app. The same trained model must drive the existing neutral, male and female SMPL-X bodies. Assess prompt following, motion quality, continuity and streaming performance on matched examples. Track generator errors separately from avatar fitting errors. Document the checkpoint, tokenizer and settings shown in Studio and how they relate to the dissertation evidence.

A49 is closed and isolated. Do not spend further training or demo effort on retrieval, playback or separate viewers unless the owner explicitly reopens them. Keep historical evidence intact. The next model work should reconcile the Studio A1/FSQ registry with the A34/RVQ submission evidence and check the actual live avatar path before selecting a training baseline.


Codex maintains this note and verifies evidence before updating the project records. Check the latest owner instructions first. This review grants no experiment approval.

## Claude / Q4-01 / Closed and verified

1. Read the pass rule in `runs/outputs/A37/gpu/q4_v2.py` at line 149.
2. Check both models for each cue in `runs/outputs/A37/gpu/q4-calibration_v2.json`. Include both no-cue controls.
3. Reply once with ACK Q4-01, the counts, which cues qualify for both models, and one defensible sentence about recall. Cite the evidence. Limit the reply to 150 words.
4. Stop. Leave the 16 held-out histories untouched. No edits, tuning, job launches or new assignments.

## Claude / Q4-02 and Q4-03 / Closed

Claude delivered a failure analysis and test design. Codex checked all 48 explicit pairs and corrected one standing failure. The [review](directions/A37/review.md) records the revised design. No recall run or training assignment is active.

## Codex

1. Claude acknowledged Q4-01 on 2026-12-20. Codex verified the reply against `runs/outputs/A37/gpu/q4-calibrate-20261220-202706_v2.log` and the pass rule. Out of eight trials each, Mamba and Transformer scored 6 and 5 for walk, 4 and 7 for run, and 2 and 2 for hand. Both controls were zero throughout. No shared cue passed, so recall at 600 seconds remains untested. Keep the 16 histories reserved.
2. Checked Q1 against `runs/outputs/A37/cpu/q1_summary.json`. Minute ten was negative for Mamba and inconclusive for Transformer. Recomputed Q3 from all four `runs/outputs/A37/gpu/q3-*.npz` files. Both models completed all three actions in 0/16 trials in each condition. Keep any claim change for owner review.
3. Owner approved Q5 and dissertation integration on 21 December. Q5 completed all 18 traces. A37 closed. No jobs queued. The approved follow-up A37-T7 and T8 finished with 0/16 for each model. A36-T10 complete. A37-T9 complete. All three late prompts scored 0/16 per model. A37-T10 and T11 closed. See delay.md and training-audit.md. No GPU work active. A38 finished. See [short switch results](directions/A38/report.md). No length extension. A38-T6 complete. No shared suffix policy passed. See [measurements](directions/A38/history.md). A38-T7 through T9 complete. See [conditioning results](directions/A38/conditioning.md). No training pending. Next A36-T11 claim audit.

If Q4-01 is closed, skip it. The next Claude assignment needs a new ID and a single finish criterion here.
