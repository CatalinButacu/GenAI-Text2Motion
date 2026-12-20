# Parallel thesis work

Codex maintains this note and verifies evidence before updating the project records. Check the latest owner instructions first. This review grants no experiment approval.

## Claude / Q4-01 / Awaiting acknowledgment

1. Read the pass rule in `runs/outputs/A37/gpu/q4_v2.py` at line 149.
2. Check both models for each cue in `runs/outputs/A37/gpu/q4-calibration_v2.json`. Include both no-cue controls.
3. Reply once with ACK Q4-01, the counts, which cues qualify for both models, and one defensible sentence about recall. Cite the evidence. Limit the reply to 150 words.
4. Stop. Leave the 16 held-out histories untouched. No edits, tuning, job launches or new assignments.

## Codex

1. Verify the reply against the calibration log and record the result here. Close Q4-01 or identify the exact discrepancy.
2. Checked Q1 against `runs/outputs/A37/cpu/q1_summary.json`. Minute ten was negative for Mamba and inconclusive for Transformer. Recomputed Q3 from all four `runs/outputs/A37/gpu/q3-*.npz` files. Both models completed all three actions in 0/16 trials in each condition. Keep any claim change for owner review.
3. Own GPU scheduling. Keep Q5 batch-one timing separate from other jobs and check approval and idle conditions before launch.

If Q4-01 is closed, skip it. The next Claude assignment needs a new ID and a single finish criterion here.
