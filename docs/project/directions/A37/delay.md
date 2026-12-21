# A37-T10 | When does a walking instruction fail?

Freeze the 16 selected paired histories from T8 and T9. Use the same frozen generators, prompts, TF32, four-second answers and sampling uniforms. Measure forward velocity on frames 10 through 69. Report walk above 0.50 m/s, stand below 0.30 m/s and joint success. The walk count is primary. Compare histories within seed and model. Report every delay without choosing a cutoff from these data.

Delays are seconds after the six-second opening. Query at 4, 10, 30, 60, 120, 300 and 600 seconds. At 594 seconds also reproduce T9's absolute 600-second fork exactly as a replay check. Branch requests from copies. Never feed an answer back into the delay trajectory.

Replay the original standing motif or a mixed version replacing the first 12 tokens in each 20-token half with the corresponding walking tokens from the successful opening. Share the walking tokens across both directions. The final eight decoder inputs are identical between conditions at every fork. Keep the standing text prefix unchanged. This forced periodic intervention varies recent motion while retaining the same text schedule. It does not simulate natural free-running movement.

Include a fresh-state direct prompt with the same response draws, independent of the selected opening draws. It has no standing context. A deficit at four seconds would preclude assigning onset to a later delay. Use all observations descriptively. No new training, tuning or reserved histories. Stop after the scheduled replays or 30 GPU minutes.

## Verified results

Frozen at 1051213. Wall time 1460.4 s. Local archive runs/outputs/A37/gpu/delay-20261221-115410_v2.log and 16 NPZ files. The [case table](delay-cases.csv) contains 544 rows, including fresh controls and the 594-second check. The repeated delay rows share 16 draws per model. The same fresh tokens appeared under both history runs. Every standing replay at 594 seconds reproduced the saved direct answer tokens. The final eight context tokens matched across histories at each delay.

[Counts](delay-summary.csv) and [paired differences](delay-pairs.csv) show fresh walking successes of 10 and 11 for Mamba and Transformer, falling to 1 and 4 after four seconds of standing. The mixed Transformer history produced 3 walking hits and 8 standing hits at 600 seconds with no joint successes. The mixed Mamba history produced no walking hits at any measured delay. For the [motif check](delay-motifs.csv), decode each 40-token cycle on CPU with the locked RVQ after prepending the last eight tokens. Exclude the prepended frames and average the norm of horizontal root steps times 20.

The repeated motion phase differs between delays ending midway through a cycle and delays ending on a complete cycle. The study is descriptive. The [training audit](training-audit.md) distinguishes the early control deficit from evidence about causation.
