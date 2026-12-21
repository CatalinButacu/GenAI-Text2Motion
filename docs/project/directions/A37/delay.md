# A37-T10 | When does a walking instruction fail?

Freeze the 16 selected paired histories from T8 and T9. Use the same frozen generators, prompts, TF32, four-second answers and sampling uniforms. Measure forward velocity on frames 10 through 69. Report walk above 0.50 m/s, stand below 0.30 m/s and joint success. The walk count is primary. Compare histories within seed and model. Report every delay without choosing a cutoff from these data.

Delays are seconds after the six-second opening. Query at 4, 10, 30, 60, 120, 300 and 600 seconds. At 594 seconds also reproduce T9's absolute 600-second fork exactly as a replay check. Branch requests from copies. Never feed an answer back into the delay trajectory.

Replay the original standing motif or a mixed version replacing the first 12 tokens in each 20-token half with the corresponding walking tokens from the successful opening. Share the walking tokens across both directions. The final eight decoder inputs are identical between conditions at every fork. Keep the standing text prefix unchanged. This forced periodic intervention varies recent motion while retaining the same text schedule. It does not simulate natural free-running movement.

Include a fresh-state direct prompt with the same response draws, independent of the selected opening draws. It has no standing context. A deficit at four seconds would preclude assigning onset to a later delay. Use all observations descriptively. No new training, tuning or reserved histories. Stop after the scheduled replays or 30 GPU minutes.
