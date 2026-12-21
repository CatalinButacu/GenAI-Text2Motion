# A48 | Separate root trajectory and body

Keep the original Studio path. This prototype tested a deterministic straight-line trajectory planner and two frozen A46 generators. It did not train a trajectory network. The body received the predicted mean forward speed of each eight-token block. The correction translated the whole skeleton horizontally without changing joint positions relative to the root. It did not solve leg poses or guarantee a planted foot.

## Matched outcomes

Each count is out of 32 histories. Speed pairs pass both the walk and stand requests after 0.8 seconds. The next columns also require two changes of leading ankle and limit grounded foot sliding on the walk request. Slide is mean walking foot speed during estimated contact in m/s.

| Model | Method | Speed pairs | Pairs at 0.25 | Pairs at 0.533 | Slide |
|---|---|---:|---:|---:|---:|
| Mamba | Original | 4 | 0 | 4 | 0.288 |
| Mamba | Constant A46 | 9 | 0 | 8 | 0.322 |
| Mamba | Planned input | 5 | 1 | 5 | 0.305 |
| Mamba | Forced path | 25 | 0 | 1 | 0.934 |
| Mamba | Contact correction | 6 | 2 | 4 | 0.290 |
| Transformer | Original | 0 | 0 | 0 | 0.357 |
| Transformer | Constant A46 | 3 | 0 | 2 | 0.349 |
| Transformer | Planned input | 6 | 0 | 5 | 0.308 |
| Transformer | Forced path | 24 | 0 | 0 | 0.963 |
| Transformer | Contact correction | 4 | 2 | 4 | 0.281 |

The forced path gave 15/16 starts and 16/16 stops for each backbone on speed alone. It also carried poses across the floor. The contact solver reduced sliding at the cost of forward travel. Its transition jerk exceeded planned input alone for both generators. Root translation preserved the exact sequence of detected ankle alternations. Moving the root alone cannot generate missing steps.

The initial 0.25 m/s screen was strict. All 37 recorded A42 forward-travel clips passed the alternation check but only 13 passed that slide limit. The second screen uses the 90th percentile of those recordings (0.5332 m/s), added after inspecting the first results. Both screens are diagnostics. They do not prove realism. The solver uses a full generated window, so latency and online feasibility remain untested. Only straight paths were requested.

## Evidence

[Protocol](relay.md), [main results](summary.csv), [reference clips](reference.csv), [sensitivity](sensitivity.csv). Frozen seed-2026 rollouts used 32 new validation clips, 16 per initial state, and identical draws across all conditions. The 384 generated sequences yielded 640 scored outcomes including the two corrections. Speed and slide agreed with repository metrics on all 384. The GPU job finished in 20.2 seconds. Raw data and paths-20261221-214224_v2.log are in runs/outputs/A48.

From the repository root with the repository and src on PYTHONPATH, run analyze.py, reference.py and sensitivity.py against the saved outputs. Run pytest on test_contact.py. No deployment, training or dissertation changes.

A useful follow-up would be to test whether a small library of recorded stepping cycles can provide plausible body motion under the same plan. Compare body-relative stepping and stance speed before considering a learned leg controller.
