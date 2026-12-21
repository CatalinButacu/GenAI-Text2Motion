# A42 | Where forward motion breaks down

The frozen Studio tokenizer preserved forward travel on all 37 selected validation clips during a full round trip. Median forward speed in the last 3.2 seconds changed from 0.815 to 0.775 m/s. This check covers speed on complete recordings. It cannot rule out tokenization errors at a truncated boundary or defects in gait.

| Model | First 0.8 s above threshold | Next 3.2 s above threshold | Next 3.2 s with real onset supplied | Both prompts correct with real onset |
|---|---:|---:|---:|---:|
| Mamba | 15 | 1 | 11 | 3 |
| Transformer | 6 | 1 | 10 | 2 |

Each column has 37 trials per model. The first two columns use a low-motion prefix only. Of the starts above 0.50 m/s, 14 Mamba and five Transformer outputs fell below or equalled the threshold in the second window. Supplying 16 real frames gained 11 late successes and lost one for Mamba. Transformer gained nine and lost none.

Each control uses the same motion and random draws with a stand request. Low horizontal speed below 0.30 m/s fell from 29 to 15 cases for Mamba and from 27 to 13 for Transformer with supplied steps. Both models kept walking above 0.50 m/s on four stand requests with those steps. The extra history helps continuation but does not establish reliable instruction following.

[Protocol](plan.md) and [summary](summary.csv). One draw per clip, seed 2026. Start labels use root velocity. The model receives precomputed features, which may contain temporal smoothing. Separate prefix encoding passed the masked-feature check. The supplied condition changes the motion and the history window, and is diagnostic only. This experiment used A1 Studio models and changes no dissertation claim.

Evidence in runs/outputs/A42 includes measures.csv, diagnose-result.json and diagnose-20261221-171543_v2.log. Run report.py from the repository root to regenerate the summary. Before training, compare the same clips with and without the eight-token context rebuild and trace speed by block under identical draws.
