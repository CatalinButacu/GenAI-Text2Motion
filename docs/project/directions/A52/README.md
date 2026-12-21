# A52 | Does a shorter history help across commands?

Both A50 pilots improved walk and stop transitions with one retained token compared with 16. The gain did not generalize to every command. Keep Studio settings unchanged.

| Target | Mamba fresh | Mamba 0 / 1 / 16 | Transformer fresh | Transformer 0 / 1 / 16 |
| --- | ---: | ---: | ---: | ---: |
| Stand or stop | 51 | 27 / 26 / 8 | 47 | 25 / 22 / 9 |
| Walk forward | 32 | 32 / 19 / 2 | 38 | 38 / 15 / 3 |
| Forward speed at least 2 m/s | 0 | 0 / 1 / 0 | 3 | 3 / 1 / 0 |
| Turn in place | 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| Wave right hand | 6 | 6 / 0 / 2 | 6 | 6 / 4 / 1 |

Each cell uses the same 64 fresh sampling draws. A fresh start must pass the target check while the source prompt fails that check. A transition also requires the starting motion to pass its own check before the switch. The stop cue changes walking to standing. All other cues begin standing. The unchanged branch uses the same intervention. Draws are shared across conditions, so the 1,920 rows are dependent. Fresh results repeat across settings. The 20,000 paired bootstrap intervals and two-sided exact McNemar tests are exploratory. Each model represents a single checkpoint.

At four seconds change the prompt and retain 0, 1 or 16 tokens at that anchor. All other anchors have capacity 16. Score the next four seconds. The center three seconds determine walking (0.5 to 2 m/s forward), standing (horizontal speed below 0.3 m/s) and fast motion. Turning requires at least 90 degrees of net shoulder heading change with speed below 0.5 m/s. Waving requires ten elevated wrist frames and two lateral reversals. These are kinematic proxies. Mean transition jerk was lower at one token than zero in all ten model/action comparisons. Mean foot sliding was lower in eight, with stopping the exception for both.

The running threshold passed only 1 of 285 training clips with matching captions and at least 80 frames. Their median forward speed was 0.542 m/s. After a reset the running prompt produced medians of 0.875 and 1.092 m/s for Mamba and Transformer. This check cannot establish gait recognition. Turning and waving passed in 78/433 and 22/90 first windows. Whole-clip labels may describe later motion. Inspect examples before interpreting automatic hits as semantic success.

## Reproduction and training handoff

Run study.ps1 and report.py from the repository root with the A50 pilots. Local raw data lives under runs/outputs/A52. Run audit.py and candidates.py with the repository and src on PYTHONPATH. The latter scans the legal training split at eight-frame strides and excludes the A50 pilot examples and strict validation. candidates.csv records one 80-frame window per clip, with zero-based caption line and start frame. The 261 turns and 37 waves are automatically screened training candidates. Keep independent caption checks for evaluation to avoid rewarding the screening rule alone.

The 30 body checks use the first draw at one token for each command and checkpoint on three avatars. Each covers eight transition frames. Fit errors ranged from 3.7 to 5.5 cm. These checks cover mesh integrity only.

## Proposed A53 | Paired training

Review balanced turn and wave windows. Fine-tune both pilots for five epochs with 32 examples per action plus 192 general and walk/stop examples per epoch. Keep the tokenizer and encoder frozen. Use seed 2026, overfit gates, matched batches, validation FID selection and logged validation CE. Compare against both parents on fresh prompt variants, independent motion checks and strict validation. Recheck all three avatars. Keep Studio unchanged unless broader action response improves without losing walking, stopping or motion quality. Budget 60 minutes, 40 GPU minutes and two worker reviews. Await owner approval.
