# Evidence already collected

[Back to the weekly plan](WEEK.md) · [Next action](RUN.md)

## 1. The question we are studying

Can a model distinguish a request to turn from a request to continue straight, including instructions such as “walk without turning”? A useful model must follow the requested movement, keep its heading when asked, preserve smooth motion and drive the three existing SMPL-X bodies. Assess generated motion before fitting a body. Good mesh fits alone say nothing about caption accuracy.

## 2. Decisions to carry forward

| Stage | What was learned | Consequence |
| --- | --- | --- |
| A34–A36 | The locked comparison uses RVQ generators. The dissertation has frozen results, with a specific historical heading path. | Preserve [the checkpoint lock](../../../../runs/outputs/A34/T10/lock.json) on the local PC. Keep new results in a separate case study. |
| A37–A49 | Earlier experiments covered streaming, switching, history, velocity, root/body control and an optional viewer. | Consult [the register](../../epics.csv) if needed. The owner closed the side viewer and returned to trained generation in Studio. |
| [A50](../A50/relay.md) | Matched screening favored the A34 systems over A1. The small Mamba caption gain reversed on the full split. Live mode had disabled the user's SMPL-X choice. | Restore live fitting, use each tokenizer's own normalization, and rely on full validation. Six 64-second streams and 18 short fits passed. |
| [A51](../A51/README.md) | After standing, one history token gave paired walk/stand success of 25/64 and 18/64 for Mamba and Transformer, versus 3/64 each with 16 tokens. Zero tokens gave 28/64 and 36/64 with more jerk. | One token was an experimental compromise. The difference between architectures at one token was inconclusive. Keep the distinction between switching and fresh starts. |
| [A52](../A52/README.md) | Both A50 pilots failed all 64 direct turn trials and passed six direct waves each. The speed threshold identified just 1/285 training clips with running captions. | Check the representation. Avoid claims about running from the speed proxy. The legal shortlist had 261 turns and 37 waves. |
| [A53](../A53/README.md) | Five epochs of turn/wave adaptation did not improve both goals. Re-encoding and decoding 32 selected training turns reduced median shoulder rotation from 165° to 17.6°. | Neither checkpoint was promoted. Investigate decoding before blaming text conditioning. |
| [A54](../A54/README.md) | Training reconstruction applied the learned heading head. Historical token decoding skipped it. Applying it recovered 32/32 selected training turns and raised validation turn passes from 7 to 72 of 88. Straight reconstruction error fell from 9.03° to 1.40°. | Generated A34 motion still passed only 4/64 turn prompts per model and drift increased. Keep the correction opt-in. The 72/88 result is reconstruction, never text generation. |
| [A55](../A55/README.md) | Five epochs with cumulative yaw supervision changed Mamba turn hits from 13 to 12 and Transformer from 4 to 7 of 64. Both drifted more. With identical draws, adding “without turning” increased average drift in all four checkpoints tested. | Use corrected A34 as parent and A55 as the training comparison. Test paired caption forms on fresh wording. No A55 promotion. |

A54 and A55 used different prompts and draws. Their raw success counts cannot establish a training effect. Local history anchors include `82ec255` (A50), `2e24411` (A51), `07b9884` (A52), `fe645ba` (A53), `89c4e78` and `2bc938c` (A54), and `e81386b` (A55).

## 3. What A56 actually trained

1. Start each twin from its original A34 check080 generator and frozen RVQ check100 tokenizer. A55 and A56 are sibling adaptations. A56 did not continue from A55 weights.
2. Reuse [A55 clip IDs and offsets](../A55/samples.csv) and local `runs/outputs/A55/windows.json`. Use 64 turns, 64 walks, 32 standing clips and 96 general English replay clips. Each is 80 frames at 20 fps. Keep 32 other clips for diagnostic validation cross-entropy.
3. Alternate affirmative and negated captions on the first 160 examples. With five epochs each clip sees one form three times and the other twice. Clip parity counterbalances the order. The 96 general captions stay unchanged.
4. Predict motion codes with teacher forcing. Keep the A55 token cross-entropy and cumulative yaw loss. On the first eight tokens, penalize the model when the intended caption fails to beat the wrong caption by 0.05 in average token loss. Pair turns against walking and walking or standing against turning. Total loss is token CE plus 0.1 times yaw loss plus 0.2 times the contrast penalty. See [adapt.py](adapt.py).
5. Use seed 2026, AdamW at 0.000002, batch size 16 and identical sample order. The overfit gates passed at 13 updates for Mamba and 28 for Transformer. Restore parent weights before training. Each ran 80 optimizer steps over five epochs. Only one scheduled validation check occurred, so patience did not trigger.
6. Validate with corrected heading decoding on 595 strict IDs yielding 670 scored segments. Use validation FID for selection. Log CE separately. No test access. GPU libraries warned that repeat runs may not be bit-identical.
7. Save under `runs/outputs/A56/`. Both SHA-256 digests matched `adapt-result.json`. Prefixes are `eaf9dbb92991` for Mamba and `6d27e96586cf` for Transformer. Both Copilot reviews finished. Ruff, Pyright and the project problem check passed. The focused Studio and heading suite passed 70 tests.

## 4. Validation already measured

| Model | Version | FID ↓ | Top-one caption retrieval ↑ | Foot sliding m/s ↓ |
| --- | --- | ---: | ---: | ---: |
| Mamba | A34 corrected | 1.0935 | 20.78% | 0.2837 |
| Mamba | A55 | 1.2503 | 20.47% | 0.3177 |
| Mamba | A56 | 1.0549 | 19.06% | 0.3108 |
| Transformer | A34 corrected | 1.0005 | 22.19% | 0.2689 |
| Transformer | A55 | 1.0904 | 23.28% | 0.3347 |
| Transformer | A56 | 1.2355 | 21.72% | 0.3222 |

Sources are [cached A34 and A55 scores](../A55/validation.csv) and the [local A56 result](../../../../runs/outputs/A56/adapt-result.json). Mamba improved FID versus its parent while caption retrieval and sliding worsened. Transformer regressed on all three versus its parent. The remaining question is whether the specific paired instruction behavior improved. The generated trials and A56 avatar fits are still pending.

## 5. Where to look

- [Entry names](../../../../configs/studio_thesis.yaml) and [corrected config](../../../../configs/generator/studio_a34/heading.yaml) identify the Studio pipeline.
- [A52 checks](../A52/actions.py) define kinematic thresholds. [A54 probe](../A54/probe.py) defines heading measurement.
- [A56 evaluation](evaluate.py) contains the actual prompts, model order and mesh checks. [Report](report.py) computes the tables. The launcher imports helpers from A50, A52 and A54.
- For a paper table, use the result CSVs and their protocol. Keep conversation snippets and generated agent opinions out of the evidence.
