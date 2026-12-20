# A35 | What happens when the instruction changes?

**Follow-up, 20 December.** [Repeated switches](T42.md) weakened by the third instruction for Mamba. [Event retrieval](T43.md) gave one extra correct Mamba direction across 128 cases versus omission. [One-second reminders](T44.md) increased direction counts and jerk at reminder times for both models. Hold the ten-minute run.

## Initial single-switch study

20 December 2026 · T37–T41 · Exploratory validation · [Plan and selection rules](../A35-night.md)

**Keep the last four seconds as an experimental comparison.** Mamba followed opposite directions more often after a shorter replay. This tests immediate control after 32 seconds. It leaves delayed recall, retrieval, repeated switching and the cause of the failure open. No weights, production settings or submitted claims changed.

## One switch, fresh captions

Each cell has eight edited validation caption pairs and eight draws per pair. Initial prompts name the intended activity. Mamba's prior mean horizontal speed was similar for both initial prompts, so these labels cannot establish an effect of actual standing versus walking. Each model generated its own history. Every policy and both directions shared the same history and random draws within a pair.

| Initial prompt → target | Mamba full → short | Gain in percentage points (95% interval) | Transformer full → short |
|---|---:|---:|---:|
| Stand → hand | 1 → 18 | +26.6 (15.6 to 39.1) | 7 → 12 |
| Walk → hand | 0 → 14 | +21.9 (14.1 to 29.7) | 6 → 9 |
| Stand → walk | 0 → 25 | +39.1 (23.4 to 51.6) | 15 → 14 |
| Walk → walk | 4 → 23 | +29.7 (14.1 to 46.9) | 0 → 9 |

Both directions must have the intended sign over four seconds, using wrist height difference or body-relative travel. Small movements can pass. Intervals use 10,000 paired caption resamples with all eight draws kept together. They describe caption variation at seed 2026. Shared draws across initial prompts preclude treating the 256 pairs as independent. See [scores](T40-summary.csv), [caption results](T40-per_prompt.csv) and [contrasts](T40-contrast.csv).

**The preset motion criterion failed.** Mamba walk → hand onset jerk increased by 0.162 cm/frame³ (95% interval −0.273 to +0.893). The rule uses the observed mean. The interval leaves the direction of the true change uncertain. Jerk averages third position differences across joints over the three windows spanning the switch at 20 fps. Walking slide fell from 0.461 to 0.297 m/s after the stand prompt and 0.446 to 0.335 after the walk prompt. Repeating the new instruction every second with short history yielded 123/256 correct versus 80/256 with one instruction and 5/256 with full history. Slide rose to 0.401 and 0.471 m/s with reminders. This secondary comparison did not replace the primary choice.

## How we chose the comparison

1. [T37](T37-summary.csv) varied the earlier forced blocks while holding the final four seconds fixed. At 32 seconds, Mamba averaged 0.25, 0.75 and 0.50 correct pairs out of 32 for stand, walk and mixed blocks. Seams and the initial stand prefix limit interpretation.
2. [T38](T38-summary.csv) removed seams by continuing generated motion. With 0, 4, 16 and 32 seconds of history, Mamba scored 13, 8, 0 and 0 out of 32. Transformer scored 19, 11, 8 and 8. The first two lengths reproduced T35 tokens.
3. [T39](T39-summary.csv) compared full, full with reminders, short, short with reminders and empty history. Mamba scored 0, 0, 15, 23 and 13 out of 32. Both short arms improved both cues. Onset jerk tied and walking slide favored one instruction. T40 froze that choice before replication.

## Two separate checks

**Decode fixed tokens.** [Streaming playback](T41-playback.csv) used four-token chunks, eight past tokens and zero lookahead. All 2,560 pair decisions and individual signs agreed with joint decoding. No horizontal root step exceeded 25 cm. This checks these metrics only.

**Regenerate from the same history.** [Token-by-token state reconstruction](T41-step_summary.csv) yielded Mamba full → short counts of 0 → 24, 1 → 20, 1 → 17 and 7 → 22 in table order. Total successes rose from 9 to 83. Walk → hand onset jerk again rose (2.118 → 2.294), while walking slide fell in both cells. Transformer scored 7 → 8, 4 → 8, 18 → 13 and 0 → 14. Its stand → walk decline also persisted. This sensitivity check reuses the replication inputs.

[Numeric comparison](T41-numeric.csv) shows a mean first-step total variation distance of 0.000279 for Mamba before sampling, over 1,024 motion classes per codebook. Even so, 9.2% of first-step codebook entries and 88.0% across the response differed. The [sampler](../../../../src/text2motion/generation/model/sampling.py) sorts probabilities before top-p sampling. Small changes can reorder similar probabilities, so identical uniforms can select different codes. Later steps condition on sampled codes. This is a plausible contributor, not a measured causal breakdown. Compare grouped results across execution paths and avoid promising identical motion.

## Why a repeat request needs a control

[Archive audit](T41-ordering.csv) recomputed 960 query features from 96 existing A34 streams. At minute ten, continuous Transformer ordered 8/8 pairs correctly both immediately before and during the request. Both signs were correct for 2/8 before and 6/8 during. Continuous Mamba ordered 5/8 during but had 0/8 with both signs correct. The original ranking remains valid.

Across the ten Transformer queries, 40/80 pairs met both signs before and 41/80 during, with 33 retained, eight gained and seven lost. These are repeated measurements on eight pairs. The adjacent four seconds may reflect persistence or decoder context. A matched continuation without a request is needed to isolate a response.

## Next decision

Propose a short repeated-switch validation with full versus four-second history. Fork a no-request continuation at each switch with identical draws. Measure newly correct pairs, lost pairs, slide, onset jerk and jumps per switch. Require improvements in both cue families without higher mean motion costs before a longer test. Keep delayed recall separate. A retrieval arm would need a matched irrelevant-memory control.

Two useful design references are [DART §3.1](https://arxiv.org/html/2410.05260v1), which conditions eight future frames on two history frames and text, and [MotionStreamer](https://openaccess.thecvf.com/content/ICCV2025/papers/Xiao_MotionStreamer_Streaming_Motion_Generation_via_Diffusion-based_Autoregressive_Model_in_Causal_ICCV_2025_paper.pdf), which uses progressive text inputs in autoregressive latent generation. Neither establishes the right history length for our models.

## Reproduction

Run `.venv/Scripts/python.exe docs/project/directions/A35-night/render.py` from the repository root to regenerate the two-page PDF from the tracked tables. Raw inputs and execution scripts remain local under `runs/outputs/A35/T37` through `T41`. T40 uses study.py, prompts.json, seeds.npy, score.py and contrast.py. T41 uses audit.py, playback.py, step.py and step_score.py. The scorer checks the frozen A34-T10 checkpoint hashes. Validation used TF32 and timeline indices 1066–1193. The tables alone cannot regenerate samples.
