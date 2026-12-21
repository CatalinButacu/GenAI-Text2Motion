# A37 | Streaming checks | 21 December 2026

## What changed over time?

[Motion](motion.csv) uses all 480 rows of `runs/outputs/A37/cpu/q1_timelines.csv`. Within each policy, pair minutes 1 and 10 by timeline. Resample eight differences with replacement 20,000 times using NumPy default_rng(2026), sharing the index matrix across rows. Take percentiles 2.5 and 97.5 of the resampled means. These exploratory intervals omit training variance. The scoring code in `cpu/q1.py` carries three frames across minute boundaries. Keep the original A34 estimates for its own table.

Continuous Mamba mean jerk by minute was 1.978, 2.290, 2.287, 2.220, 2.203, 2.267, 2.240, 2.235, 2.230 and 2.185. The early rise matters more than a story of steady deterioration. Prompt schedules may contribute. In the separate switch experiment, the walk succeeded on just one of 16 updated Mamba histories and zero Transformer histories. Recompute from the four `gpu/q3-*.npz` hit arrays by concatenating batches, summing over histories and requiring all three hits for sequence success.

## Q4-02 | Direct control

[Cue failures](cue.csv) classify raw explicit pairs from `gpu/q4-calibration_v2.json`. The first fails at or below center plus margin and the second at or above center minus margin. All ten failed locomotion pairs missed the first threshold. One Mamba run pair also failed the second, correcting Claude's claim that standing never failed. Matched neutral inputs are identical by construction. The shifted neutral pairs also scored zero here. This does not establish a population false-positive rate of zero.

## Q4-03 | Conditional recall protocol approved on 21 December

The original shared gate failed. Preserve that outcome and the 16 reserved histories. This proposal asks a narrower question about trials where both generators reproduced the opening cue. It cannot establish recall across arbitrary prompts.

1. Freeze the walk and stand captions, scoring frames 10 through 69, and thresholds above 0.50 and below 0.30 m/s. Precommit 64 new ordered seeds disjoint from all calibration, development and reserved seeds. Keep weights and sampling fixed.
2. Before running any delayed branch, screen the opening pairs. Record all 64 outcomes per model. Keep the first 16 seeds passing for both models. Stop as untestable if fewer qualify. Shared entry avoids comparing different selected populations. Claude's per-model selection would allow this confound.
3. Replay the same neutral motion tokens after each opening until 600 seconds. Generate a single four-second answer with matched draws under continuous query, continuous no query and reset query. Swap cue order as a label check. Verify identical recent input and a genuinely cleared reset state. The repeated neutral sequence limits generalization to natural streams.
4. Score strict paired success using the frozen thresholds. For each model require at least 25 percentage points gain over each control and a positive lower bound for each paired difference. Use simultaneous 95% coverage across four contrasts via Bonferroni-adjusted exact binomial bounds on the two discordant probabilities per contrast (one-sided tail 0.05/8 each). Subtract the adverse upper bound from the beneficial lower bound. Report discordances, denominators and all screened counts. Otherwise report insufficient evidence. No tuning or additional draws.

## Training decision

Keep A35-T34 on hold. The [T54 comparison](../A35-night/T54-contrasts.csv) failed its two-family criterion. In Transformer walking, response jerk increased by 0.147 while onset jerk changed by -0.063. For Mamba walking, onset jerk and slide changed by +0.050 and +0.006 with intervals spanning zero. Use the measured estimates in place of a blanket statement that costs never increased. The replay verifies implementation consistency. It supplies no additional independent cases. No additional training is justified by this comparison.

## Conditional follow-up completed

The protocol and runner were frozen at ea6bb21 before screening. The runner imports the archived A37 GPU helpers and A34 models. The hashes in conditional-plan.json identify the probe files. Keep those local archives with the project. Original guard log prefix was runs/outputs/A37/gpu/conditional-20261221-110110_v2. Elapsed time was 709.9 seconds.

[Screen](conditional-screen.csv) yielded 40 and 34 direct passes with 24 joint successes. The first 16 passed the opening and swapped label checks again. All matched motifs and reset answers were identical within pairs. [Scores](conditional-scores.csv) show zero strict delayed successes for either generator. [Contrasts](conditional-contrasts.csv) show no paired advantage. The original held-out set remains unused. A reference to the same action may elicit the most recent standing motion. The test leaves internal retention unresolved.
