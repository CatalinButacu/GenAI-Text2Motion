# A38-T6 | How much history should cross an instruction change?

Use the 32 frozen A38 histories and identical response draws per generator. At the four-second switch rebuild with 0, 2, 4, 8, 16 or 40 recent tokens. Keep the last eight decoder tokens unchanged. Test three orders in one process.

1. Keep the standing prefix, replay the suffix and append the new request. At 40 tokens require exact reproduction of the continuous answers. At zero this tests the preceding caption alone.
2. Omit the old prefix, replay the motion suffix and append the new request. This diagnostic starts with motion outside the usual training format.
3. Use only the new request followed by the motion suffix. Both orders without the preceding caption must reproduce full reset at zero.

Evaluate every length on both prompts with the original velocity thresholds and physical metrics. Compare each candidate to continuous history within seed. Require more paired successes without additional standing misses, higher mean walking onset jerk, higher mean walking slide or more root jumps, on both models. Check partial resets against full reset separately for the trade-off between response and motion quality. Changes in prefix count also change sequence positions. These are exploratory development comparisons with repeated draws. No fitting or test data. Limit 10 GPU minutes.

## Results from 21 December

Frozen at 9211663. Wall time 162.5 seconds. Local log runs/outputs/A37/gpu/history-20261221-124034_v2.log. The eight history archives in runs/outputs/A38 match the original continuous and reset tokens at all endpoints. The [summary](history-summary.csv), [paired comparisons](history-contrasts.csv) and [cases](history-cases.csv) use the GPU scores. The order labels are both for old caption, motion, new request, last for motion then new request and first for new request then motion. Zero-token first and last are duplicate controls.

The four-token last versus first contrast was 21 versus 1 Mamba pairs, with 21 wins and one loss. The Transformer had four successes each, with four wins and four losses. Against full reset, four-token last gained ten and lost five pairs for Mamba but increased sliding and onset jerk. It lost 14 and gained zero pairs for the Transformer. No shared setting passed the prespecified comparison to continuous history. These settings were compared on the same development draws. Keep the existing defaults.

A separate CPU decode reproduced the binary classifications for all 2304 answers, including the duplicate reset controls. Maximum absolute differences were 0.000118 m/s in forward velocity, 0.01691 cm/frame cubed in onset jerk and 0.00547 m/s in sliding. Jump counts matched. Three focused tests, Ruff and Pyright passed. The repository maintenance checker excludes docs. No full test suite was run.
