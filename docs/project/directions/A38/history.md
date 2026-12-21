# A38-T6 | How much history should cross an instruction change?

Use the 32 frozen A38 histories and identical response draws per generator. At the four-second switch rebuild with 0, 2, 4, 8, 16 or 40 recent tokens. Keep the last eight decoder tokens unchanged. Test three orders in one process.

1. Keep the standing prefix, replay the suffix and append the new request. At 40 tokens require exact reproduction of the continuous answers. At zero this tests the preceding caption alone.
2. Omit the old prefix, replay the motion suffix and append the new request. This diagnostic starts with motion outside the usual training format.
3. Use only the new request followed by the motion suffix. Both orders without the preceding caption must reproduce full reset at zero.

Evaluate every length on both prompts with the original velocity thresholds and physical metrics. Compare each candidate to continuous history within seed. Require more paired successes without additional standing misses, higher mean walking onset jerk, higher mean walking slide or more root jumps, on both models. Check partial resets against full reset separately for the trade-off between response and motion quality. Changes in prefix count also change sequence positions. These are exploratory development comparisons with repeated draws. No fitting or test data. Limit 10 GPU minutes.
