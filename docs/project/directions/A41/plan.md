# A41 | Frozen Studio candidate selection

Approved 21 December. Budget 20 GPU minutes, 35 minutes total, two read-only reviews. No training. Use the original A1 weights in TF32 with seed 2026. Use 32 new standing prefixes per backbone, with both requests sharing the same draws. Compare the first draw with best of four at 16 and 4 retained tokens. At four tokens restore history growth at the next anchor.

Select before sampling the suffix. Decode only the last eight history tokens and first eight proposed tokens. Rank by forward velocity capped at 0.8 m/s for walk or negative root speed for stand, subtracting 0.35 times seam jerk and 0.5 times sliding. Record the choice. Continue all candidates with identical future draws to estimate availability separately from selection. Score only the final 64 frames for response using the A39 velocity thresholds. Measure seam jerk and post-switch foot sliding as in A39.

Require more paired successes and walks than default, no fewer stands, no higher mean jerk or sliding, and warm single-request p95 below the 800 ms anchor period before integration. Keep the two requests separate from unrestricted caption support. Time synchronized candidate generation and scoring with encoded captions, excluding display and transport.
