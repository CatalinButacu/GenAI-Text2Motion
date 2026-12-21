# A42 | Start or sustain walking

Approved 21 December. Budget 16 GPU minutes, 35 elapsed minutes, two read-only reviews. Frozen A1 models, TF32, seed 2026. No training or changes to Studio.

Use the first qualifying start per nonmirrored validation clip. Require mean horizontal root speed at most 0.24 m/s for the last second, at least 0.60 for 16 frames and 0.55 for 64 more. Require upright root and forward velocity at least 0.55 then above 0.50 m/s. These are selected examples of forward travel rather than verified gait labels.

Compare raw and full tokenizer reconstruction. Separately encode truncated histories of 32 and 48 frames, repeating the penultimate feature at each boundary to avoid the final displacement into the unknown frame. Compare first 16 generated frames for initiation. For both histories score the same subsequent 64 frames for forward movement above 0.50 m/s and horizontal speed below 0.30 m/s on the standing control. Use identical tail draws within each clip and between models. Distinguish continuation from instruction following. Check prefix isolation and report limits of precomputed features.
