# Frame rate needed to represent motion (epic A30)

Question: does 60 fps carry motion information that 20 fps loses, and can a formula predict the minimum
frame rate a clip needs? Data: `data/HumanML3D_60fps`, the true 60 fps rebuild from AMASS (2026-11-28).

## A30-T1: literature (2026-11-28)

Two Haiku web agents, 10 sources. DOIs were checked with the Crossref API and arXiv ids with arXiv.
References are in `docs/project/references.md`, section "Frame rate".

| source                                                                                                                                                                                                                          | status                                    | finding                                                                                                                                                                                  | use for us                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Song and Godøy, How Fast Is Your Body Motion? Determining a Sufficient Frame Rate for an Optical Motion Tracking System Using Passive Markers, PLOS ONE 11(3) e0150993, 2016, DOI 10.1371/journal.pone.0150993                  | checked                                   | frame rate f > v_max / (K d_min) with K about 0.41; a Nyquist estimate of about 20 Hz was too low for fast small finger motion (1.36 m/s); working minimum rates were 78, 100 and 163 Hz | a second candidate formula: speed over a spatial tolerance, not acceleration over speed |
| Bigand et al., How Fast Is Sign Language? A Reevaluation of the Kinematic Bandwidth Using Motion Capture, EUSIPCO 2021, pp. 711-715, DOI 10.23919/EUSIPCO54536.2021.9616097                                                     | title checked; numbers to verify          | spectral and residual analysis of sign-language mocap gives a 0 to 12 Hz bandwidth; a 6 Hz filter distorted fast motion                                                                  | 12 Hz content needs more than 24 Hz sampling; 20 fps is below that                      |
| Antonsson and Mann, The frequency content of gait, Journal of Biomechanics 18:39-47, 1985, DOI 10.1016/0021-9290(85)90043-0                                                                                                     | title checked; numbers to verify          | classic gait spectrum study; numbers not read                                                                                                                                            | read before citing any gait Hz value                                                    |
| Giakas and Baltzopoulos, Optimal digital filtering requires a different cut-off frequency strategy for the determination of the higher derivatives, Journal of Biomechanics 30:851-855, 1997, DOI 10.1016/S0021-9290(97)00043-2 | title checked; numbers to verify          | the best cut-off differs for position, velocity and acceleration                                                                                                                         | acceleration peaks need care in any rate formula                                        |
| Jang et al., ELMO: Enhanced Real-time LiDAR Motion Capture through Upsampling, SIGGRAPH Asia 2024, arXiv 2410.06963                                                                                                             | checked                                   | 60 fps capture from a 20 fps LiDAR sequence by a learned upsampler                                                                                                                       | 20 fps input can be lifted by learning; no error curve                                  |
| Einfalt et al., Uplift and Upsample, WACV 2023, arXiv 2210.06110                                                                                                                                                                | checked                                   | sparse 2D poses to dense 3D poses; 45.0 mm MPJPE on Human3.6M                                                                                                                            | weak evidence; no error against fps                                                     |
| Borg et al., Using a Graphics Turing Test to Evaluate the Effect of Frame Rate and Motion Blur on Telepresence of Animated Objects, GRAPP 2013, pp. 283-287                                                                     | checked (no DOI)                          | 60 fps passed where 30 and 20 fps failed with blur, for rigid objects                                                                                                                    | perceptual support for 60 fps; not human motion                                         |
| Wei et al., NeRM, ICLR 2024                                                                                                                                                                                                     | abstract checked; 120 fps claim to verify | fixed-rate preprocessing loses detail; arbitrary-rate generation                                                                                                                         | frame rate as a free parameter                                                          |
| Winter, Biomechanics and Motor Control of Human Movement, Wiley, 4th ed. 2009                                                                                                                                                   | not opened                                | the often quoted "gait power below 6 Hz" was not confirmed                                                                                                                               | do not cite until read                                                                  |

No checked source gives a per-clip rule from acceleration and speed. The rule f = a_max / (2 pi v_max)
is exact for one sine wave only.

## A30-T2: frequency content of the true 60 fps train clips (2026-11-28)

Script: `scripts/research/motion_frequency.py` (tests: `tests/scripts/test_motion_frequency.py`, a pure
sine wave gives back its frequency). Measure: the spectrum of every joint's velocity (Hann window, all
joints and axes summed), and f95 and f99, the frequencies below which 95% and 99% of the energy lies.
20 fps can represent content up to 10 Hz (its Nyquist limit); 60 fps up to 30 Hz.

- Clips: 9,171 AMASS-built train clips (178 shorter than 2 s were skipped). Mirrored and filled clips
  are not counted.
- f95: median 2.16 Hz, 90th percentile 3.98 Hz, 99th 26.9 Hz.
- f99: median 3.74 Hz, 90th percentile 16.7 Hz, 99th 29.3 Hz.
- Share above 10 Hz: f95 4.9% of clips, f99 13.7% of clips.

By action verb (verbs with at least 60 clips): clap 58% of clips with f99 above 10 Hz, cross 53%,
crawl 45%, shake 37%. Smooth periodic motion is low: run 4.1%, shuffle 2.4%, jog 1.7%.

By AMASS subset the share varies strongly: SSM 50%, DFaust 39%, Eyes_Japan 38%, ACCAD 31%, CMU 20%,
KIT 1.9%. Part of the high-frequency energy may be capture or fitting noise, which differs by mocap
system. KIT is stored at 100 fps and was converted to 60 fps by a cubic spline, which may smooth it.

The first formula, f = max over joints of p99(acceleration) / (2 pi p99(speed)), ranks clips only
moderately like f99 (Spearman 0.44).

Not yet known: whether the energy above 10 Hz is motion or noise. A30-T4 (downsampling error) and
A30-T5 (120 fps reference) answer this.

## A30-T4: error when a clip is kept at a lower frame rate (2026-11-28)

Script: `scripts/research/downsample_error.py` (4 tests). Each true 60 fps clip is kept at 10, 12, 15, 20
and 30 fps by frame skipping (as the data build does), interpolated back to 60 fps with a cubic spline,
and compared with the original. Error: the 99th percentile of the joint position error per clip.

| kept at | p99 error, median | clips over 1 cm | clips over 2 cm | velocity error RMS, median |
|---|---|---|---|---|
| 10 fps | 0.41 cm | 18.0% | 3.7% | 3.6 cm/s |
| 12 fps | 0.26 cm | 8.9% | 1.1% | 2.8 cm/s |
| 15 fps | 0.16 cm | 3.5% | 0.2% | 2.2 cm/s |
| 20 fps | 0.10 cm | 1.8% | 0.08% | 1.7 cm/s |
| 30 fps | 0.06 cm | 1.2% | 0.01% | 1.3 cm/s |

Lowest frame rate within 1 cm: 10 fps for 7,518 clips (82%), 12 fps 835, 15 fps 495, 20 fps 163,
30 fps 46, above 30 fps 114.

- 161 clips are over 1 cm at 20 fps. 112 of them are Eyes_Japan. 114 of the 161 stay over 1 cm at
  30 fps, so more frames barely help them: the error looks like spikes or capture noise, not motion.
- Of the 1,255 clips with f99 above 10 Hz (A30-T2), only 145 are over 1 cm at 20 fps. The energy above
  10 Hz is mostly of small amplitude.

Result: for joint positions, 20 fps with cubic interpolation keeps almost all clips within 1 cm. The
claim "60 fps carries position information that 20 fps loses" is not supported for HumanML3D-style
motion. Not yet measured: acceleration and jerk, foot-contact timing, and the 120 fps reference (A30-T5).

### A30-T4 extended: acceleration and foot contacts (2026-11-28)

Same downsampling test. Acceleration is the second difference of joint positions. Foot contacts use the
HumanML3D detector (`motion/encoding.py:49`, threshold 0.002 per frame at 20 fps, scaled to the frame rate).

| kept at | relative acceleration error, median / p90 | contact label disagreement, median / p90 | contact start shift, median / p90 |
|---|---|---|---|
| 10 fps | 0.54 / 0.88 | 0.36% / 1.9% | 4.5 / 68.8 ms |
| 12 fps | 0.50 / 0.87 | 0.23% / 1.5% | 3.0 / 52.8 ms |
| 15 fps | 0.46 / 0.86 | 0.13% / 1.1% | 1.7 / 35.6 ms |
| 20 fps | 0.42 / 0.84 | 0.06% / 0.8% | 0.0 / 21.4 ms |
| 30 fps | 0.35 / 0.78 | 0.00% / 0.5% | 0.0 / 11.1 ms |

- Foot contacts survive 20 fps: labels change on 0.06% of frames (median), and a contact start moves by
  at most about one 60 fps frame (p90 21 ms).
- The acceleration error is large but falls only slowly with more frames (0.54 at 10 fps, 0.35 at
  30 fps). By verb, slow motions have the highest relative error (sit 0.61, look 0.60) and motions with
  strong real accelerations the lowest (fall 0.28, stumble 0.27, push 0.26). By subset the median ranges
  from 0.21 (KIT, smoothed by the 100 to 60 fps spline) to 0.70 (ACCAD). This pattern fits capture
  jitter, which the second difference multiplies by fps squared, more than real fast motion.

Result: at 20 fps, positions and foot contacts are kept. What is lost is mostly acceleration jitter. A
120 fps reference (A30-T5) is the next test of this reading.

## A30-T3: a formula for the needed frame rate (2026-11-28)

Script: `scripts/research/frame_rate_formula.py` (3 tests). Each rule predicts the p99 position error e
of a clip kept at r fps (A30-T4) from the clip's peak speed v and peak acceleration a (A30-T2, the 99th
percentile over frames, the maximum over joints). One constant per rule is fitted (median in log space).

| rule | Spearman at 10 / 20 fps | within a factor 2 at 10 / 20 fps | fitted constant at 10 / 20 fps |
|---|---|---|---|
| speed, e = c v / r (after Song and Godøy) | 0.74 / 0.47 | 69% / 43% | 0.0138 / 0.0069 |
| ratio, e = c a / r^2 | 0.90 / 0.84 | 87% / 67% | 0.0138 / 0.0132 |
| spline, e = c a w^2 / r^4, w = a / v | 0.77 / 0.85 | 56% / 58% | 0.016 / 0.047 |

The ratio rule wins. Its constant is the same at both rates, so the error falls with r squared (the
median error falls 4.1 times from 10 to 20 fps). The spline rule's constant changes threefold, so its
r^4 law does not hold for real clips.

Formula: the minimum frame rate for a position tolerance d is

    fps_min = sqrt(c * a_max / d),  c = 0.0133 (a_max in m/s^2, d in m)

This is the form of the interpolation error bound e <= h^2 max|x''| / 8 with h = 1 / fps; the fitted
constant is smaller because the interpolation is cubic and a_max is a 99th percentile. Example: for
d = 1 cm, a_max = 30 m/s^2 (the median clip) gives 6.3 fps, and a_max = 212 m/s^2 (the 99th percentile
clip) gives 16.8 fps.

Held-out check (c fitted on 4,535 clips, tested on 4,636):
- d = 1 cm: the predicted rate falls in the measured bucket (10, 12, 15, 20, 30, above 30 fps) for 81.7%
  of clips and within one bucket for 94.9%.
- d = 2 cm: 94.6% and 99.1%.
- Limit: of 86 clips that need more than 20 fps at 1 cm, only 6 are flagged. These are the spike clips of
  A30-T4, whose error does not come from peak acceleration; a quality filter should find them instead.

## A30-T5: 120 fps reference (2026-11-28)

ACCAD, SFU and Transitions (recorded at 120 fps) were extracted at 120 fps with
`scripts/dataset/extract_amass_subsets.py --fps 120 --amass-raw data/amass120`. 299 full recordings
of at least 2 s were tested with `downsample_error.py --fps 120 --rates 10 12 15 20 24 30 40 60`.

| kept at | p99 error median (120 fps ref.) | over 1 cm | over 2 cm | relative acceleration error | p99 error median, same subsets, 60 fps ref. |
|---|---|---|---|---|---|
| 10 fps | 1.33 cm | 67.6% | 22.7% | 0.91 | 1.48 cm |
| 15 fps | 0.60 cm | 21.4% | 1.7% | 0.89 | 0.65 cm |
| 20 fps | 0.38 cm | 5.4% | 1.3% | 0.88 | 0.41 cm |
| 30 fps | 0.24 cm | 3.7% | 0.3% | 0.86 | 0.23 cm |
| 60 fps | 0.11 cm | 1.3% | 0.0% | 0.77 | - |

- The position errors against 120 fps and against 60 fps are nearly the same for these subsets (0.38 and
  0.41 cm at 20 fps). For positions, 60 fps already captures what 120 fps captures.
- Even 60 fps loses 77% of the 120 fps acceleration signal. Real human motion does not hold most of its
  acceleration above 30 Hz, so this is capture jitter; it confirms the reading of A30-T4.
- With the HumanML3D threshold scaled to 120 fps, jitter flips foot-contact labels (contact starts move
  by up to 82 ms, p90, even at 60 fps). Contact labels should be computed at 60 fps or lower.
- These are the noisier subsets: at 20 fps 5.4% of their recordings are over 1 cm, against 1.8% of all
  train clips (A30-T4).

## A30-T9 and A30-T10: streaming compute and memory (2026-11-28)

`text2motion benchmark --parts tokenizer/causal_heading generator/end_token_kernel --horizons
"[15, 75, 150, 300, 900]"`, RTX 4050, batch 1, random weights, model only (token embedding, backbone
and argmax per step; no text encoder, sampling, decoding or transport). A step makes one token, which
is 4 frames: 15 steps per second at 60 fps, 5 at 20 fps. Report: `runs/outputs/streaming_bench/a30_t9_t10.json`.

| stream length | transformer ms per step (p90) | transformer state | Mamba ms per step (p90) | Mamba state |
|---|---|---|---|---|
| 15 tokens (1 s at 60 fps, 3 s at 20 fps) | 4.82 (4.94) | 0.52 MB | 11.06 (16.38) | 1.17 MB |
| 75 tokens (5 s / 15 s) | 4.68 (5.59) | 2.49 MB | 10.50 (13.62) | 1.17 MB |
| 150 tokens (10 s / 30 s) | 5.15 (7.79) | 4.95 MB | 11.93 (17.11) | 1.17 MB |
| 300 tokens (20 s / 60 s) | 4.82 (8.09) | 9.86 MB | 10.20 (12.03) | 1.17 MB |
| 900 tokens (60 s / 180 s) | 5.21 (5.49) | 29.52 MB | 11.54 (17.87) | 1.17 MB |

- Compute: at 60 fps a step must finish within 66.7 ms (200 ms at 20 fps). The slowest p90 is 17.9 ms
  (Mamba), so both twins run in real time at 60 fps with at least 3.7 times margin at p90.
- Memory: the transformer KV cache grows by about 32.8 KB per token: 0.49 MB per second of stream at
  60 fps and 0.16 MB per second at 20 fps. The Mamba state stays at 1.17 MB. The transformer state passes
  the Mamba state after about 36 tokens: 2.4 s at 60 fps, 7.1 s at 20 fps. 60 fps makes the fixed-state
  advantage arrive three times sooner in seconds.
- Not yet fair on speed: Mamba is slower per step here (about 11 ms against 5 ms). STATUS.md (2026-11-01)
  measured Mamba at 1.76 ms with a CUDA graph on the RTX 3050; this benchmark uses no CUDA graph for
  either twin. A graph-against-graph comparison is still open.

## A30-T8: rate view from one 60 fps master (2026-11-28)

`scripts/dataset/build_rate_view.py --fps 20` builds `data/views/HumanML3D_60fps_to_20fps_stride` from the
60 fps master (rebuilt with the 1 s facing smoothing): joints at the target rate (frame skipping for
rates that divide 60, cubic spline otherwise, optional low-pass with `--method lowpass`), then the 263
features and the train statistics, cached by a recipe in `view_manifest.json`.
On 2026-11-29 the 120 fps master replaced the 60 fps master; this view moved to
`data/views/HumanML3D_120fps_to_20fps_stride` (see `docs/research/data_card.md`).

Check against the separate 20 fps build (`data/HumanML3D_20fps`), 1,500 sampled train clips:

| source group | clips | same length | joints, max difference | features, max difference |
|---|---|---|---|---|
| filled from the official 20 fps features | 319 | all | 0.0000 cm | 0.0000 std |
| stored at 120 fps | 593 | all | 0.0000 cm | 0.0009 std |
| stored at 100 fps (KIT, EKUT, MoSh) | 506 | all | 0.0000 cm | 0.0000 std |
| stored at 60 fps | 82 | all | 0.0000 cm | 0.0000 std |

The view equals the 20 fps build (the feature differences are float rounding). One 60 fps master is
enough; other rates can be built when needed.

## A30-T6: true 60 fps val and test clips (2026-11-28)

The train build fills every val and test clip from the official 20 fps release, because their source
recordings are protected (no recording in two splits). For native-rate scoring, the val and test clips
were cut again at a true 60 fps:

1. `extract_amass_subsets.py --fps 60 --held-out --amass-raw data/amass_heldout` clocks only the
   protected sources, into `data/HumanML3D_60fps/pose_data_clocked_heldout`, a folder that train builds
   never read. Subsets whose held-out sources are all stored at 120 fps are not unpacked.
2. `build_heldout_60fps.py` cuts the clips into `data/HumanML3D_60fps_heldout` (3.5 GB), encoded with the
   master reference skeleton (clip 000021) and the master train statistics.

| split | built at 60 fps | not built |
|---|---|---|
| val | 651 of 730 (89.2%) | HumanAct12 61, Eyes_Japan 8, CMU 6, BMLhandball 4 |
| test | 1,970 of 2,192 (89.9%) | HumanAct12 171, CMU 24, Eyes_Japan 14, BMLhandball 10, KIT 2 |

Not built: no AMASS source (HumanAct12; BMLhandball has no archive here) or no usable clock row. A
rerun from the separate pose folder gives the same counts.

## A31: does a learned tokenizer gain from 60 fps? (2026-11-28, exploratory)

Three causal Grouped-FSQ tokenizers (`tokenizer/causal_heading`, width 1024, 8 groups of [8, 8, 4, 4],
heading weight 0.01), seed 2026, 50 epochs, batch 128, 3.2 s windows, best checkpoint chosen on
validation, `--exploratory` (the protocol splits are not frozen yet). Scores on validation only.

| | A: 20 fps view, 4 frames/token | B: 60 fps, 12 frames/token | C: 60 fps, 4 frames/token |
|---|---|---|---|
| tokens per second | 5 | 5 | 15 |
| training time (RTX 4050) | 24 min | 55 min | 64 min |
| official val at 20 fps (Guo): recon-FID | 0.148 | 0.144 | 0.083 |
| official val at 20 fps: MPJPE | 92.9 mm | 117.6 mm | 79.6 mm |
| true 60 fps val (651 clips): joint error | 91.8 mm [85.1, 99.4] | 112.1 mm [104.0, 120.7] | 75.7 mm [70.6, 81.0] |
| velocity error RMS | 0.224 m/s [0.211, 0.235] | 0.341 m/s [0.324, 0.359] | 0.261 m/s [0.248, 0.274] |
| relative acceleration error | 1.15 [1.11, 1.18] | 2.84 [2.72, 2.97] | 2.56 [2.46, 2.67] |
| foot-contact disagreement | 2.8% [2.5, 3.1] | 5.4% [4.9, 5.9] | 3.5% [3.2, 3.9] |

Arm A is reconstructed at 20 fps and upsampled to 60 fps by a cubic spline before the 60 fps scores.
Brackets: 95% bootstrap intervals over clips (`scripts/research/tokenizer_native_scores.py`).

Paired differences over the same 651 clips (every interval excludes zero):

- B - A (frame rate at equal bitrate): joint error +20.3 mm [+15.3, +25.1], velocity +0.118 m/s, acceleration
  +1.70, foot contacts +2.6 points. At 5 tokens per second, 60 fps input makes every measure worse.
- C - B (finer tokens at 60 fps): joint error -36.4 mm [-41.9, -31.3], velocity -0.080 m/s, acceleration
  -0.28, foot contacts -1.9 points.
- C - A: joint error -16.1 mm [-20.9, -11.8] and recon-FID 0.083 against 0.148, but velocity +0.038 m/s,
  acceleration +1.42 and foot contacts +0.7 points.

Reading:

- 60 fps does not help at equal bitrate; it hurts. This matches A30: the frames between 20 fps samples
  carry little motion and much jitter, and a token over 12 frames must summarise them.
- Arm C's better positions and recon-FID come with three times the tokens per second. The gain cannot be
  credited to the frame rate without a 20 fps arm at a higher token rate (2 frames per token, 10 tokens
  per second, or 1 frame per token, 20 tokens per second).
- The 60 fps arms reproduce part of the capture jitter, so their velocity, acceleration and contact
  errors against the true 60 fps clips are higher than arm A's smooth upsampled output.

Open: the protocol split freeze (A31-T3) before any of this becomes citable.

### Arm D: 20 fps at 10 tokens per second (2026-11-29, exploratory)

Same recipe as arms A to C, with `data/view20` and `tokenizer/causal_heading_d2` (2 frames per token).
It ran while a CPU data build was running, so its 30 min are not comparable to arm A's 24 min.

| | A: 20 fps, 5 tok/s | C: 60 fps, 15 tok/s | D: 20 fps, 10 tok/s |
|---|---|---|---|
| official val at 20 fps: recon-FID | 0.148 | 0.083 | 0.0495 |
| official val at 20 fps: MPJPE | 92.9 mm | 79.6 mm | 72.1 mm |
| true 60 fps val (651 clips): joint error | 91.8 mm [85.1, 99.4] | 75.7 mm [70.6, 81.0] | 72.7 mm [66.6, 79.5] |
| velocity error RMS | 0.224 m/s | 0.261 m/s | 0.163 m/s [0.154, 0.172] |
| relative acceleration error | 1.15 | 2.56 | 0.91 [0.89, 0.94] |
| foot-contact disagreement | 2.8% | 3.5% | 1.7% [1.6, 1.9] |

Paired differences over the same 651 clips (bootstrap, 5000 resamples):

- D - C: joint error -2.9 mm [-7.3, +2.3] (no difference), velocity -0.098 m/s [-0.102, -0.093],
  acceleration -1.65 [-1.74, -1.57], foot contacts -1.8 points [-2.0, -1.6].
- D - A: joint error -19.1 mm [-23.1, -15.2], velocity -0.060 m/s, acceleration -0.23, foot contacts
  -1.1 points; every interval excludes zero.

Reading: arm C's gain over arm A came from the token rate, not from the 60 fps input. At 20 fps and
10 tokens per second the tokenizer reaches C's joint positions with two thirds of C's tokens, and it is
better on velocity, acceleration and foot contacts. The 60 fps input adds capture jitter that the
tokenizer reproduces. For the tokenizer, 20 fps input with 2 frames per token is the best arm measured.
Scores: `runs/outputs/a31_train/native_D.json`.

## Next

- A30-T3: fit k for the acceleration-over-speed rule, and test the speed-over-tolerance rule of Song and
  Godøy (fps above v_max / d_tol for a tolerance d_tol in cm).
- A30-T4: downsample to 10, 15, 20 and 30 fps, interpolate back to 60 fps, and measure the error.
