# Data card: HumanML3D at 60 fps (2026-11-28)

Built by `scripts/dataset/data_card.py` into `data/views/HumanML3D_120fps_to_60fps_stride/data_card.csv` (one row per base clip)
and `data_card_summary.json`. Mirrored clips (`M...`) share their base clip's row. The card was computed at 60 fps.

## Folders (since 2026-11-29)

| folder | content |
|---|---|
| `data/HumanML3D_120fps` | master: joints for train, val and test at 120 fps, and the captions (`texts`); `configs/base.yaml` reads it (`paths.hml3d_master`) |
| `data/views/HumanML3D_120fps_to_60fps_stride` | 60 fps view: every 2nd master frame; the former `data/HumanML3D_60fps`, registered without a rebuild (`view_registration.json`) |
| `data/views/HumanML3D_120fps_to_20fps_stride` | 20 fps view: every 6th master frame; the former `data/views/HumanML3D_60fps_to_20fps_stride` |
| `data/HumanML3D_60fps` | a directory junction to the 60 fps view, kept for the older configs; delete it only with `cmd /c rmdir`, because a recursive delete may remove the view files |
| `data/HumanML3D_120fps_heldout` | val (651 of 730) and test (1,970 of 2,192) cut at a true 120 fps from AMASS |
| `data/HumanML3D_60fps_heldout` | the same clips at 60 fps; every 2nd frame of the 120 fps cut |
| `data/HumanML3D_official` | official 20 fps release; the Guo evaluator reference |
| `data/BABEL_120fps`, view `data/views/BABEL_120fps_to_60fps_stride` | BABEL train only: 18,639 clips (6,564 segments of 2-10 s, 12,075 action pairs "A, then B"); recordings in HumanML3D val or test excluded; part `data/babel` |
| `data/HuMMan_120fps`, view `data/views/HuMMan_120fps_to_60fps_stride` | HuMMan-MoGen train only: 2,313 clips, 3.1 h, interpolated from 30 fps, SMPL-X neutral body; whole-motion and segment captions; part `data/humman` |
| `data/MotionOnly_120fps`, view `data/views/MotionOnly_120fps_to_60fps_stride` | motion only, for the tokenizer and pretraining: 6,144 clips, 23.6 h (AMASS outside HumanML3D 19.8 h, GRAB 3.8 h); 12.0 h of AMASS rest on the file clock label only (`provenance.csv`) |

`make data-check` checks every folder. The AMASS archives in `data/raw` were deleted after use (owner, 2026-11-29); rebuilding any master needs a new AMASS download. Other rates: `scripts/dataset/build_rate_view.py --fps N [--method lowpass]`,
or set `data.fps` in a part: the first run builds the view in `data/views`.

Other rates: `scripts/dataset/build_rate_view.py --fps N [--method lowpass]`.

## Columns

`split`, `dataset` (AMASS subset), `stored_fps` (true recording rate from the clock table), `motion`
(`amass_60` or `official_20_upsampled`), `frames`, `seconds`, `captions`, `peak_acceleration_m_s2`,
`fps_min_1cm` and `fps_min_2cm` (A30-T3 rule, fps_min = sqrt(0.0133 a_max / d)), the four quality metrics
of `dataset/core/quality.py` (skating ratio, floating in mm, jerk, yaw rate), and `quality_inlier`
(isolation forest fitted on the true 60 fps train clips). The quality flag marks clips; nothing is removed.

## By split

| split | clips | true 60 fps | filled from official 20 fps | fps_min at 1 cm, median / p90 | needing over 20 fps | quality outliers |
|---|---|---|---|---|---|---|
| train | 11,692 | 9,349 | 2,343 | 6.5 / 11.6 | 0.7% | 1,419 (12.1%) |
| val | 730 | 651 | 79 | 6.5 / 11.5 | 1.0% | 101 (13.8%) |
| test | 2,192 | 1,970 | 222 | 6.5 / 11.9 | 0.8% | 281 (12.8%) |

For val and test the motion columns use the true 60 fps clips where they exist.

## Caption leakage (exact text, case, spaces and final dot ignored)

- 10.36% of val captions and 11.19% of test captions appear word for word in train. This agrees with the
  OpenT2M figure of 10.62% for HumanML3D val (P39 in `data_preparation_review.md`, marked "to verify").
- By clip: 178 of 730 val clips (24.4%) and 592 of 2,192 test clips (27.0%) share at least one caption with
  a train clip.
- 120 captions occur in more than one test clip, so a retrieval score with a single correct match can mark
  a correct match as wrong (MRBench, P40).

The official splits are kept unchanged; these counts are reported, not removed.
