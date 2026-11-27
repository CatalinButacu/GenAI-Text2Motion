# Data preparation: literature review (2026-11-27)

50 papers on how text-to-motion data is built, cleaned, augmented and scored, and what we can use.
Method: 8 Haiku web agents, one topic each. Each agent opened the paper page. The orchestrator then
checked every arXiv id against the arXiv API (49 ids, all titles match). References are in
`docs/project/references.md`, section "Data preparation".

Status marks: **checked** = the title and id were confirmed and the page was read. **to verify** = a
number or a claim came from a search snippet or a garbled table, so read the full text before citing it.

## Stop point: our data is 60 fps, but the code assumes 20 fps

Checked in the code, not only in the papers:

- `src/text2motion/motion/representation.py:25` sets `FPS = 20`. The config has no data frame-rate field.
- `configs/base.yaml` points the training data at `data/HumanML3D_60fps`.
- `min_motion_len: 40` and `max_motion_len: 196` are frame counts. At 60 fps they mean 0.67 s and 3.3 s,
  not the 2 s and 10 s that HumanML3D uses [P01, P14, P16].
- The Guo evaluator was trained at 20 fps [P01]. No code path resamples 60 fps motion to 20 fps before
  scoring. FID and R-precision on 60 fps features would not be valid.
- `evaluation/metrics.py` multiplies foot skate, speed and jerk by `FPS = 20`. On 60 fps data these are
  wrong by a factor of 3, 9 and 27.
- No paper in this review trains a HumanML3D model at 60 fps. All use 20 fps (HumanML3D) or 30 fps
  (BABEL, Motion-X, MotionMillion) [P14, P16, P29, P30, P31, P22]. No paper measures how 20 versus 60 fps
  changes the Guo scores.

Owner decision: keep 60 fps and add a data fps field (lengths in seconds, a 60 to 20 fps resample before
the evaluator, FPS-aware metrics), or train at 20 fps as every compared paper does.

## What we can use for our data step

1. **Lengths in seconds.** Express clip limits, crop windows and transitions in seconds and convert with
   the data fps: 2 to 10 s clips [P01], 64-frame tokenizer crops at 20 fps = 3.2 s [P14], 1 s transitions
   [P29]. At 60 fps and downsample 4, a 10 s clip is 150 tokens, not 49; check `max_seq_len` [P16].
2. **Score at 20 fps only.** Resample generated and reference motion to 20 fps, recompute the velocity
   features after resampling [P24], then feed the Guo evaluator [P01].
3. **Mirror text with motion.** Swap left and right words in the caption when the motion is mirrored
   [P01, P25]. Run a mirror-sensitivity test on the evaluator [P44].
4. **Captions.** Pick one caption at random per clip in training and a fixed caption at test [P09]. Any
   LLM or rule-based caption (paraphrase, fine-grained) stays in training only; the evaluator sees the
   original captions [P07, P08, P10, P12].
5. **Leakage checks before the test run.** Keep one AMASS source sequence in one split [P03, P04]. Count
   exact caption overlap between train and test [P39] and duplicate captions inside test [P40]. Remove train
   clips that match test clips [P24]. Keep all paraphrases of a motion in one split [P10].
6. **Normalization.** No paper states its mean and std. Fit them on the train split only, as we do.
7. **Cropping augmentation.** A random cut of 0 to 4 frames at 20 fps from the head or tail (0 to 12
   frames at 60 fps) [P19]. Crop clips over 10 s at random [P14].
8. **FSQ codebook.** Level tables from ScaMo: 2^10 = [8,5,5,5], 2^12 = [7,5,5,5,5], 2^16 =
   [8,8,8,5,5,5] [P20]. Watch FSQ jitter [P22].
9. **Streaming data.** Build long training sequences from adjacent BABEL subsequences [P29] or
   overlap-split action pairs [P31]. Test long motions in length buckets in seconds [P30, P34].
10. **Quality checks.** Log foot skate and penetration [P37]. Learned foot-contact labels beat height and
    velocity thresholds [P50]. A cleanup model reduced pops by 68% on other mocap [P49]; test before use.
11. **Evaluation beyond FID.** R-precision is reliable at model level, not per clip [P38]. Add a small human
    check [P36] and an out-of-distribution prompt set [P41]. State that HumanML3D scores do not show
    generalization [P10].
12. **More data later.** Gains flatten after about 0.5M clips [P23]. Pretraining needs a three-arm ablation
    (none, pretrain only, pretrain plus fine-tune) for both twins [P13]. Record the source fps of every
    clip when mixing sources [P27]; upsampling 30 fps data to 60 fps adds no detail [P05].

## Papers

### A. Dataset construction and representation

| id  | reference                                                                                                   | status                                          | data preparation                                                                                                | use for us                                                        |
| --- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| P01 | Guo et al., Generating Diverse and Natural 3D Human Motions From Text (HumanML3D), CVPR 2022, pp. 5152-5161 | checked (no arXiv id; 2203.08063 is MotionCLIP) | AMASS and HumanAct12 at 20 fps; 14,616 motions, 44,970 texts; clips 2 to 10 s; mirror with left/right word swap | resample to 20 fps before the evaluator; keep the word swap       |
| P02 | Plappert et al., The KIT Motion-Language Dataset, Big Data 4(4), 2016, arXiv 1607.03827                     | checked                                         | 3,911 motions, 11.23 h, 6,278 annotations                                                                       | second benchmark only; never mix its statistics with ours         |
| P03 | Mahmood et al., AMASS, ICCV 2019, arXiv 1904.03278                                                          | checked                                         | 15 mocap sets unified by MoSh++ on SMPL; over 300 subjects, 40 h                                                | read the source fps of each subset; one source sequence per split |
| P04 | Punnakkal et al., BABEL, CVPR 2021, arXiv 2106.09696                                                        | checked                                         | 43 h of AMASS; 28k sequence and 63k frame labels                                                                | same source-sequence split rule                                   |
| P05 | Lin et al., Motion-X, NeurIPS 2023 D&B, arXiv 2307.00818                                                    | checked                                         | 81.1K clips, 15.6M frames; random 80/5/15 split                                                                 | studio track only; do not copy the random split                   |
| P06 | Guo et al., Action2Motion (HumanAct12), ACM MM 2020, arXiv 2007.15240                                       | checked                                         | builds HumanAct12, a HumanML3D source                                                                           | check its fps before mixing                                       |
| P07 | Meng et al., Absolute Coordinates Make Motion Generation Easy, arXiv 2505.19377                             | checked                                         | the 263-dim relative vector is redundant                                                                        | optional tokenizer-input ablation; keep 263 for FID               |
| P45 | Meng et al., Rethinking Diffusion for Text-Driven Human Motion Generation, CVPR 2025, arXiv 2411.16575      | checked                                         | redundant representation biases results; new evaluation                                                         | check redundancy in our features                                  |

### B. Text side

| id  | reference                                                                                                                 | status                     | data preparation                                                         | use for us                       |
| --- | ------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------ | -------------------------------- |
| P08 | Wu et al., FineMotion, arXiv 2507.19850                                                                                   | checked                    | 0.5 s snippets; 420,968 automatic and 21,346 human snippet texts; 20 fps | training text only               |
| P09 | Petrovich et al., TMR, ICCV 2023, arXiv 2305.00976                                                                        | checked                    | random caption per motion in training, first caption at test             | same caption sampling            |
| P10 | Bensabath et al., A Cross-Dataset Study for Text-based 3D Human Motion Retrieval, arXiv 2405.16909                        | checked                    | 30 Llama-2 paraphrases per text; dataset biases remain                   | paraphrases stay in one split    |
| P11 | Hu et al., Motion Flow Matching, arXiv 2312.08895                                                                         | checked                    | KIT: CLIP FID 0.1822 versus T5 0.2301                                    | keep CLIP in both twins          |
| P12 | Li and Feng, Motion Generation from Fine-grained Textual Descriptions, LREC-COLING 2024, aclanthology 2024.lrec-main.1016 | to verify (body not read)  | GPT-3.5 rewrites of HumanML3D                                            | rewrites train only; log prompts |
| P13 | Jiang et al., MotionGPT, NeurIPS 2023, arXiv 2306.14795                                                                   | checked; Table 9 to verify | pretraining plus instruction tuning: FID 0.365, 0.324, 0.160             | three-arm pretraining ablation   |
| P42 | Yazdian et al., MotionScript, arXiv 2312.12634                                                                            | checked                    | rule-based captions from joints; 82% rater preference                    | extra captions, train only       |
| P46 | Warner et al., MoCHA: Denoising Caption Supervision, arXiv 2603.23684                                                     | checked                    | captions as samples of valid texts; +3.1 R@1 on HumanML3D retrieval      | measure caption variance         |

### C. Tokenizer and token-sequence preprocessing

| id  | reference                                                 | status  | data preparation                                                        | use for us                                |
| --- | --------------------------------------------------------- | ------- | ----------------------------------------------------------------------- | ----------------------------------------- |
| P14 | Zhang et al., T2M-GPT, CVPR 2023, arXiv 2301.06052        | checked | 64-frame crops; clips 40 to 196 at 20 fps; over 10 s cropped; END token | windows in seconds                        |
| P15 | Guo et al., MoMask, CVPR 2024, arXiv 2312.00063           | checked | downsample 4; 6 RVQ x 512; quantizer dropout 0.2                        | RVQ reference                             |
| P16 | Pinyoanuntapong et al., MMM, CVPR 2024, arXiv 2312.03596  | checked | 196 frames = 49 tokens; PAD and END                                     | 150 tokens at 60 fps; check max_seq_len   |
| P17 | Pinyoanuntapong et al., BAMM, ECCV 2024, arXiv 2403.19435 | checked | clips 2 to 10 s; END token                                              | report how many clips the cap removes     |
| P18 | Li et al., LaMP, ICLR 2025, arXiv 2410.07093              | checked | official split 23,384 / 1,460 / 4,383; EMA with code reset              | check our split sizes                     |
| P19 | Guo et al., TM2T, ECCV 2022, arXiv 2207.01696             | checked | z-score; random 0 to 4 frame head or tail cut; root terms x5            | cut augmentation in seconds               |
| P20 | Lu et al., ScaMo, arXiv 2412.14559                        | checked | FSQ level tables; data scales as C^0.43                                 | FSQ levels; compare twins at equal tokens |

### D. Large-scale data and scaling

| id  | reference                                                                                   | status                            | data preparation                                                                       | use for us                                           |
| --- | ------------------------------------------------------------------------------------------- | --------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| P21 | Zhang et al., Motion-X++, arXiv 2501.05098                                                  | checked                           | 120.5K clips, 19.5M frames                                                             | weak scaling evidence                                |
| P22 | Fan et al., Go to Zero (MotionMillion), arXiv 2507.07095                                    | checked                           | 2M clips at 30 fps; max 200 frames; Isolation Forest on jerk                           | one fps for tokenizer, generator, evaluator          |
| P23 | Wang et al., Scaling Large Motion Models with Million-Level Human Motions, arXiv 2410.03311 | checked                           | 0.08M, 0.5M, 1.2M clips: FID 21.0, 8.8, 6.2                                            | gains flatten after 0.5M                             |
| P24 | Zhang et al., Large Motion Model, ECCV 2024, arXiv 2404.01284                               | checked; Table 6 to verify        | random fps downsampling with velocity recomputed; train clips overlapping test removed | recompute velocity after resampling; remove overlaps |
| P26 | Lu et al., HumanTOMATO, arXiv 2310.12978                                                    | checked                           | one shared skeleton; H2VQ                                                              | retarget sources to one skeleton                     |
| P27 | Cai et al., HuMMan, ECCV 2022, arXiv 2204.13686                                             | checked                           | 30 fps Kinect and 60 fps iPhone; clips 5 to 15 s                                       | record source fps per clip                           |
| P25 | Liu et al., T2M-X, arXiv 2409.13251                                                         | checked                           | mirror all motion and rephrase the mirrored text                                       | mirror text, train only                              |
| P28 | Zhang et al., DeMoGen, arXiv 2512.22324                                                     | to verify (data section not read) | 15,000 decomposed sequences per snippet                                                | candidate only                                       |

### E. Frame rate, long sequences, streaming

| id  | reference                                                                                                   | status                      | data preparation                                                                 | use for us                         |
| --- | ----------------------------------------------------------------------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------- | ---------------------------------- |
| P29 | Xiao et al., MotionStreamer, ICCV 2025, arXiv 2503.15451                                                    | checked                     | 30 fps; causal TAE on 64-frame crops; long data from adjacent BABEL subsequences | same pairing for streaming data    |
| P30 | Barquero et al., Seamless Human Motion Composition (FlowMDM), CVPR 2024, arXiv 2402.15509                   | checked                     | HumanML3D 20 fps; test buckets 3-5, 5-8, 8-10 s                                  | length buckets in seconds          |
| P31 | Athanasiou et al., TEACH, 3DV 2022, arXiv 2209.04066                                                        | checked                     | 30 fps; pairs 0.3 to 25 s; overlap split                                         | two-action pairs from BABEL        |
| P32 | Shafir et al., Human Motion Diffusion as a Generative Prior, ICLR 2024, arXiv 2303.01418                    | checked                     | about 10 s clips; up to 10 min at inference                                      | measure transitions separately     |
| P33 | Chen et al., Taming Diffusion Probabilistic Models for Character Control, SIGGRAPH 2024, arXiv 2404.15121   | checked                     | 100STYLE at 30 fps; 10 past and 45 future frames                                 | windows in seconds                 |
| P34 | Zhang et al., Motion Mamba, ECCV 2024, arXiv 2403.07487                                                     | checked                     | long test subset over 190 frames (9.5 s at 20 fps)                               | long subset = 570 frames at 60 fps |
| P35 | Wei et al., NeRM, ICLR 2024 (proceedings page)                                                              | to verify (page not opened) | continuous-time decoder, multi-rate training                                     | candidate for the fps mismatch     |
| P47 | Yu et al., Causal Motion Diffusion Models for Autoregressive Motion Generation, CVPR 2026, arXiv 2602.22594 | checked; window unknown     | causal motion-language VAE                                                       | read its training window           |
| P48 | Ling et al., PRISM, arXiv 2603.08590                                                                        | checked                     | causal per-joint latent grid                                                     | comparison point only              |

### F. Data quality and evaluation

| id  | reference                                                                                                           | status                              | data preparation                                                         | use for us                                  |
| --- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------- |
| P36 | Wang et al., Aligning Human Motion Generation with Human Perceptions (MotionCritic), arXiv 2407.02272               | checked                             | metrics do not match human judgment                                      | small human check                           |
| P37 | Yuan et al., PhysDiff, ICCV 2023, arXiv 2212.02500                                                                  | checked                             | floating, foot sliding, penetration                                      | log skate and penetration                   |
| P38 | Voas et al., What is the Best Automated Metric for Text to Motion Generation?, SIGGRAPH Asia 2023, arXiv 2309.10248 | checked                             | R-precision correlates with humans at model level only                   | model-level use only                        |
| P39 | Cao et al., OpenT2M, arXiv 2603.18623                                                                               | numbers to verify                   | 10.62% of HumanML3D val captions appear in train (snippet)               | count caption overlap                       |
| P40 | Liu et al., MRBench, arXiv 2608.07993                                                                               | numbers to verify                   | 63.2% of HumanML3D test queries share text with another motion (snippet) | count duplicate captions before R-precision |
| P41 | Yang et al., T2MBench, arXiv 2602.13751                                                                             | checked                             | 1,025 out-of-distribution prompts                                        | OOD prompt set                              |
| P43 | Peng et al., RoleMotion, arXiv 2512.01582                                                                           | checked; evaluator detail to verify | new evaluator; 10,296 sequences                                          | second-check evaluator candidate            |
| P44 | Tan et al., STRIDE: Evaluating the Evaluators, arXiv 2609.32462                                                     | checked                             | evaluators are weak on mirror sensitivity                                | mirror test on the Guo evaluator            |
| P49 | Mu et al., StableMotion, SIGGRAPH Asia 2025, arXiv 2505.03154                                                       | checked                             | cleanup from unpaired corrupted mocap; pops -68%                         | test before use                             |
| P50 | Mourot et al., UnderPressure, arXiv 2208.04598                                                                      | checked                             | learned foot contact beats thresholds                                    | compare contact labels                      |

## Open items

- Read the full text for every "to verify" row before a number enters the thesis.
- Confirm the HumanML3D split ratios and the 263-dim layout from the CVPR 2022 paper.
- No paper releases a cleaned HumanML3D, and none states the training window of a causal tokenizer.
- No paper measures the effect of 20 versus 60 fps on the Guo scores. Our thesis can report it.
