# Literature statements for the thesis (2026-12-13)

Five files, one per thesis statement (docs/project/THESIS_PLAN.md). Each line: statement, source, link, and "checked" (claim read in the source) or "to verify".

| File | Statement | Count |
|---|---|---|
| S0_protocol_background.md | protocol (splits, leakage, FID bias, variance) and background books and blogs | 12 |
| S1_tokenizer.md | S1 tokenizer design: token length, frame rate, capacity, causal tokenizers | 14 |
| S2_twins.md | S2 Mamba against transformer at equal size | 12 |
| S3_S4_cost_memory.md | S3 cost and S4 memory at equal size | 13 |
| S5_long_streams.md | S5 long and streaming motion | 15 |

## Orchestrator spot checks (2026-12-13, web search)

- StreamingLLM (Xiao et al., ICLR 2024): 4 million tokens and up to 22.2x speedup confirmed; the 22.2x is against sliding window with recomputation only. https://arxiv.org/abs/2309.17453 — checked
- Jelassi et al. 2024, Repeat After Me: venue confirmed as ICML 2024, PMLR 235:21502-21521. https://proceedings.mlr.press/v235/jelassi24a.html — checked
- MotionStreamer (Xiao et al.): venue confirmed as ICCV 2025. It uses continuous latents with a diffusion head, not discrete tokens; compare with care. https://arxiv.org/abs/2503.15451 — checked
- New: Jiang, Chen et al., 2025, Causal Motion Tokenizer for Streaming Motion Generation, ICCV Workshops 2025: causal RVQ-VAE for smooth segment transitions. https://openaccess.thecvf.com/content/ICCV2025W/I-HFM/html/Jiang_Causal_Motion_Tokenizer_for_Streaming_Motion_Generation_ICCVW_2025_paper.html — to verify (seen in search result only)

## What the literature says about our five statements

- S1: most work uses 4 frames per token at 20 fps; FSQ avoids codebook collapse; causal tokenizers matter for streaming. No paper compares frame rates at equal capacity: our pilot and grid fill that gap.
- S2: no paper compares Mamba and a transformer at equal parameters on text-to-motion; this is our contribution. Main challenge: fixed-state models lose on copying and recall.
- S3: flat Mamba cost and linear KV growth are expected; our measurement confirms it on motion.
- S4: the 35-token window claim is challenged: Mamba recall is lossy and its reach is tied to training length (DeciMamba, LongMamba, Stuffed Mamba). Compare also against window plus attention sinks.
- S5: BABEL and error-accumulation papers support training on long recordings; DART, PriorMDM and M2D2M reach long motion from short clips, which is the alternative to beat.
