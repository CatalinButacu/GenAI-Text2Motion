# S1 literature: motion tokenizers

Searched 2026-12-13. "checked" means the claim was read in the abstract or page. "to verify" means it came from a search snippet or memory.

- [S1] HumanML3D stores motion at 20 fps, clips of 2 to 10 s, 14,616 motions, 28.59 hours, 22-joint SMPL skeleton — Guo et al., 2022, Generating Diverse and Natural 3D Human Motions from Text, CVPR 2022, https://github.com/EricGuo5513/HumanML3D — checked
- [S1] FSQ projects the latent to fewer than 10 dimensions, rounds each to a few fixed values, and gets the same codebook size as VQ — Mentzer, Minnen, Agustsson, Tschannen, 2023, Finite Scalar Quantization: VQ-VAE Made Simple, arXiv 2309.15505 (ICLR 2024), https://arxiv.org/abs/2309.15505 — checked
- [S1] FSQ does not suffer codebook collapse and needs no commitment loss, codebook reseeding, code splitting or entropy penalty — Mentzer et al., 2023, Finite Scalar Quantization: VQ-VAE Made Simple, arXiv 2309.15505, https://arxiv.org/abs/2309.15505 — checked
- [S1] A simple CNN VQ-VAE with EMA and code reset gives good motion tokens; GPT on these tokens reaches FID 0.116 on HumanML3D — Zhang et al., 2023, T2M-GPT: Generating Human Motion from Textual Descriptions with Discrete Representations, CVPR 2023, https://arxiv.org/abs/2301.06052 — checked
- [S1] T2M-GPT uses downsampling rate 4 (4 frames per token, 200 ms at 20 fps); it has no ablation over the rate — Zhang et al., 2023, T2M-GPT, CVPR 2023, https://ar5iv.labs.arxiv.org/html/2301.06052 — checked
- [S1] In T2M-GPT reconstruction, 256 codes are too few (FID 0.145), 512 codes are best (0.070), and 1024 codes are slightly worse (0.090); MPJPE is not reported — Zhang et al., 2023, T2M-GPT, CVPR 2023, https://ar5iv.labs.arxiv.org/html/2301.06052 — checked
- [S1] Residual quantization adds layers of residual tokens to recover detail lost by one VQ layer; MoMask reaches FID 0.045 on HumanML3D against 0.141 for T2M-GPT — Guo et al., 2024, MoMask: Generative Masked Modeling of 3D Human Motions, CVPR 2024, https://arxiv.org/abs/2312.00063 — checked
- [S1] MotionGPT turns motion into discrete VQ tokens and models them like words, together with text — Jiang et al., 2023, MotionGPT: Human Motion as a Foreign Language, NeurIPS 2023, https://arxiv.org/abs/2306.14795 — checked
- [S1] ScaMo uses an FSQ motion tokenizer; test loss follows a log law in compute, and vocabulary parameters follow their own power law, so vocabulary size is a scaled quantity — Lu et al., 2024, ScaMo: Exploring the Scaling Law in Autoregressive Motion Generation Model, arXiv 2412.14559 (CVPR 2025), https://arxiv.org/abs/2412.14559 — checked
- [S1] Non-causal discrete tokenization causes delayed response and error accumulation in streaming; a causal latent space allows online decoding — Xiao et al., 2025, MotionStreamer: Streaming Motion Generation via Diffusion-based Autoregressive Model in Causal Latent Space, ICCV 2025, https://arxiv.org/abs/2503.15451 — checked
- [S1] Doubling the temporal resolution (downsampling 2 instead of 4) and an 8 times larger codebook reduce detail loss in discretization — Jin et al., 2025, PlanMoGPT: Flow-Enhanced Progressive Planning for Text to Motion Synthesis, arXiv 2506.17912, https://arxiv.org/abs/2506.17912 — checked (abstract states the change; the rate 2 versus 4 is from a snippet, to verify)
- [S1] A compressed low-rate latent carries meaning for planning, while a high-frequency latent keeps physical detail; one rate does not serve both — Qian et al., 2025, Think Before You Move: Latent Motion Reasoning for Text-to-Motion Generation, TPAMI (per arXiv), https://arxiv.org/abs/2512.24100 — checked
- [S1] In a temporal motion VAE, 8x downsampling raises MPJPE sharply over 4x (0.025 to 0.173), while generation metrics change little; a causal VAE with 4x is chosen — Yu, Fujiwara, 2026, InterCMDM: Block-Causal Diffusion for Autoregressive Human Interaction Generation, ECCV 2026, https://arxiv.org/abs/2607.01743 — to verify
- [S1] Moderate downsampling (rate 2 or 4) gives the best balance of reconstruction and downstream planning — MoTok authors, 2026, Bridging Semantic and Kinematic Conditions with Diffusion-based Discrete Motion Tokenizer, arXiv 2603.19227, https://arxiv.org/abs/2603.19227 — to verify

## Use in thesis

- Support: the field default is 4 frames per token at 20 fps (T2M-GPT, MoMask). Several works find rate 2 to 4 best and rate 8 much worse for reconstruction (PlanMoGPT, InterCMDM, MoTok).
- Support: FSQ removes codebook collapse and extra losses, and ScaMo uses FSQ for a scaled motion model. This backs grouped FSQ as the quantizer.
- Support: MotionStreamer names non-causal tokenization as a cause of delay and error in streaming. This backs the causal tokenizer retrain.
- Challenge: more codes do not always help (T2M-GPT: 1024 worse than 512), and lower reconstruction error can dilute meaning for the generator (Think Before You Move). Reconstruction per bit is not the whole story; we must also report generation FID.
- Gap: no source found that compares frame rates (20/30/60/120 fps) at equal capacity. "Higher frame rates do not help" needs our own measurement; we cannot cite it.
