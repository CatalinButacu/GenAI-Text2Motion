# S2 literature: Mamba vs transformer twins

Date: 2026-12-13. "checked" means the claim was read in the source abstract or page.

## Statements

- [S2] Mamba-3B beats transformers of the same size on language modeling. It has 5x higher inference throughput and scales linearly in sequence length. — Gu and Dao, 2023, Mamba: Linear-Time Sequence Modeling with Selective State Spaces, arXiv (COLM 2024 to verify), https://arxiv.org/abs/2312.00752 — checked
- [S2] Mamba-2 has a core layer 2-8x faster than Mamba and stays competitive with transformers on language modeling. — Dao and Gu, 2024, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality, ICML 2024, https://arxiv.org/abs/2405.21060 — checked
- [S2] At 8B parameters on the same data (up to 3.5T tokens), pure Mamba and Mamba-2 match or beat transformers on many tasks, but lag on copying and in-context learning (5-shot MMLU, Phonebook). — Waleffe et al., 2024, An Empirical Study of Mamba-based Language Models, arXiv, https://arxiv.org/abs/2406.07887 — checked
- [S2] A hybrid of 43% Mamba-2, 7% attention and 50% MLP layers beats the 8B transformer on all 12 standard tasks (+2.65 points). — Waleffe et al., 2024, same paper, https://arxiv.org/abs/2406.07887 — checked
- [S2] Models with a fixed-size state are limited by that state. Transformers beat them clearly at copying and retrieving from context. — Jelassi, Brandfonbrener, Kakade, Malach, 2024, Repeat After Me: Transformers are Better than State Space Models at Copying, arXiv (ICML 2024 to verify), https://arxiv.org/abs/2402.01032 — checked
- [S2] Attention beats gated convolutions on associative recall by a large margin. A 70M attention model beats a 1.4B gated-convolution model. Recall explains 82% of the perplexity gap. — Arora et al., 2023, Zoology: Measuring and Improving Recall in Efficient Language Models, arXiv (ICLR 2024 to verify), https://arxiv.org/abs/2312.04927 — checked
- [S2] There is a trade-off between state size and recall. Fixed-state models struggle at recall. — Arora et al., 2024, Simple linear attention language models balance the recall-throughput tradeoff (Based), arXiv (ICML 2024 to verify), https://arxiv.org/abs/2402.18668 — checked
- [S2] Jamba interleaves transformer and Mamba layers. It has higher throughput and a smaller memory footprint than a plain transformer, and strong results up to 256K tokens. — Lieber et al., 2024, Jamba: A Hybrid Transformer-Mamba Language Model, arXiv, https://arxiv.org/abs/2403.19887 — checked
- [S2] Motion Mamba (diffusion, not autoregressive) reports up to 50% better FID and up to 4x faster inference on HumanML3D and KIT-ML than the previous best diffusion method. — Zhang et al., 2024, Motion Mamba: Efficient and Long Sequence Motion Generation, ECCV 2024, https://arxiv.org/abs/2403.07487 — checked
- [S2] Light-T2M uses Mamba with 10% of the MoMask parameters (4.48M vs 44.85M) and gets FID 0.040 vs 0.045 on HumanML3D, 16% faster. — Zeng et al., 2025, Light-T2M: A Lightweight and Fast Model for Text-to-motion Generation, AAAI 2025, https://arxiv.org/abs/2412.11193 — checked
- [S2] HumanML3D has 14,616 motion clips and 44,970 text descriptions. — Guo et al., 2022, Generating Diverse and Natural 3D Human Motions from Texts, CVPR 2022, https://ericguo5513.github.io/text-to-motion/ — checked
- [S2] The HumanML3D protocol uses a frozen text-motion matcher and reports FID, R-precision top-1/2/3, MM-Dist, diversity and multimodality. — Guo et al., 2022, same paper, https://openaccess.thecvf.com/content/CVPR2022/html/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.html — to verify (CVF page returned 403; project page and README do not list the metrics)

## Use in thesis

- Support: at equal size and data, Mamba matches transformers on language modeling (Gu and Dao 2023; Waleffe et al. 2024). Mamba motion models reach state-of-the-art HumanML3D FID (Motion Mamba, Light-T2M).
- Gap: no source compares Mamba and transformer twins at equal parameters on text-to-motion. Motion Mamba and Light-T2M compare against other architectures, not matched twins. Our twins fill this gap.
- Challenge: fixed-state models lose on copying and recall (Jelassi et al. 2024; Zoology; Based; Waleffe et al. 2024). Long streams that must recall an earlier action may expose this. Test recall-like cases, not only FID.
- Fallback: if Mamba loses, a small share of attention layers closes the gap in language (Jamba; Waleffe et al. 2024). This is a natural follow-up, not part of the twin claim.
