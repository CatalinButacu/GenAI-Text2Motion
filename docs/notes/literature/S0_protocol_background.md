# S0 protocol and background references

Checked on 2026-12-13. "checked" means the claim was read in the source page. "to verify" means it was not read.

## Statements

- [P] Data leakage is a common problem. A survey found leakage errors in 17 fields and 329 papers, and gives a taxonomy of 8 leakage types. — Kapoor and Narayanan, 2022 (Patterns 2023), Leakage and the Reproducibility Crisis in ML-based Science, arXiv preprint, https://arxiv.org/abs/2207.07048 — checked (abstract; Patterns venue: to verify)
- [P] AMASS unifies more than 40 hours of motion, over 300 subjects and more than 11,000 motions. — Mahmood, Ghorbani, Troje, Pons-Moll, Black, 2019, AMASS: Archive of Motion Capture as Surface Shapes, ICCV 2019, https://arxiv.org/abs/1904.03278 — checked (abstract; ICCV venue: to verify)
- [P] The AMASS code repository gives three non-overlapping train, validation and test splits, following the splits recommended by AMASS. The split is by sub-dataset, not by random clip. — Ghorbani, AMASS repository README, https://github.com/nghorbani/amass — checked for "non-overlapping splits"; "by sub-dataset" is to verify (the README does not list the sets)
- [P] HumanML3D ships fixed train, val and test name lists. It doubles the data by mirroring each motion (files named M*). The README does not say how the split was made, or whether a mirror stays in the split of its original. — Guo et al., 2022, Generating Diverse and Natural 3D Human Motions from Texts, CVPR 2022, https://github.com/EricGuo5513/HumanML3D — checked (README)
- [P] FID and Inception Score are biased at a finite sample size. The bias depends on the model, so a fixed sample count does not make a fair comparison. The fix is to extrapolate to infinite samples (FID-infinity). — Chong and Forsyth, 2020, Effectively Unbiased FID and Inception Score and where to find them, CVPR 2020, https://arxiv.org/abs/1911.07023 — checked (abstract)
- [P] Variance from data sampling, parameter initialization and hyperparameter choice changes benchmark results markedly. Comparisons must account for it. — Bouthillier et al., 2021, Accounting for Variance in Machine Learning Benchmarks, MLSys 2021, https://arxiv.org/abs/2103.03098 — checked (abstract; MLSys acceptance: to verify)
- [P] Text-to-motion papers repeat evaluation 20 times and report the mean with a 95% confidence interval. — Guo et al., 2022, CVPR 2022, and Zhang et al., 2023, T2M-GPT, CVPR 2023, https://arxiv.org/abs/2301.06052 — to verify (not in the abstracts; read the experiment sections)
- [B] Chapter 10 covers sequence models: recurrent and recursive nets. The book is free online. — Goodfellow, Bengio, Courville, 2016, Deep Learning, MIT Press, https://www.deeplearningbook.org/contents/rnn.html — checked (chapter title and free access; chapter text not read)
- [B] Probabilistic ML textbooks: An Introduction (2022) and Advanced Topics (2023). — Murphy, 2022 and 2023, Probabilistic Machine Learning, MIT Press, https://probml.github.io/pml-book/ — checked (titles and years); publisher and free access: to verify
- [B] General methods that use computation win in the long run over methods built on human knowledge. — Sutton, 2019, The Bitter Lesson, blog, http://www.incompleteideas.net/IncIdeas/BitterLesson.html — to verify (page did not load: certificate error)
- [B] Seq2seq models squeeze the input into one fixed-length vector and lose early information. Attention lets the decoder read all encoder states. — Weng, 2018, Attention? Attention!, Lil'Log blog, https://lilianweng.github.io/posts/2018-06-24-attention/ — checked
- [B] The SSM recurrence keeps a constant-size state per channel. Attention's state grows with the sequence length T. — Dao and Gu, 2024, State Space Duality (Mamba-2) Part I: The Model, Goomba Lab blog, https://goombalab.github.io/blog/2024/mamba2-part1-model/ — checked for the claim; authors and date: to verify

## Use in thesis

- Kapoor and Narayanan, and the AMASS split by sub-dataset, support one split per recording and per person. Every stage (tokenizer, generator, matcher) uses the same split, so no stage sees test people.
- The open HumanML3D split rules (mirrors, origin) show why we build and check our own split, and do not trust a given list.
- Leakage through model choice supports validation-only selection, and a test split that is scored once.
- Bouthillier et al. support 20 sampling runs with mean and spread. Chong and Forsyth show that FID depends on the sample count, so every model uses the same count, and we report it.
- The background sources frame the thesis question: a fixed-size SSM state (Gu, Dao) against a growing attention cache (Weng).
