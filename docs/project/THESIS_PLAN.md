# Thesis plan (owner approved 2026-12-12)

Main question: can the system stream motion from text without a time limit, at a fixed cost per step, while keeping what matters from the past? Twin question: does Mamba's fixed-size state cost quality compared with the transformer's growing KV cache?

| # | Statement | Finished when |
|---|---|---|
| S1 Tokenizer | Short tokens at 20-30 fps (2-4 frames) rebuild motion best per bit and per compute; higher frame rates do not help at equal capacity. | All 20 grid cells scored: quality, time to target, inference speed; pilot controls (configs/pilot_walkrun). |
| S2 Twins, short clips | At equal parameter count, Mamba matches the transformer: FID within noise, R@1 within 0.01. | Both twins trained on legal data with tgl_fsq_20fps_100ms (patience 10), 20-run validation scores, test split scored once. |
| S3 Cost | Mamba's time per token and memory stay flat with stream length; the transformer's grow. | ms per token and memory at 10 s, 1 min, 10 min for both twins. |
| S4 Memory at equal size | With a 35-token window (same memory as the Mamba state), Mamba keeps more of the past. | Long-stream scores per segment for both twins, paired 95% intervals. |
| S5 Long streams | Training on real long recordings (A1) keeps motion realistic far beyond the training length (today FID 4 -> 14 after 5 s, about 90 after 2.5 min). | Stream FID and R@1 at 1 and 10 min, with and without A1, on held-out whole BABEL recordings. |

Dates (one training at a time; two at once overflowed the 6 GB GPU, see STATUS 2026-12-12): Dec 12-13 clean twins and their 20-run evaluations; Dec 14 S3 cost benchmark and S4 long streams for both twins; Dec 14-15 A1 fine-tune for both twins and S5 long-stream evaluations; Dec 15-19 tokenizer grid (S1); Dec 19-20 walk and run priors; Dec 21-22 test split once, figures and text.

Done means: each statement has a clear yes or no with its measurement and interval.
