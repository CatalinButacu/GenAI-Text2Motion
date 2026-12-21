# A36-T2 | Evidence map for the English dissertation

The [owner's A34 decision](FINAL_PAPER.md#a34-evidence-for-a33-t11--2026-12-19) governs every entry. Chapter numbers follow [the English draft](faculty/main.tex). These are destinations for approved evidence, including details still to be written. The map sits outside the [40 main pages](../project/AI_MASTER.md). Links into `runs` require the local archive. On 21 December the owner approved the [A35 retrieval comparison](../project/directions/A35-night/T54.md) and verified [A37 diagnostics](../project/directions/A37/review.md) for Chapter 6, sections 6.4 to 6.7. See [local playback](../project/directions/A37/playback.csv) and [minute medians](../project/directions/A37/timing.csv). Section 6.8 and the discussion use the [conditional follow-up](../project/directions/A37/review.md). Section 6.9 uses the [late prompt replay](../project/directions/A37/late.md). Section 6.10 compares [matched delays](../project/directions/A37/delay.md). Section 7.4 uses the [training audit](../project/directions/A37/training-audit.md). Section 6.11 uses the [A38 eight-second comparison](../project/directions/A38/report.md). Section 6.12 uses the [suffix and prompt order experiment](../project/directions/A38/history.md). Section 6.13 uses the [fresh replication and conditioning comparisons](../project/directions/A38/conditioning.md). Historical comparisons remain outside the draft.

## What was held constant?

| Destination | Evidence | Source |
|---|---|---|
| [3.1–3.2 Data](faculty/chapters/data.tex) | Strict HumanML3D at 20 fps. Normalization used 14,924 training entries. | [Training provenance](../../runs/outputs/A34/view/stats_provenance.json), [hashes](../../runs/outputs/A34/T2-hashes.json) |
| [4.2–4.3 Tokenizer and generator](faculty/chapters/03_solutia_propusa.tex) | Eight 1,024-way codes per two frames, 800 nominal bits/s. Both width-320 generators used RVQ. | [Baseline](../../runs/outputs/A34/baseline.yaml), [protocol](../project/directions/A34-protocol.md), [lock](../../runs/outputs/A34/T10/lock.json) |
| [5.1 Validation](faculty/chapters/04_testare.tex) | Seed 2026, TF32, 356 segments. Minimize paired mean FID over 20 common checks per stage, including the 40 rescored tokenizer checkpoints. | [Frozen rules](../../runs/outputs/A34/protocol.json), [paired histories](../../runs/outputs/A34/T10/lock.json), [T7 scores](../../runs/outputs/A34/T7/scores.jsonl) |
| [5.1 Locked short clips](faculty/chapters/04_testare.tex) | One closed pass per checkpoint. The 40–196 frame filter excluded 250 short and 1,818 long segments. Of 4,502 retained segments from 2,073 recordings, 2,251 were mirrors. R@1 used 4,480. | [Approved coverage](FINAL_PAPER.md#selection-and-short-clips), [A34-T11 record](../project/epic_tasks.csv), [endpoint counts](pics/a34_short.csv) |

## Which checkpoints and short-clip differences did the experiment support?

[6.1 Checkpoint selection and short clips](faculty/chapters/results.tex) uses [the lock](../../runs/outputs/A34/T10/lock.json) for validation FID at revision `234d96b`. Under `selected.tokenizer`, FSQ scored 0.04629 and RVQ 0.03857 at epoch 100, update 23,300. RVQ won selection. Under `selected.generator`, Mamba scored 1.37222 and Transformer 1.43535 at epoch 80, update 18,640. Match each CSV run ID to the basename of `checkpoints.*.run`.

For table `tab:short`, use the unrounded CSV values for first minus second. The CSV preserves the minus signs lost in the decision record. The 95% percentile intervals use 2,000 paired recording resamples at seed 2026. They describe recording variation conditional on one training seed.

| Artifact row | First vs second | First | Second | Difference [95% interval] |
|---|---|---:|---:|---|
| [mpjpe_mm](pics/a34_short.csv) | FSQ vs RVQ | 62.773 mm | 53.101 mm | +9.671 [8.586, 10.706] mm |
| [fid](pics/a34_short.csv) | Mamba vs Transformer | 2.0106 | 1.9711 | +0.0396 [−0.2126, 0.3002] |
| [r1_pp](pics/a34_short.csv) | Mamba vs Transformer | 21.14% | 23.86% | −2.723 [−4.290, −1.051] percentage points |
| [slide_m_s](pics/a34_short.csv) | Mamba vs Transformer | 0.29624 m/s | 0.28294 m/s | +0.01330 [0.00633, 0.02032] m/s |

[7.2 Interpretation](faculty/chapters/discussion.tex) should distinguish lower RVQ joint error and better Transformer retrieval and sliding from the unresolved primary FID ranking. The interval cannot establish equivalence.

## Did delivery translate into a response?

- [5.1 Ten-minute streams](faculty/chapters/04_testare.tex) follows the [delivery amendment](../../runs/outputs/A34/T13/delivery.md). Across 96 synthetic streams, each condition used four hand and four walking pairs. A four-second cue preceded standing and neutral four-second requests ending each minute. Live prefix insertion advanced state outside training. Rebuilds used current text with 35 tokens every step or 16 every 19 steps. The original cue text never returned.
- [6.2 Controls](faculty/chapters/results.tex) links [matched and shuffled validation distances](../../runs/outputs/A34/T3.json) of 2.741 and 9.492 to the [120 fixed-history switch checks](../../runs/outputs/A34/T13/gate.json), [six matched controls](../../runs/outputs/A34/T13/matched.json) and [visible scores](pics/a34_recall.csv) of 6–7/8.
- [6.2 Response](faculty/chapters/results.tex) separates 1,920 on-time changes from [791 misses](../../runs/outputs/A34/T13/failures.json). Use [all 60 bins](pics/a34_minutes.csv) for delivery, misses and delay capped at four seconds. Two-second windows sampled every half second compared incoming and previous captions. Six-way retrieval used four-second blocks.

### Chapters [6.2 and 6.3](faculty/chapters/results.tex) | Minute ten and cost

Join [minute summaries](pics/a34_minutes.csv) and [paired recall](pics/a34_recall.csv) by run, cell and minute. Use minute ten for retrieval, sliding, jerk, paired wins and median latencies. Round retrieval percentages half up (31.25% becomes 31.3%). Take maximum persistent bytes across all ten minutes from [isolated timing](../../runs/outputs/A34/T14/isolated/minutes.csv).

| Cell | R@1 | Sliding m/s | Jerk cm/frame³ | Wins | Peak B/stream | ms/token | ms/8 frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| mamba-continuous | 6.7% | 0.406 | 2.184 | 5/8 | 769984 | 8.66 | 39.66 |
| mamba-window | 43.3% | 0.292 | 0.916 | 5/8 | 733120 | 12.17 | 53.24 |
| mamba-reset | 31.3% | 0.331 | 0.977 | 4/8 | 770304 | 8.77 | 40.63 |
| transformer-continuous | 52.9% | 0.183 | 0.601 | 8/8 | 123291392 | 58.97 | 239.60 |
| transformer-window | 61.7% | 0.125 | 0.490 | 2/8 | 1478080 | 7.65 | 37.23 |
| transformer-reset | 56.7% | 0.146 | 0.516 | 2/8 | 739584 | 7.86 | 37.42 |

[6.2 Results](faculty/chapters/results.tex) and [7.1 Discussion](faculty/chapters/discussion.tex) use [2,000 paired timeline resamples within cue family](pics/a34_recall.csv), seed 2026. Continuous Transformer reached 100% [100, 100] with gain over reset of 75 pp [37.5, 100]. Eight unanimous wins force the collapsed interval. Continuous Mamba reached 62.5% [25, 87.5] with gain 12.5 pp [0, 37.5]. Only continuous Transformer cleared both lower bounds (>50% and >0 pp). The other five comparisons were inconclusive. Its [query_r1 across ten minutes](pics/a34_minutes.csv) gives 22/160 literal query matches. Feature ordering can reflect persistence or rehearsal.

[5.1 Timing](faculty/chapters/04_testare.tex) and [7.3 Limits](faculty/chapters/discussion.tex) distinguish [Transformer-only recovery](../../runs/outputs/A34/T13/recovery.md) and the [excluded timing failure](../../runs/outputs/A34/T14/cost.err) from the [isolated replay](../../runs/outputs/A34/T14/isolated/method.md). One fixed order, RTX 4050 Laptop, batch 16. Window and reset stayed below 2 MiB per stream including prefix and playback buffers, excluding weights and temporary allocations. Synchronized token timing starts with prompts ready. Playback includes encoding changes and zero-lookahead RVQ decoding through CPU transfer. [All 9,000 chunks](../../runs/outputs/A34/T14/isolated/minutes.csv) took under 400 ms, maximum 326.95 ms. Transport, pacing and display were excluded. Single-stream latency remains unknown.

[1.2 Question](faculty/chapters/01_introducere.tex) and [8 Conclusions](faculty/chapters/05_concluzii.tex) connect the [only threshold crossing](pics/a34_recall.csv) to the [largest persistent state](pics/a34_minutes.csv). The experiment establishes neither deliberate nor general recall. Architectural superiority and stability beyond 600 seconds remain unestablished.
