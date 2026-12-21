# A43 | Continuous decoding in Studio

Keep the existing Studio behavior. Removing periodic rebuilds failed to restore reliable forward travel on the 37 validation starts. This comparison leaves the initial prompt prefill intact and changes only the subsequent eight-token rebuilds.

| Model | Real onset supplied | Default late walks | Continuous late walks | Gained | Lost |
|---|---|---:|---:|---:|---:|
| Mamba | No | 1 | 1 | 1 | 1 |
| Mamba | 16 frames | 11 | 11 | 4 | 4 |
| Transformer | No | 1 | 2 | 1 | 0 |
| Transformer | 16 frames | 10 | 7 | 1 | 4 |

Late walks exceed 0.50 m/s mean forward speed in the last 64 frames. The measure allows a brief stop. With a real onset, Mamba exceeded the threshold in 30, 19, 6 and 4 of 37 cases across successive 0.8-second generated blocks under the default policy, compared with 30, 19, 7 and 4 with continuous decoding. Counts describe each block separately. Only four default and three continuous cases cleared both the first and last blocks. Transformer counts were 25, 14, 11 and 4 versus 25, 12, 9 and 5.

The first eight generated tokens matched in every paired comparison. All walk pairs first diverged at zero-based index 8. Rebuilding therefore changes samples, but the slowdown also appears without it. This does not isolate a training defect. A useful next test would compare one-block predictions conditioned on real versus generated history at successive boundaries, with the same prompt and draws.

[Summary](summary.csv) and [Claude handoff](relay.md). Frozen A1 Studio models only. Seed 2026 and one draw per clip. The 296 default cases reproduced A42 within 0.00001 on each recorded metric. Job compare-20261221-172318_v2 finished in 98.4 seconds. Evidence in runs/outputs/A43/measures.csv. Run tabulate_results.py and test_replay.py with pytest after generating measurements. No deployment or dissertation changes.
