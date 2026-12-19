# A35 | Bounded retrieval pilot

Approved sequence on 20 December 2026. Preserve continuous physical state. Test cue delivery separately from retrieval accuracy and unaided recall. GPU time limited to remaining A35 allocation until extended.

1. T29. Frozen A34, 16 new matched pairs per cue per model. Generate four seconds of opening and insert the same four-second standing sample seven times within each pair. At 32 seconds replace the hidden repeat request with the original caption or a balanced within-family shuffle (eight pairs swapped). Use identical random draws across four-second branches. Score physical signs separately on each decoded block. Require visible ranking above half and more strict opposite-sign successes with oracle than both controls per cue to support that cue. Repeated filler and explicit reminders are diagnostic only.
2. T30. Cap storage and payload bytes with deterministic eviction and stream isolation.
3. T31. Retrieve prior motion by semantic similarity on eligible past events. Compare with shuffled retrieval and test abstention.
4. T32. Train read/write decisions only after a retrieval benefit. Check conflicts with current instructions.
5. T33. Compare unaided Mamba, augmented Mamba and Transformer with matched draws.
6. T34. Evaluate ten minutes only after controls pass. Report memory bytes, latency, switches, slide, jerk and recall separately.

T31 diagnostic. Supply exact stored opening tokens immediately before the hidden query without rendering them. Compare strict signs with shuffled replay and no replay on cached T29 inputs. Require more correct pairs than both controls for each family before gate training. Score opening resemblance separately. This isolates delivery with known event identity.

## T29 to T31 results

Each strict success requires both opposing directions to have the requested sign. Each row has 16 matched pairs. The opening is also the visible control. Ranking scores for the four openings were 13, 14, 14 and 14 out of 16. The original T3 control failure remains on record.

| Backbone and cue | Opening | Hidden | Correct caption | Shuffled caption | Exact motion | Shuffled motion |
|---|---:|---:|---:|---:|---:|---:|
| Mamba hand | 9 | 0 | 0 | 0 | 0 | 0 |
| Mamba walk | 6 | 1 | 0 | 1 | 0 | 0 |
| Transformer hand | 9 | 3 | 3 | 5 | 1 | 0 |
| Transformer walk | 11 | 8 | 8 | 7 | 4 | 5 |

No reminder beat both controls. No-replay tokens matched across runs. Exact replay retrieves the actual generated opening from a one-event bank, so a failed opening can still be retrieved exactly. On Mamba, sign agreement with the generated opening was 17/32 hands and 26/32 walks for both exact and shuffled replay. These are cue measurements, not action identity. Repeated filler, prefix prefill, separate block decoding, two prompts per family and small samples limit generalization. No ten-minute inference or production changes.

### Event memory

One instance per stream stores eight events by default. Each has a 512-element float32 key, 40 by 8 uint16 RVQ codes and an int64 end tick. The fixed arrays occupy 21,568 bytes excluding runtime overhead. The oldest slot is overwritten. Retrieval ranks prior events by cosine similarity, resolves ties by recency and supports score and margin thresholds. Tests passed for 6,000 writes, eviction, boundaries, isolation, copy safety, abstention and malformed inputs.

### Retrieval in isolation

Four banks each held four hand and four walk events from T25 validation. Use the original human caption as key and the first different annotation for that clip as query. The frozen base CLIP text encoder retrieved 12/32 correct event IDs versus 0/32 under one random payload permutation (chance expectation 4/32). Exact key lookup returned 32/32. A heuristic minimum 0.70 and margin 0.02 returned 15/32 with 8 correct. The models share keys so these are 32 queries total. The retrieved token arrays matched their stored payloads. Captions describe intended motion and may differ from generated motion. This lookup test is separate from hidden-query generation.

### Decision

Hold T32 through T34. Exact content delivery has yet to improve behavior. A learned conditioning path would require a revised plan and additional GPU time. Evidence under runs/outputs/A35/T29 and T31 includes probe.log, oracle.py, motion.py, retrieve.py, retrieval.csv and the corresponding token arrays.

## T32 revision approved 20 December

One extra GPU hour. Replace initial gate training with a learned projection. Each frozen generator receives a time-aligned residual from the retrieved four-second event at query and subsequent tokens. Optimize CE for four fixed passes over the 32 T25 training clips, batch two, seed 2026. Overfit two clips by reducing CE at least 10 percent before reset. Compare against absent and balanced shuffled memory with T29 draws. Require more strict successes than both controls for each family and inspect opening sign agreement, slide, jerk and jumps. This is assisted repetition with known retrieval. Defer learned selection and long runs until delivery passes.

T33 approved. Reproduce original T32 mixed history as an anchor. Independently vary standing-only history from zero to 4, 16 and 32 seconds. Keep projected event, query, draws and balanced shuffle fixed. Require higher strict pair counts than both controls on both cues and inspect opening agreement. Removing the opening from all four contexts isolates external access. With no history omit the standing prefix.

T35 approved diagnostic before T34. Replace hidden request with explicit opposite captions without projection. Match T33 histories and draws. Verify every hidden token and shuffled pair. Compare strict successes and directional ordering by history against T33.

T36 approved. Replay all T35 anchors. At 16 and 32 seconds permute earlier standing blocks across pairs by cyclic shifts drawn without replacement from 1 to 15. Four schedules seeded 2026. Preserve the final four seconds and the marginal clip set at each position. Compare mean strict count and signed separation per cue, keeping 16 pairs as the unit. No variation possible at zero or four seconds.
