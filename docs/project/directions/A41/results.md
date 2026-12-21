# A41 | Frozen Studio candidates

Keep the original Studio path. The selector chose zero successful walks across all four settings. No model parameters changed.

The [summary](summary.csv) counts 32 paired requests per setting. First uses the first draw. Chosen ranks four sampled eight-token branches before sampling the remaining 32 tokens. Available counts seeds with at least one successful candidate for each requested action, using hindsight only for diagnosis. See the [plan](plan.md) for the scoring rule. The same suffix draws were used across candidates. Unlike A40 the response window excludes the first 0.8 seconds and covers only the last 3.2 seconds. Avoid direct cross-epic rate comparisons.

At 16 retained tokens neither model produced a successful forward walk among 128 candidates. At four tokens Mamba produced four successful walks across four seeds, and the selector missed all four. Transformer produced none. Removing the facing requirement, mean horizontal speed exceeded 0.50 m/s for at least one candidate on 3 and 5 Mamba seeds at 16 and 4 tokens respectively, and zero Transformer seeds. A better ranker alone cannot recover walking where every sampled option fails.

Warm single-request p95 was 440 and 572 ms for Mamba and 360 and 373 ms for Transformer at 16 and 4 tokens respectively. These 12 repeated measurements per setting exclude text encoding, network and viewer time. They are preliminary. All stored prefixes and selected indices passed the audit. Shuffling future tokens left the rankings unchanged on the first batch for each setting.

The complete job ran for 230.7 seconds. An indexing failure and a guard time conversion error ended two earlier attempts after 24.2 and 150.6 seconds. Both were fixed. Mamba CSV hashes matched on the partial and complete runs. Evidence in runs/outputs/A41/complete includes probe-20261221-164651_v2.log and probe-result.json. Run summary.py from the repository root to verify the tables. No thesis claim changed.

Next proposed diagnostic uses real validation walk starts. Compare raw motion, a frozen tokenizer round trip, generation from a standing prefix, and generation after a short real walk onset. This separates representation loss, starting motion and sustaining motion before any further training.
