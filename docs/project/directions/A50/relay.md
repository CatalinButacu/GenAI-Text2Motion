# A50 | Trained generators in Studio

Approved 21 December. Only the existing Studio app. Compare locked A34 RVQ Mamba and Transformer to Studio A1 FSQ on a common validation population. Preserve archives. Train matched twins with seed 2026 and token CE on legally listed training data only, overfit first, validation FID only every five epochs, patience ten and no CE early stop. Test generated outputs on existing SMPL-X neutral, male and female through Studio. No retrieval or separate app. Time box 90 minutes, 65 GPU minutes, four short Claude Code reviews. No test access, public actions or edits to reported thesis results.

## Protocol

Run the four PowerShell stages in order from the repository root with the local checkpoints and views available. Use a fresh output directory at runs/outputs/A50. Keep the existing results and checkpoint hashes for comparison. Each stage refuses to overwrite a completed run.

1. baseline compares both complete A1 and A34 systems on the first 128 strict validation IDs. The views have distinct normalization statistics. The comparison cannot isolate tokenizer effects.
2. paired uses a single-example overfit gate and restores the original weights before each five-epoch pilot. Each twin sees the same 128 whole-clip captions on 64-frame crops plus 128 A45 examples balanced over four speed transitions. Speed labels approximate standing and walking. Each transition supervises the last eight of 24 tokens. The natural captions supervise all 24. Train only the generator with AdamW at 0.000002 and batch size 16. The single epoch-five validation check ends the pilot before patience could trigger. Log CE on 32 disjoint validation clips.
3. avatars loads each checkpoint through the Studio pipeline. Generate 640 tokens with seven prompt changes. Check finite joints throughout and fit frames 210 through 217 to each body on CPU. The mesh checks cover 10,475 vertices per frame. The body columns give rounded fit errors in cm for that one sample. They do not measure real-time rendering, whole-stream fit or semantic correctness.
4. confirm reloads the four RVQ checkpoints and evaluates all 595 strict validation IDs. Compare FID only within columns. The screen scores 142 segments and the full pass scores 670. R1 is top-one text retrieval and skate is foot sliding in m/s. These exploratory scores use seed 2026 and overlap the screening set. Keep the frozen dissertation results separate.

## Steering

For 32 paired draws per condition, begin standing and switch at token 40 to walking or standing. Verify identical token prefixes. Compare retaining 16 tokens against clearing history only at that boundary. Count walking when forward velocity exceeds 0.50 m/s and standing when horizontal root speed is below 0.30 m/s over frames 10 through 69 after the change. Jerk is the mean magnitude of the third position difference around the boundary in cm/frame^3. These two commands cannot establish general English comprehension.

## Reopen the local pilot in Studio

```powershell
text2motion studio --config configs/generator/studio_a34/rvq.yaml --backbone mamba --ckpt runs/outputs/A50/mamba-pilot.pt --tokenizer_ckpt runs/checkpoints/tokenizer/a34_rvq_check100.pt
```

For the other pilot replace both occurrences of `mamba` with `transformer`. Omit `--model` for these local files because a registry selection overrides explicit checkpoint paths.

## Decision

The Transformer pilot had the highest full validation R1 (23.28%) and improved FID over its parent (1.109 to 0.976). It also increased foot sliding (0.269 to 0.280 m/s) and managed only five walking switches out of 32. The Mamba pilot had the lowest FID (0.962) but lower R1 than its parent. Keep the locked A34 entries as Studio defaults. Use the Transformer pilot for further prompt-following research. Clearing history improved walking for every RVQ checkpoint while increasing boundary jerk and sliding. Test partial retention next before changing the service.
