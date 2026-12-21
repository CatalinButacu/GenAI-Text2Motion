# A44 shared relay

Owner approved 21 December. Claude Code external workers propose code and checks. Codex verifies replies and runs GPU. No training or service edits. Budget 16 GPU minutes, 35 elapsed minutes and four short Claude Code replies. Cache runs/outputs/A44 by role. Use only these excerpts. Return NEED if blocked.

A43 found that removing periodic rebuilds did not restore walking. Now test history quality on 37 selected validation walk starts. Frozen Studio Mamba and Transformer, same seeds from A42. One token is two 20 fps frames. Initial standing prefix 32 frames. Predict five blocks of 16 frames (8 tokens each). At each block compare 1) prior generated tokens from standing, 2) prior generated tokens after real onset supplied through frame 48, 3) recorded prefix up to this block, re-encoded in isolation with last feature replaced by previous as in A42. For each request, use only last 16 tokens of history, identical draws for stand and walk and all arms. Decode just history and proposed block. Score final 16 frames for forward speed above .50 m/s and standing horizontal speed below .30. Also score recorded next block to contextualize deceleration. No oracle refresh during deployment.

## Closed 21 December

Claude Code Haiku used the signed-in Pro account in isolated print sessions with tools and persistence disabled. Reuse the four successful local replies in runs/outputs/A44. No additional queries required.

- predict.json supplied block generation and draw sharing. Codex removed the premature onset row.
- review.json suggested replay checks. Refreshed histories legitimately include past onset frames. Only unseen frames must be excluded.
- report.json supplied the summary routine. Codex corrected walk_under_stand to test forward speed under the stand request.
- design.json proposed matched transitions and masking after drift. The causal explanation was unverified. Only the diagnostic findings and proposed experiment are retained.

Read results.md and summary.csv before further calls. No active jobs. The next training comparison is pending owner approval.
