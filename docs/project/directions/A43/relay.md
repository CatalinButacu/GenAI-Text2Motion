# A43 coordination

Goal: test whether periodic rebuilding after a prompt causes the failure to sustain forward travel. Owner approved Claude Code external workers. Codex alone runs GPU jobs, checks code and records results. No changes to Studio or training. Two short independent replies, shared cache here. Use only the supplied excerpts. No command execution. Return NEED if blocked.

Repeat 37 A42 validation starts with identical seeds, frozen Mamba and Transformer, stop and walk prompts. History is 16 motion tokens after a fresh prompt prefill. Generate 40 tokens or 32 when 8 real walk tokens supplied. Each token gives two frames at 20 fps. First scored frame is 32 or 48, respectively. Compare default rebuilding every eight generated tokens against uninterrupted state. Measure forward velocity per 16 frames and on the common last 64 frames. Stand criterion horizontal speed under .30, walk forward over .50 m/s. A42 late walk counts without/with supplied steps were 1/11 and 1/10.

## Ownership and cache

- Claude Code Haiku via the signed-in Claude Pro session supplies isolated code and reviews. Tools, MCP servers, skills and conversation persistence disabled for these calls. No API credentials supplied.
- Cache in runs/outputs/A43. Read successful JSON results before sending a task. Each role has a separate file. Reuse unchanged answers. Send only a small new brief for missing evidence or a clarification. Never execute an agent reply directly.
- architecture.json supplied continuous() for compare.py. Verified initial prefill and subsequent incremental steps.
- evaluation.json proposed replay and prefix checks. test_replay.py compares all 296 control measurements against A42 and checks the first divergence.
- report.json supplied the summary routine. tabulate_results.py adds an eight-group check.
- Budget 16 GPU minutes, 35 elapsed minutes, four short Claude calls with a 0.30 USD CLI budget per call. Claude estimates are usage metadata. They do not measure subscription quota or actual charges.
- interpretation.json proposed checking divergence in Transformer after 16 supplied frames. This was already recorded. All 37 walk pairs in each model and supplied condition first differed at generated token index 8. No additional GPU run needed.

## Final state

Completed 21 December. See summary.csv and results.md. No active tasks or clarification. For future sessions read this file before requesting new Claude work. Send only the new question, relevant results and small code excerpts. Keep shared evidence local. Use the existing Claude Pro login and check that no separate API billing override is active. Cache replies by epic and role. Do not retry a successful task.
