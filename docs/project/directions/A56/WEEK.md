# Thesis handoff | 22–27 December 2026

**Resume at A56-T3. Training is complete. Evaluation has not started.** This snapshot was checked on Tuesday 22 December. On later visits, check the [task register](../../epic_tasks.csv) and local files first. The dates are a proposed schedule. Nothing is scheduled automatically.

## Paste into a fresh Claude Code or Copilot session

```text
Work from D:\thesis. Read AGENTS.md, the project handoff guide and docs/project/directions/A56/WEEK.md. Use the A56 rows of the two project CSVs. A56 is approved. Verify local evidence and take the first unfinished task. Follow the linked instructions for that task. Do not retrain, repeat the two reviews, change Studio defaults or open the test split. Continue within A56. Preserve unrelated edits. Update the task row and handoff before leaving. Report completed task, measured result, artifact, live PID or blocker, and next task in five lines. Stop at the repository owner decisions.
```

Use one terminal session as the orchestrator. A direct Claude Code session can start with `claude --model haiku` when available. In Copilot choose a low-cost model available to the direct session. Repository worker roles retain their assigned models and read-only permissions. Never have two sessions launch the same job. Reuse the two completed A56 reviews. Do not load old chat transcripts, full logs or trial tables into an agent prompt.

## One task at a time

| Date | ID | State at handoff | Single goal | Evidence required to finish |
| --- | --- | --- | --- | --- |
| Tue 22 | T1 | Done | Reuse the A55 train/validation split and prepare equivalent captions | 256 training windows, 32 validation windows, disjoint IDs |
| Tue 22 | T2 | Done | Fine-tune both A34 generators with caption contrast | Two verified checkpoints, five epochs each, 670 scored validation segments each |
| Wed 23 | T3 | Next | Establish whether evaluation is safe to start | Dependencies and hashes verified, no duplicate run, resource guards clear |
| Wed 23 | T4 | Open | Evaluate six model versions | Six model files and one complete aggregate with 2,304 rows |
| Thu 24 | T5 | Open | Check avatar compatibility | 18 unique sampled body fits with finite errors |
| Thu 24 | T6 | Open | Produce the comparison tables | Five CSVs, counts and paired results independently checked |
| Fri 25 | T7 | Open | Decide whether A56 met its goal | One evidence-based verdict per architecture, including regressions |
| Sat 26 | T8 | Open | Write the English case study | One concise draft with measured table, limitations and evidence links |
| Sun 27 | T9 | Open | Close the epic and preserve the next starting point | Checked task rows, local commit, current handoff and one recommendation |

Friday can be a buffer if the run is delayed. Continue early when results are ready. Each ID above has the prefix `A56-`. Keep this table as a starting snapshot. Update the register for live progress.

## Read only the section you need

1. **Why and what already happened** — [Research record](HISTORY.md). Read this once when joining the project.
2. **T3–T5** — [Preflight, launch once, monitor, recover and verify](RUN.md). Start here on the thesis PC.
3. **T6–T9** — [Analysis, decision, paper and closeout](DECIDE.md). Skip here when the complete aggregate and body checks exist.
4. **Task state** — [Epics](../../epics.csv), [tasks](../../epic_tasks.csv), [handoff guide](../../handoff/README.md).

## Non-negotiable context

The owner wants the strongest trained English text-to-motion model for the existing Studio app. Compare Mamba and Transformer fairly. Use the same motion generator with neutral, male and female SMPL-X bodies. Keep the 40-page English AI master's dissertation focused on original experiments. The intended defense is February 2027. Administrative checks can wait. A49's separate viewer and retrieval work are closed.

A56 is an experiment. Both new checkpoints remain local. No promotion has been approved. The corrected A34 Studio entries are `mamba:a34-heading` and `transformer:a34-heading`. The short names use historical decoding. Preserve the frozen submission. No test-set tuning, public action or push.

## Five-line handoff after each session

```text
Task and state — A56-T__
Evidence — one measured count or comparison and path
Process — monitor PID, Python PID and log, or none
Blocker — exact failure and attempt count, or none
Next — one action, finish criterion and any owner decision
```

If the context window is nearly full, save these lines in the Studio handoff and update the register. A new agent can resume from the files. A repository clone alone lacks the ignored weights, datasets and raw results under `runs/`.
