# Proof map (2026-12-20)

Each research question from [NORTH_STAR](../project/NORTH_STAR.md), with its proof state. Numbers were recomputed from raw files. PaperOrchestra inputs: [idea](orchestra/idea_sparse.md), [log](orchestra/experimental_log.md). Write nothing until every row is PROVEN or NEGATIVE.

| Question                        | State    | What is missing                                                  | Closing experiment                                                                                                               | GPU       |
| ------------------------------- | -------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Q1 Motion stays coherent        | PARTIAL  | intervals, real-motion reference, steps across minute boundaries | score cached A34/T13 streams across boundaries against real validation motion, bootstrap by timeline (extend A34/T13/metrics.py) | 0         |
| Q2 Current instruction persists | PARTIAL  | shuffled control on generated streams, intervals                 | shuffle labels within each minute on cached distances, paired intervals                                                          | 0         |
| Q3 New instruction takes effect | PARTIAL  | ordered completion at 10 min, intervals                          | fork 16 histories per twin at 588 s, three actions vs no switch (adapt A35/T42/study.py)                                         | 5-7 min   |
| Q4 Earlier information survives | PARTIAL  | recent motion not held identical                                 | force identical post-cue tokens, fork query vs no request at 600 s (extend A35/T29/oracle.py)                                    | 6-9 min   |
| Q5 Cost stays bounded           | PARTIAL  | batch 1, counterbalanced order, intervals                        | repeat A34/T14/isolated/cost.py at batch 1                                                                                       | 15-30 min |
| Q6 Short clips and tokenizer    | PROVEN   | -                                                                | -                                                                                                                                | 0         |
| A35 memory interventions        | NEGATIVE | -                                                                | -                                                                                                                                | 0         |

Audit: no document-only headline number found. A34 test was scored once per checkpoint (A34/T11/closed.json). FINAL_PAPER.md lines 45-46 show corrupted minus signs. The historical step50 test runs (20 passes each) are not A34 evidence.
