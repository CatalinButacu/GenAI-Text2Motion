# Thesis chain

Read this first in every session. Update the Now section at every step.

## Root question (owner, 2026-12-08)

Can a text-to-motion system stream motion without end, at bounded cost, and still remember the past?

The means: two matched twins share one causal RVQ tokenizer at 20 fps. They differ only in the sequence mixer.

- Mamba keeps a fixed state (15,553,480 parameters).
- Transformer keeps a growing cache (15,269,000 parameters).

## Sub-questions and their state (docs/paper/CLAIMS.csv, 62.5% done)

- Q6 short-clip quality: C01 to C04 audited, all unguided. The guided test pass changes C02 and C04. The owner decides.
- Q5 cost: the Mamba state is 0.77 MB and constant. The cache grows 12.3 MB per minute (C05, C21). The Transformer misses real time from minute 17 (C22). C22 was measured unguided and needs a guided rerun.
- Q1 continuity at minute 10: Mamba fails (C08). The Transformer passes on jerk (C09).
- Q2 prompt memory: holds in 3 of 6 cells (C10).
- Q3 story memory: a new instruction at 588 s is not executed (C11).
- Q4 history memory: delayed recall fails for both twins (C12 to C14).
- System: tokenizer causal (C15), twins matched (C16), heading restored (C17).
- Demo: Studio live (C18, measuring). Writing: citations (C19) and 40 pages (C20) open.

## Why the current work exists

The owner said "B, improve first" on 2026-12-22. The generator was weak (validation FID 1.2, R@1 21%), so every answer above rested on it. Epic A58 asks how far the twins can move toward published HumanML3D quality.

## What A58 found

1. Guidance 6, with no training, cut validation FID from 1.2 to 0.25 and lifted R@1 from 21% to 37-42%. Real motion reaches R@1 49%.
2. On the guided test pass, FID is 0.891 for Mamba and 0.754 for the Transformer. R@1 is 39.8% and 43.7%.
3. The weakness left is jerk: 1.10-1.13 cm/frame³, against the tokenizer floor of 0.68 and real motion at 0.56. The generator causes most of it, not guidance.

## Now

A58: fix the training stage. The generator does not yet have thesis quality (owner, 2026-12-23).

- Test 1, done, negative: letting each code see the earlier ones does not smooth the motion. Mamba at guidance 6: jerk 1.268 against 1.245 for the control and 1.103 with no extra head. The idea is dropped.
- Test 2, done: the jitter comes from random sampling at all 8 code levels. The finest four carry about 40% of the excess. The first code alone explains little, and there is no sign of error build-up.
- Test 3, done, positive: sample the history as before, but decode the average of the fine codes. With the first two codes sampled, jerk falls about 20% (Mamba 1.121 to 0.905, Transformer 1.114 to 0.893). FID changes by +0.007 and +0.057, and R@1 by about one point. No training was needed.
- Decided by the owner on 2026-12-24: both twins draw two codes and average the finer six. It is in the shared decoding and the live service.
- Test 4, done, mixed: both twins retrained with stronger history noise. At epoch 95 the written rule is met: FID falls from 0.263 to 0.218 (Mamba) and from 0.283 to 0.213 (Transformer), with R@1 about equal. But over four runs jerk rises about 10% in both twins (0.903 to 0.987, 0.908 to 0.996). The Mamba FID gain is small on fresh runs and absent at epochs 90 and 100. The new twins are not adopted.
- Test 5, done, negative: a lower sampling temperature does not repair this. At 0.8 the new twins are about as smooth as the old ones, but FID roughly doubles. The old twins stay, at temperature 1.0.
- Test 6, done, negative: the smoothness loss lowers jerk (Mamba, epoch 20: 0.846 against 0.877 for the plain fine-tune and 0.903 for the current twin), but FID rises to 0.462 against 0.284. It is not worth finishing.
- Pattern: history noise, cooler sampling and the smoothness loss all trade smoothness against FID. Only the averaged fine codes cut jerk by 20% at a small cost.
- Best twins on 2026-12-24: A34 epoch 80, guidance 6, temperature 1.0, top-p 1.0, two drawn codes. Mean of four validation runs: Mamba FID 0.284, R@1 36.8%, jerk 0.903; Transformer 0.303, 42.1%, 0.908.
- Owner verdict in Studio, 2026-12-24: rejected. Body parts pass through each other and prompts are not followed well. The twins are not frozen. Training continues, with pretraining and fine-tuning allowed.
- Test 7, done: both faults come from the generator. Crossing frames: real 1.4%, tokenizer 1.3%, twins about 6%. Turn captions: R@1 67% for real motion, 37% and 43% for the twins. The whole caption enters the model as one vector.
- Plan approved by the owner on 2026-12-24, about 30 GPU hours: (1) word-level text input, (2) pretraining on BABEL, (3) fine-tuning against body crossing. It replaces the plan for bigger twins.
- Step 1, done, split result: caption words as text input, epoch 100, four fresh runs. Mamba passes the written rule: R@1 on detailed prompts 34.6% to 38.2%, on all prompts 36.6% to 39.5%, FID equal, jerk just inside the limit (0.909 to 0.939). The Transformer fails: detailed prompts 40.5% to 40.1%, jerk 0.909 to 0.980, crossing frames 6.4% to 7.4%, but FID improves from 0.326 to 0.217.
- With words, the R@1 gap between the twins falls from 5.0 to 2.3 points. One training seed, so this is an observation, not a claim.
- Owner decision, 2026-12-24: both twins use word-level text.
- Step 2, done, negative: pretraining on HumanML3D plus BABEL labels, then HumanML3D alone, with about the same number of clips seen. Four fresh runs against the word-text twins. Detailed prompts do not improve (Mamba 38.2% to 38.3%, Transformer 40.1% to 38.9%). FID gets worse (0.279 to 0.329, 0.217 to 0.329), and crossing frames rise (6.1% to 6.7%, 7.4% to 8.7%). The word-text twins stay.
- Fixed before step 2: a start from a checkpoint dropped the trained text encoder. The earlier fine-tunes of test 6 had this handicap.
- Fixed in step 2: empty word slots start as exact zeros, which overflowed the gradient norm in the Transformer. The norm now uses 64 bits.
- Found: in the word-text Transformer the bias of the text projection has a larger gradient than all other weights together, at epochs 20, 60 and 100, so every measured step is clipped. In Mamba it stays small. The effect on quality is not measured. It is a possible unfairness in the twin comparison.
- Owner decision, 2026-12-25: retrain both word-text twins with the corrected start. In a check of 200 steps, the new start removes the gradient fault in the Transformer (200 of 200 steps to 0 of 200).
- Retraining done, adopted (A58-T19): both twins pass every written limit at common epoch 65. The gradient fault is gone (0 of 60 steps). Four fresh runs: Mamba FID 0.281, R@1 40.2%, jerk 0.946, crossing 6.4%; Transformer 0.223, 43.3%, 0.947, 7.1%. This fixes a fault. It is not a quality gain for Mamba.
- Best twins after the retraining: a58_wordbias_{twin}_check065 (validation only). With the fix the R@1 gap is 3.1 points, against 2.3 before it. One seed, so this is an observation.
- Found before step 3: a usual penalty would not work. The averaged motion that the training loss sees crosses in 1.6% (Transformer) and 1.8% (Mamba) of frames, about as real motion. Generated validation motion crosses in 7.1% and 6.3% at guidance 6, and 4.3% and 4.0% without guidance. With real history, guidance 6 and two drawn codes it is 3.8% and 3.5%. So the penalty must act on guided, drawn motion. It can reach only part of the excess, because the rest appears when the model runs on its own output.
- Crossing penalty, done, adopted (A58-T18): both twins pass every written limit. Four fresh runs against the start twins: crossing frames 7.1% to 4.1% (Transformer) and 6.4% to 4.0% (Mamba). The plain fine-tune stays at 6.7% and 6.3%, so the penalty causes the gain. FID, R@1 and jerk stay inside the limits. Real motion is 1.4%, so an excess remains. Cost: in the Transformer, R@1 falls 8.2 points on dance and 6.2 on wave captions, in all four runs. Mamba does not show this.
- Best twins now: a58_ftcrossing_{twin}_check010 (validation only). The longer training (A58-T20) is not needed by the written rule and does not run.
- Test pass, done (A58-T21), once: Mamba FID 0.817, R@1 40.8%, crossing 2.7%; Transformer 0.486, 45.6%, 2.8%. Before (2026-12-22): 0.891, 39.8% and 0.754, 43.7%. Jerk falls from about 1.15 to 0.96 in both.
- Paired against the old twins: the Transformer gain is clear (FID -0.27, R@1 +1.9 points). The Mamba gain in FID and R@1 is inconclusive. Real test motion: R@1 57.1%, crossing 1.0%.
- Found: the Transformer gained more, so the FID gap grew from 0.14 to 0.33 [0.24; 0.44]. Claim C02 says that the FID ranking is unresolved. That no longer holds for these twins. The owner decides the claim text.
- Found 2026-12-25 after an owner question: the November twins were much better on the same clips. Official validation list, 765 clips: November FID 0.168 (Transformer) and 0.177 (Mamba); now 0.624 and 0.956 (one run). November test FID was 0.085 and 0.110. Their weights are lost.
- What changed since November: a causal tokenizer, 10 tokens per second instead of 5, and 15,740 training entries instead of 23,384. The share of each cause is not measured.
- Our strict test list is not the official one: 4,860 of its 5,992 entries come from the official training list. So its scores cannot be compared with published papers. The strict validation list is small and differs strongly from the strict test list (real against real FID 10.4), so validation FID near 0.2 was too optimistic.
- Studio has the new twins as a58-words. The live check is open.
- Full official training list, done (A58-T22): the rule fails. FID on official validation, old list to full list: Transformer 0.717 to 0.718, Mamba 0.932 to 0.885, both inconclusive. Only the Mamba R@1 gain is clear (+3.4 points [1.1; 5.3]). More training data is not the main cause of the loss since November.
- Found 2026-12-26 in the old logs: November used 8 clips per weight update, today 64, with the same learning rate. So November made 8 times more updates per epoch (2,802 against 350), and also 50% noise on whole past steps. At about 34,000 updates the Transformer has the same FID in both periods (0.76 without the noise, against 0.72 to 0.78 now). Mamba does not match (0.50 against 0.70 to 0.88), so something else also hurts Mamba. Old curves use 628 clips, new ones 765. This is a lead, not a proof.
- Now (owner, 2026-12-26): train both twins with the November recipe on the causal tokenizer (A58-T23), about 17 GPU hours: 8 clips per update, 50% whole-step noise, 60 epochs. It tests if the recipe restores the November quality.
  log: D:/thesis/runs/outputs/A58/T23/queue.log
- Next: score both twins against the A58-T22 twins, then the owner decides on adoption. Claims C02 to C04 wait for the final twins. Before the long-stream tests, check their held-out recordings against the official training list.

## Open owner questions

1. Report both test passes (unguided first, guided second) and update C02 and C04?
