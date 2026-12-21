# A38 | Switching within eight seconds

The [plan](plan.md), [training crops](data.json) and [runner](switch.py) were frozen in 7350583. The GPU process ran for 80.3 seconds including setup and shutdown. Its local log is runs/outputs/A37/gpu/switch-20261221-123345_v2.log. Outputs are in runs/outputs/A38. The runner needs the local A37 GPU helpers and A34 model archive.

## What changed?

With the same decoder context and draws, resetting the frozen generator recovered 14 Mamba pairs and 18 Transformer pairs with zero losses. Walking onset jerk fell, but sliding increased by 0.148 and 0.253 m/s. The reset changes both retained history and the location of the new prompt. This result rules out exceeding the training duration as a necessary condition for failure. It does not isolate a cause.

The timed update gained no pairs over either comparison with history retained. Mamba lost one. Transformer tied on paired success and missed one standing instruction relative to the frozen generator. Do not extend the sequence length on this evidence. An intermediate reset that preserves some recent motion is a possible future comparison.

## Checks and limitations

- [Counts and motion quality](summary.csv), [paired changes](contrasts.csv) and [all response measurements](cases.csv) use the original GPU scores. Idle walking counts describe the no-request branch repeated for reference in each state row. Each draw contributes a single no-request response per arm.
- The 32 crops use separate non-mirrored training IDs. Root-motion labels are proxies. Before the switch, mean horizontal speed was below 0.16 m/s. Walking examples exceeded 0.50 m/s forward velocity in the response window. Low-motion controls were below 0.10 m/s in absolute forward velocity. These constraints do not exclude gestures.
- Overfit gates on one recorded transition per condition passed after 22 and 20 steps for Mamba, 31 and 34 for Transformer, independent then timed. Original generator weights were restored before each four-pass update. The tokenizer and text encoder remained fixed. No weights were saved or selected. PyTorch warned that the attention backward kernel can be nondeterministic. A single training seed does not measure run-to-run uncertainty.
- The audit matched histories across arms and recomputed outcomes from all 24 output archives. CPU decoding matched all 960 threshold classifications. Maximum absolute differences in forward velocity, onset jerk and sliding were 0.000135 m/s, 0.01691 cm per frame cubed and 0.03350 m/s respectively. Root jump counts agreed. These classifications are paired observations on 32 draws per generator.
- Two focused tests passed for real crop loading and second-prefix target alignment. Ruff and Pyright passed. The repository maintenance checker excludes Python under docs. No full repository test run was performed.
