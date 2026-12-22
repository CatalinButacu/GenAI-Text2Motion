# A54 | Restore the trained heading correction

The A34 training forward pass adds a learned increment to normalized channel zero. Historical token decoding skipped it. Applying the existing head to the same reconstructed latent before denormalization reproduces the forward pass. No prompt rules, original yaw or new weights are needed. The original paper comparison remains frozen.

| Input | Windows | Turn passes before / after | Mean absolute heading error before / after |
| --- | ---: | ---: | ---: |
| A53 training turns | 32 | 0 / 32 | 148.76° / 2.34° |
| Strict validation turns | 88 | 7 / 72 | 82.98° / 7.54° |
| Strict validation straight walks | 30 | 0 / 0 | 9.03° / 1.40° |

The CPU probe selects one 80-frame window per eligible validation clip, excluding all A53 examples and training IDs. Starting every eight frames, take the first A52 turn or, if absent, the first forward walk below ten degrees. Compare signed net shoulder rotation between the first and last eight frames. These are selected examples from validation, not a population-wide test. Reproduce with probe.py using the PYTHONPATH in evaluate.ps1.

The GPU comparison (evaluate.ps1) uses identical generated tokens for each decoder. In generated.csv, prompts 0 and 1 request a turn, 2 walking and 3 standing. Each uses the same 32 draws. All six checkpoints produced zero qualifying turns without the head. With the head, counts per 64 turn prompts were 4/4 for A34 Mamba/Transformer, 3/2 for A50 and 3/5 for A53. Generated controls showed more rotation. For A34 mean absolute heading change rose from 6.0° to 27.5° for Mamba and from 4.5° to 17.4° for Transformer. Generated token quality remains an open problem.

Streaming changed only channel zero. An initial GPU whole-clip comparison differed on unrelated channels by up to 0.00174. The final check compares whole-clip and streamed heading, and requires exact equality on all other channels between paired streaming paths. CPU tests also check reconstruction and chunk boundaries. The GPU run used the enabled flag before separating the configuration into heading.yaml. Final registry and decoder selection were verified separately.

Select mamba:a34-heading or transformer:a34-heading in Studio. The ordinary short names preserve the historical path. Keep historical evaluation metrics labeled with their decoder. A follow-up should compare generated heading drift on neutral prompts against turn responsiveness before changing defaults.
