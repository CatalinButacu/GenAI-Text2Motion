# Studio smoke test: evidence models on three bodies (22 December 2026)

Scripts: [studio_smoke.py](studio_smoke.py) and [studio_bodies.py](studio_bodies.py). Raw output is in runs/outputs/studio_smoke/.

Path: the real Studio motion service (configs/service.yml), started on port 8799, with the registry entries `a34-rvq` in configs/studio_thesis.yaml. These are the A34 RVQ tokenizer (check 100) and both generators at epoch 80, the checkpoints scored in the dissertation. Prompt "a person walks forward", 600 tokens.

| Model       | Frames       | Chunks | First chunk s | Wall time s | ms per step | Peak GPU GB |
| ----------- | ------------ | ------ | ------------- | ----------- | ----------- | ----------- |
| Mamba       | 1,200 (60 s) | 150    | 0.31          | 46.4        | 19.6        | 0.57        |
| Transformer | 1,200 (60 s) | 150    | 0.28          | 46.4        | 20.7        | 0.50        |

All frames are finite. The service confirmed the checkpoint it loaded. Wall time is shorter than playback because the service paces delivery at up to 1.25 times real time.

SMPL-X fit on the first 10 s (200 frames), with the Studio fit defaults:

| Model       | Neutral cm | Male cm | Female cm |
| ----------- | ---------- | ------- | --------- |
| Mamba       | 1.10       | 1.14    | 1.23      |
| Transformer | 1.08       | 1.08    | 1.23      |

## Model state measured live (second run, same day)

The service now reports the bytes of the decode state after each token. Studio shows it in the status line and logs the peak.

| Model       | State at first chunk | State at last chunk | Peak        |
| ----------- | -------------------- | ------------------- | ----------- |
| Mamba       | 1,459,200 B          | 1,459,200 B         | 1,459,200 B |
| Transformer | 163,840 B            | 983,040 B           | 983,040 B   |

Guidance (cfg 2.5) runs two rows per stream, so each value is twice the single-row state. Mamba: 2 x 729,600 B, constant. Transformer: 2 x 20,480 B x 24 tokens at most, because configs/service.yml re-anchors every 8 tokens with 16 tokens of context. Studio therefore runs a bounded window policy, not the continuous-history policy of the real-time horizon test. A live view of the growing cache needs a continuous setting.

## Continuous-history setting (configs/service_continuous.yml)

Same models and prompt, re-anchoring off. The live record of the last chunk (60 s of motion):

| Model       | State        | Cached tokens | ms per token | Last chunk ms | GPU allocated MB |
| ----------- | ------------ | ------------- | ------------ | ------------- | ---------------- |
| Mamba       | 1,459,200 B  | 0             | 19.6         | 320           | 560              |
| Transformer | 24,576,000 B | 600           | 24.9         | 323           | 515              |

The transformer value is exactly 2 rows x 20,480 B x 600 tokens. The rotary transformer has no position table, so the continuous setting needs no step limit. Chunk wall time includes the service pacing at 1.25 times real time. The continuous setting cannot change the prompt mid-stream, because steering needs re-anchoring.

Not covered: the aitviewer window itself.
