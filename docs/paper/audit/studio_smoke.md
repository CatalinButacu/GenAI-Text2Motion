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

Not covered: the aitviewer window itself, and the display of state memory in the interface, which Studio does not show yet.
