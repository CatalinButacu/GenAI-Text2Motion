# A53 | Paired fine-tuning

Both A50 pilots passed the overfit gate, restored their initial weights and completed five epochs (2026, AdamW 2e-6, generator only). Each epoch used 32 turn and 32 wave windows of 40 tokens with short action labels, plus 128 walk/stop and 64 general replay examples using the A50 loss. Selection used one strict epoch-five check on 670 segments against cached A50 validation. CE was logged. CUDA reported potential nondeterminism.

The Transformer improved FID from 0.976 to 0.624. Mamba worsened from 0.962 to 1.156. Both lost top-one caption accuracy and increased sliding. Neither qualifies for Studio.

| Successful switches / 64 | Mamba parent to adapted | Transformer parent to adapted |
| --- | --- | --- |
| Turn | 0 to 0 | 1 to 0 |
| Wave | 6 to 0 | 5 to 3 |
| Walk | 22 to 23 | 15 to 14 |
| Stop | 16 to 14 | 20 to 24 |

Each cue uses two new phrasings with 32 matched draws each. Apply A52 controls at one retained token. The secondary check measures hip rotation or elevated wrist travel and is less specific than a wave. McNemar tests are exploratory and unadjusted. The 24 sampled mesh fits passed across both adaptations and all three bodies.

The frozen A34 RVQ encode/decode path lost all 32 selected turns. Median shoulder rotation fell from 165.0 to 17.6 degrees and hip rotation from 167.3 to 16.7. Every decoded speed stayed below the 0.5 m/s turn cutoff. Waves survived in 25/32 cases. This diagnostic uses selected training examples. It does not isolate the encoder, quantizer, decoder or scaling.

Run adapt.ps1 then evaluate.ps1 from the repository root. Run summary.py and reconstruction.py with the same PYTHONPATH as the launchers. Local outputs and checkpoints are in runs/outputs/A53.

## Proposed A54

Trace root yaw through scaling, encoding, quantization, decoding and joint recovery. Compare the original and a corrected path on disjoint validation turns and straight-motion controls before further generator training. Budget 30 minutes, 15 GPU minutes and two worker reviews. Preserve the frozen submission.
