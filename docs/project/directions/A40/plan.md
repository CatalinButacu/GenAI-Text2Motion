# A40 | Short histories and paired steering

Approved 21 December. Budget 40 GPU minutes, 55 minutes elapsed and two review requests. Keep A39 and paper experiments intact.

1. Repeat the A39 paired steering test on originals and A39 pilots with 16, 8, 4 and 2 retained tokens. Compare identical prefixes. Prefer a short context with more paired successes and low transition jerk and sliding.
2. Train both original generators on opposite instructions with the same prior tokens. Score each real eight-token continuation under the correct and opposite caption using the same history. Add twice the positive part of 0.12 plus correct CE minus wrong CE to correct CE. Rotate history lengths 2, 4, 8 and 16 equally. Use AdamW at 0.000002 and disable dropout for matching comparisons. Repeat the overfit gate, seed 2026 and five epochs. Select on validation FID only.
3. On 32 fresh seeds per backbone, replay the original 40-token prefix for both weights and verify that the original 16-token replay exactly matches native streaming. Compare successful pairs, standing, walking, jerk and sliding against originals. Require lower FID, improved paired response, no loss in standing and no increase in either motion cost before integration. Hold current Studio weights otherwise.
