# A37-T9 | Direct instruction versus reference to the opening

Use the 16 previously selected conditional pairs for both models. Freeze the same checkpoint, prompts at the opening, intervening tokens, TF32 inference, sampling uniforms, 600-second fork, four-second response and velocity thresholds. This is a paired diagnostic on existing cases. No new training or reserved trials.

1. Directly repeat the original walk and stand captions in their respective branches.
2. Give both branches the same request, “the person repeats the very first action from the beginning of the sequence”.
3. Replay the earlier ambiguous request last and require identical tokens to the saved answers. Require identical openings and neutral motifs too.
4. Report strict paired passes, walking and standing components, paired wins and losses and forward velocities. A pass requires forward velocity above 0.50 m/s for walk and below 0.30 m/s for stand. A direct advantage supports further study of reference resolution. Failure on both prompts leaves late execution unresolved. Avoid attributing it to internal memory loss.

Stop after one complete replay or 30 minutes. Use the original local A37 GPU archive and the existing TF32 environment. No threshold tuning.
