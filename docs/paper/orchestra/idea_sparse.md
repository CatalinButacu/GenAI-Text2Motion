# Idea

Can a text-driven avatar keep moving at bounded cost while it keeps physical continuity, follows the current instruction and remembers relevant past events as the stream grows?

We compare two matched causal generators over the same motion tokens. One uses Mamba, with a fixed-size state. The other uses a transformer, with a key-value cache that grows. They differ only in the sequence mixer (15.55M and 15.30M parameters). Text conditions each token. We stream them for ten minutes under three memory policies: continuous, a sliding window, and a periodic reset. Then we measure motion quality, instruction following, recall of an earlier cue, and cost per minute.

The contribution is the measurement: where each design fails, and at what horizon, with matched controls. A fixed state bounds memory by construction. The open question is what that bound costs in motion quality and recall.
