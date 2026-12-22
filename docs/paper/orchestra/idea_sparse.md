# Idea

Can a text-driven avatar keep streaming motion at bounded memory and real-time speed while its motion stays as smooth as real human motion?

We compare two matched causal text-to-motion generators that share one causal motion tokenizer and differ only in the sequence mixer. One uses Mamba, a fixed-size recurrent state (15.55M parameters). The other uses a transformer, a key-value cache that grows with the stream (15.27M parameters, 1.86% apart). We stream both for up to 18 minutes and measure memory, speed per playback chunk, motion smoothness against real motion capture, and short-clip quality on a strict held-out test.

Main finding: a trade-off with exact and predicted parts.

- Memory is exact by construction and by measurement. The Mamba state is constant. The transformer cache grows by a fixed number of bytes per token.
- Speed follows a straight line. The full-history transformer passes the 400 ms real-time budget for 16 streams at minute 17, as a fit on the first ten minutes predicted. Mamba stays flat.
- Motion quality goes the other way. After ten minutes, Mamba motion is about four times jerkier than real motion and its feet slide about 2.6 times more. Transformer motion with bounded history stays within 1.5 times real.
- On short clips the transformer retrieves the correct motion more often and slides less. The FID ranking is unresolved.

Instruction following and recall of an earlier cue were weak for both models. They are reported as limitations with exact counts, not as findings.
