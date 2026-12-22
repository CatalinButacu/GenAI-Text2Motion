# Real-time horizon: prediction written before the run (22 December 2026)

Source: docs/paper/pics/a34_minutes.csv, minutes 1 to 10, batch of 16 streams, RTX 4050 Laptop GPU, TF32.

Each playback chunk supplies 400 ms of motion. A stream is real-time while a chunk takes under 400 ms.

## Fit on minutes 1 to 10 (least squares)

- Transformer, full history: median chunk time = 9.43 + 22.88 x minute (ms).
- Transformer, slowest chunk per minute = 44.5 + 28.8 x minute (ms).
- Mamba, full state: median chunk time stays between 39.7 and 45.5 ms, with no upward trend.

## Predictions for one new 18-minute run with the same seeds and prompts

1. Transformer: the first chunk slower than 400 ms appears in minute 12 or 13. The fit crosses at 12.3.
2. Transformer: the minute median passes 400 ms in minute 18. The fit crosses at 17.1, and minute 17 sits at about 398 ms.
3. Transformer: the median for minute 15 is 352 ms, within plus or minus 10%.
4. Mamba: every minute median stays below 60 ms, and no chunk reaches 400 ms.
5. Transformer cache memory keeps growing by exactly 12,328,960 bytes per stream per minute.

A prediction fails if the run contradicts it. Every result is reported, pass or fail.
