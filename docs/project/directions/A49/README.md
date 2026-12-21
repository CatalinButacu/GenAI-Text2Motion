# A49 | Optional motion retrieval viewer

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe docs\project\directions\A49\demo.py
```

The viewer opens in live retrieval mode. Press **W** to walk, **S** to stop, **Space** to pause or resume, **N** for the next starting history, **R** to restart and **M** to change mode. The CPU retrieves a new sequence immediately on a command or after four seconds. The five other modes replay matched examples from the same 32 histories. Replays include 1.6 seconds of history and restart on a command. Amber arms indicate the hybrid replay. The Mamba and Transformer comparisons use the existing A46 constant-control outputs from A48. Neither network runs live in this viewer.

## What this tests

Does matching the incoming pose and velocity improve transitions compared with random selection from the same filtered action and movement class? Does adding generated arm motion improve locomotion? This side study reuses A48 validation prefixes, so these numbers are exploratory. No training, dissertation, registry or Studio changes.

The bank contains 256 windows from 230 distinct nonmirrored training clips. The selection process excludes validation IDs and their mirrors. It filters by trajectory, upright posture, direction and step alternation, then prefers low sliding and suitable speed. At runtime the ranker reads only past poses and the walk or stop command. It aligns yaw, blends local bone vectors over ten frames, restores lengths and raises the skeleton just enough to avoid foot penetration with a smoothed vertical correction. The optional hybrid mixes 35% generated arm vectors before normalization. It keeps the retrieved root, legs and torso.

## Results on 32 matched histories

Speed pairs require forward velocity above 0.50 m/s for walk and horizontal speed below 0.30 m/s for stop. The stricter check also requires at least two alternating ankle leads and walking foot slide no higher than 0.25 m/s. See [A48](../A48/results.md) for limitations. Only 13 of 37 real forward-travel examples passed that slide limit.

| Method | Speed pairs | Strict pairs | Mean walk slide (m/s) | Seam jerk (cm/frame³) |
|---|---:|---:|---:|---:|
| A46 constant Mamba | 9 | 0 | 0.322 | 0.712 |
| A46 constant Transformer | 3 | 0 | 0.349 | 0.745 |
| Random selection, ten draws | 32 | 25.2 | 0.192 | 1.078 |
| Pose matching | 32 | 27 | 0.153 | 0.965 |
| Matching with Mamba arms | 32 | 27 | 0.153 | 0.963 |
| Matching with Transformer arms | 32 | 27 | 0.153 | 0.963 |

The live retriever selected 47 distinct donor clips across 64 requests. In a separate scripted sequence of eight four-second requests per history, all 128 stop segments passed the speed threshold and 120 of 128 walk segments passed the stricter check. These repeated segments share starting conditions. They are not independent validation trials. Retrieval and blending took under 1 ms at p95 in this run after loading, excluding rendering, disk loading and any neural inference.

The initial version allowed a foot to go about 0.068 m below ground. Before the vertical fix it achieved 26 strict pairs, 0.162 m/s sliding and 0.903 seam jerk. Height changes alter estimated contact and therefore the strict count. The final random-selection range was 20–30 strict pairs. The small gap against random selection does not establish a ranking advantage. The core benefit is a filtered library of recorded movements for two explicit commands. Arm blending cannot change the measured stepping by construction. The experiment gives no evidence that either generator learned to walk more reliably.

## Reproduction

The viewer uses local training assets, cached A48 arrays and runs/outputs/A49/motions.npz. From the repository root, regenerate the A49 caches if needed with the commands below. The A48 outputs must already exist.

```powershell
$env:PYTHONPATH = "docs/project/directions/A48"
New-Item -ItemType Directory -Force runs/outputs/A49
.\.venv\Scripts\python.exe docs/project/directions/A49/library.py
.\.venv\Scripts\python.exe docs/project/directions/A49/evaluate.py
.\.venv\Scripts\python.exe docs/project/directions/A49/checks.py
.\.venv\Scripts\python.exe -m pytest -q docs/project/directions/A49/test_side.py
```

[Matched results](summary.csv), [random comparison](random.csv), [donor index](library.csv) and [handoff](relay.md). Detailed local results are in runs/outputs/A49/measures.csv and chain.csv. The six modes passed a withdrawn Tk canvas smoke test. Visual quality has not been judged by a human.
