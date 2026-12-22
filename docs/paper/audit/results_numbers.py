# .\.venv\Scripts\python.exe docs/paper/audit/results_numbers.py
import csv
import json
from pathlib import Path

P = "D:/thesis/docs/paper/pics/"
R = "D:/thesis/runs/outputs/A34/"
out = []


def check(claim, text_value, source_value, tol):
    ok = abs(float(text_value) - float(source_value)) <= tol
    out.append((claim, text_value, round(float(source_value), 6), "OK" if ok else "MISMATCH"))


lock = json.loads(Path(R + "T10/lock.json").read_text())["selected"]
check("val FID RVQ", 0.03857, lock["tokenizer"]["rvq"], 5e-6)
check("val FID FSQ", 0.04629, lock["tokenizer"]["fsq"], 5e-6)
check("val FID Mamba", 1.37222, lock["generator"]["mamba"], 5e-6)
check("val FID Transformer", 1.43535, lock["generator"]["transformer"], 5e-6)

short = {r["metric"]: r for r in csv.DictReader(Path(P + "a34_short.csv").read_text().splitlines())}
table = {
    "mpjpe_mm": (62.773, 53.101, 9.671, 8.586, 10.706, 5e-4),
    "fid": (2.0106, 1.9711, 0.0396, -0.2126, 0.3002, 5e-5),
    "r1_pp": (21.14, 23.86, -2.723, -4.290, -1.051, 5e-3),
    "slide_m_s": (0.29624, 0.28294, 0.01330, 0.00633, 0.02032, 5e-6),
}
for m, (a, b, d, lo, hi, tol) in table.items():
    r = short[m]
    for name, v, key in (
        ("first", a, "first"),
        ("second", b, "second"),
        ("delta", d, "delta"),
        ("lo", lo, "lo"),
        ("hi", hi, "hi"),
    ):
        check(f"tab:short {m} {name}", v, r[key], tol)

t3 = json.loads(Path(R + "T3.json").read_text())
check("matched distance", 2.741, t3["direct"], 5e-4)
check("shuffled distance", 9.492, t3["shuffled"], 5e-4)

rec = {r["cell"]: r for r in csv.DictReader(Path(P + "a34_recall.csv").read_text().splitlines())}
tc, mc = rec["transformer-continuous"], rec["mamba-continuous"]
for claim, v, src in (
    ("TC recall %", 100, float(tc["recall"]) * 100),
    ("TC recall lo", 100, float(tc["lo"]) * 100),
    ("TC gain pp", 75, float(tc["gain_vs_reset"]) * 100),
    ("TC gain lo", 37.5, float(tc["gain_lo"]) * 100),
    ("TC gain hi", 100, float(tc["gain_hi"]) * 100),
    ("MC recall %", 62.5, float(mc["recall"]) * 100),
    ("MC recall lo", 25, float(mc["lo"]) * 100),
    ("MC recall hi", 87.5, float(mc["hi"]) * 100),
    ("MC gain pp", 12.5, float(mc["gain_vs_reset"]) * 100),
    ("MC gain lo", 0, float(mc["gain_lo"]) * 100),
    ("MC gain hi", 37.5, float(mc["gain_hi"]) * 100),
):
    check(claim, v, src, 1e-6)
visible = sorted(round(float(r["visible"]) * 8) for r in rec.values())
out.append(
    ("visible wins 6-7 of 8", "6-7", str(visible), "OK" if set(visible) <= {6, 7} else "MISMATCH")
)
above = [c for c, r in rec.items() if r["outcome"] == "above both"]
out.append(
    (
        "only TC clears both",
        "transformer-continuous",
        str(above),
        "OK" if above == ["transformer-continuous"] else "MISMATCH",
    )
)

mins = list(csv.DictReader(Path(P + "a34_minutes.csv").read_text().splitlines()))
m10 = {r["cell"]: r for r in mins if r["minute"] == "10"}
streams = {
    "mamba-continuous": (0.406, 2.184, 5, 769984, 8.66, 39.66),
    "mamba-window": (0.292, 0.916, 5, 733120, 12.17, 53.24),
    "mamba-reset": (0.331, 0.977, 4, 770304, 8.77, 40.63),
    "transformer-continuous": (0.183, 0.601, 8, 123291392, 58.97, 239.60),
    "transformer-window": (0.125, 0.490, 2, 1478080, 7.65, 37.23),
    "transformer-reset": (0.146, 0.516, 2, 739584, 7.86, 37.42),
}
for cell, (sl, jk, wins, peak, tok, chunk) in streams.items():
    r = m10[cell]
    check(f"tab:streams {cell} sliding", sl, r["foot_skate_m_per_s"], 5e-4)
    check(f"tab:streams {cell} jerk", jk, r["mean_jerk_cm_per_frame3"], 5e-4)
    check(f"tab:streams {cell} wins", wins, sum(json.loads(r["wins"])), 0)
    allpeak = max(int(x["state_peak_B"]) for x in mins if x["cell"] == cell)
    check(f"tab:streams {cell} peak bytes", peak, allpeak, 0)
    check(f"tab:streams {cell} token ms", tok, r["token_median_ms"], 5e-3)
    check(f"tab:streams {cell} chunk ms", chunk, r["playback_chunk_median_ms"], 5e-3)
r1 = {c: float(r["r1"]) for c, r in m10.items()}
out.append(
    (
        "TW highest minute-10 retrieval",
        "transformer-window",
        max(r1, key=r1.get),
        "OK" if max(r1, key=r1.get) == "transformer-window" else "MISMATCH",
    )
)
lowest = (
    min(m10, key=lambda c: float(m10[c]["foot_skate_m_per_s"])),
    min(m10, key=lambda c: float(m10[c]["mean_jerk_cm_per_frame3"])),
)
out.append(
    (
        "TW lowest sliding and jerk",
        "transformer-window",
        str(lowest),
        "OK" if set(lowest) == {"transformer-window"} else "MISMATCH",
    )
)
check("TW cue ordering wins", 2, sum(json.loads(m10["transformer-window"]["wins"])), 0)
check("slowest chunk ms", 326.95, max(float(x["playback_max_ms"]) for x in mins), 5e-3)
check("chunks over 400 ms", 0, sum(int(x["chunks_over_400ms"]) for x in mins), 0)
bounded = [
    max(int(x["state_peak_B"]) for x in mins if x["cell"] == c)
    for c in ("transformer-window", "transformer-reset")
]
out.append(
    (
        "bounded attention below 2 MiB",
        "<2097152",
        str(bounded),
        "OK" if max(bounded) < 2 * 1024 * 1024 else "MISMATCH",
    )
)

for row in out:
    print(" | ".join(str(x) for x in row))
print("TOTAL", len(out), "MISMATCH", sum(r[3] == "MISMATCH" for r in out))
