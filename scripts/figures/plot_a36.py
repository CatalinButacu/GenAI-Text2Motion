# python scripts/figures/plot_a36.py
import csv
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

PAPER = Path(__file__).resolve().parents[2] / "docs" / "paper"
MODELS = ("Mamba", "Transformer")
STYLES = (("continuous", "#185489", "o-"), ("window", "#b4480a", "s--"), ("reset", "#087461", "^:"))
CELLS = tuple(f"{model.lower()}-{policy}" for model in MODELS for policy, _, _ in STYLES)
MINUTES = tuple(range(1, 11))
MOTION = (
    ("r1", "Six-way R@1 (%)", 100),
    ("foot_skate_m_per_s", "Sliding (m/s)", 1),
    ("mean_jerk_cm_per_frame3", "Jerk (cm/frame³)", 1),
)
COST = (
    ("state_peak_B", "Peak state (MiB/stream)", 2**-20),
    ("token_median_ms", "Token (ms)", 1),
    ("playback_chunk_median_ms", "Eight frames (ms)", 1),
)
SHORT = (
    ("mpjpe_mm", "Joint error (mm)"),
    ("fid", "FID"),
    ("r1_pp", "R@1 (percentage points)"),
    ("slide_m_s", "Sliding (m/s)"),
)


def read_rows(name: str) -> list[dict[str, str]]:
    with (PAPER / "pics" / f"a34_{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def save(fig: Figure, name: str) -> None:
    fig.savefig(
        PAPER / "faculty" / f"a36_{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
    )


def interval(
    ax: Axes, y: int, row: dict[str, str], fields: tuple[str, str, str], scale: int
) -> None:
    lo, point, hi = (float(row[key]) * scale for key in fields)
    ax.hlines(y, lo, hi, color="#185489", linewidth=2)
    ax.plot([lo, hi], [y, y], "|", color="#185489", ms=9)
    ax.plot(point, y, "o", color="#185489")


def short_clips() -> None:
    rows = read_rows("short")
    data = {row["metric"]: row for row in rows}
    if len(rows) != len(SHORT):
        raise ValueError("Expected four short-clip estimates")
    fig = Figure(figsize=(7, 2.4), layout="constrained")
    for ax, (metric, label) in zip(fig.subplots(2, 2).flat, SHORT, strict=True):
        ax.set_title(label, fontsize=11)
        ax.axvline(0, color="0.45", ls="--")
        interval(ax, 0, data[metric], ("lo", "delta", "hi"), 1)
        ax.set_yticks([])
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.12)
    save(fig, "short")


def recall(minutes: dict[tuple[str, int], dict[str, str]]) -> None:
    rows = read_rows("recall")
    data = {row["cell"]: row for row in rows}
    if len(rows) != len(CELLS):
        raise ValueError("Expected six recall estimates")
    fig = Figure(figsize=(7, 3.2), layout="constrained")
    score, gain = fig.subplots(1, 2)
    for ax, label, threshold, start in (
        (score, "Direction recall (%)", 50, 0),
        (gain, "Gain over reset (pp)", 0, -50),
    ):
        ax.set_title(label, fontsize=11)
        ax.set_xticks(range(start, 101, 25))
        ax.set_xlim(start - 8, 108)
        ax.set_ylim(-0.6, 5.6)
        ax.axvline(threshold, color="0.45", ls="--")
        ax.axhline(2.5, color="0.8")
        ax.set_yticks([])
    score.set_yticks(range(5, -1, -1), [cell.replace("-", " ").capitalize() for cell in CELLS])
    for i, cell in enumerate(CELLS):
        row = data[cell]
        end = minutes[cell, 10]
        if any(row[key] != end[key] for key in ("run", "minute", "recall")):
            raise ValueError(cell)
        interval(score, 5 - i, row, ("lo", "recall", "hi"), 100)
        if not cell.endswith("-reset"):
            interval(gain, 5 - i, row, ("gain_lo", "gain_vs_reset", "gain_hi"), 100)
        else:
            gain.text(0, 5 - i, "Reference", ha="center", va="center", backgroundcolor="white")
    save(fig, "recall")


def trends(
    minutes: dict[tuple[str, int], dict[str, str]],
    metrics: tuple[tuple[str, str, float], ...],
    name: str,
) -> None:
    fig = Figure(figsize=(7, 5.6), layout="constrained")
    axes = fig.subplots(3, 2, sharex=True, sharey="row")
    for col, model in enumerate(MODELS):
        axes[0, col].set_title(model)
        for ax, (field, label, scale) in zip(axes[:, col], metrics, strict=True):
            for policy, color, style in STYLES:
                cell = f"{model.lower()}-{policy}"
                values = [float(minutes[cell, m][field]) * scale for m in MINUTES]
                ax.plot(MINUTES, values, style, color=color, ms=4, label=policy.capitalize())
            if col == 0:
                ax.set_ylabel(label)
            ax.set_xticks(MINUTES)
            ax.grid(axis="y", color="0.9")
        axes[-1, col].set_xlabel("Minute")
    for ax, (field, _, _) in zip(axes[:, 0], metrics, strict=True):
        if field == "state_peak_B":
            ax.set_yscale("log", base=2)
            ax.set_yticks([1, 4, 16, 64, 128], ["1", "4", "16", "64", "128"])
        else:
            ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False
    )
    save(fig, name)


def main() -> None:
    rows = read_rows("minutes")
    minutes = {(row["cell"], int(row["minute"])): row for row in rows}
    if len(minutes) != len(rows) or set(minutes) != {(c, m) for c in CELLS for m in MINUTES}:
        raise ValueError("Expected ten unique minutes per condition")
    short_clips()
    recall(minutes)
    trends(minutes, MOTION, "motion")
    trends(minutes, COST, "cost")


if __name__ == "__main__":
    main()
