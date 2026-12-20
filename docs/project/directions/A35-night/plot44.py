import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
INK = "#183449"
TEAL = "#006c63"
RUST = "#ad4825"
BLUE = "#2e5899"


def table(task):
    with (ROOT / f"T{task}-summary.csv").open() as stream:
        return list(csv.DictReader(stream))


def panel(ax, title, ticks, limit):
    ax.set_title(title, loc="left", size=12, color=INK, weight="bold", pad=12)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_ylim(0, limit)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.grid(axis="y", color="#dfe6ea")
    ax.set_axisbelow(True)


def switches(ax):
    data = table(42)
    panel(ax, "A    Mamba direction pairs correct out of 32", ["32 s", "36 s", "40 s"], 32)
    for policy, offset, c, name in [
        ("full", -0.17, BLUE, "Full history"),
        ("short", 0.17, TEAL, "Four seconds"),
    ]:
        v = [
            sum(
                int(r["strict"])
                for r in data
                if r["model"] == "mamba" and r["policy"] == policy and r["switch"] == str(i)
            )
            for i in [1, 2, 3]
        ]
        bars = ax.bar([i + offset for i in range(3)], v, 0.32, label=name, color=c)
        ax.bar_label(bars, padding=3, color=c)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_xlabel("Time of new instruction", fontsize=9, color=INK)


def memory(ax):
    data = table(44)
    panel(
        ax,
        "B    Individual directions correct out of 64",
        ["Mamba\nhand", "Mamba\nwalk", "Transformer\nhand", "Transformer\nwalk"],
        64,
    )
    for branch, count, offset, c, label in [
        ("omit", "once", -0.24, BLUE, "Omitted"),
        ("retrieved", "once", 0, TEAL, "Retrieved once"),
        ("retrieved", "four", 0.24, RUST, "Four times"),
    ]:
        vals = [
            int(r["correct"]) for r in data if r["branch"] == branch and r["deliveries"] == count
        ]
        assert len(vals) == 4
        bars = ax.bar([i + offset for i in range(4)], vals, 0.22, color=c, label=label)
        ax.bar_label(bars, padding=2, fontsize=9, color=c)
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7))
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.235, top=0.76, wspace=0.22)
    fig.text(
        0.055,
        0.90,
        "Instruction changes and delayed caption retrieval",
        size=18,
        color=INK,
        weight="bold",
    )
    switches(axes[0])
    memory(axes[1])
    fig.text(
        0.055,
        0.043,
        "A35 validation   /   A requires both opposite requests to succeed. B tests one stored direction after an intervening action on different histories.",
        size=9,
        color=INK,
    )
    fig.savefig(ROOT / "switches.pdf")
    if Path("runs/outputs/A35/T44").exists():
        fig.savefig("runs/outputs/A35/T44/check.png", dpi=82)
    plt.close(fig)


if __name__ == "__main__":
    main()
