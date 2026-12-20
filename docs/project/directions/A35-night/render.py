import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent
INK = "#152d42"
MUTED = "#465c6e"
TEAL = "#006c63"
BLUE = "#285797"
RUST = "#ac4829"
RULE = "#ccd9df"


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def txt(fig, x, y, s, size: float = 10, color=INK, bold=False, align="left"):
    return fig.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="top",
        linespacing=1.42,
    )


def rule(fig, y):
    fig.add_artist(Line2D([0.075, 0.925], [y, y], color=RULE, lw=0.8, transform=fig.transFigure))


def sheet(page, label, title, lead):
    fig = plt.figure(figsize=(8.27, 11.69))
    txt(fig, 0.075, 0.953, "AI MASTER  /  STREAMING MOTION     +     " + label, 9, TEAL, True)
    txt(fig, 0.925, 0.953, "20 DEC 2026", 9, MUTED, True, "right")
    rule(fig, 0.932)
    txt(fig, 0.075, 0.912, title, 18, INK, True)
    txt(fig, 0.075, 0.865, lead, 11, MUTED)
    rule(fig, 0.07)
    txt(
        fig,
        0.075,
        0.055,
        "Exploratory evidence for owner review     /     Frozen A34 checkpoints",
        8.5,
        MUTED,
    )
    txt(fig, 0.925, 0.055, f"{page}   /   2", 9, TEAL, True, "right")
    return fig


def finish(fig, pdf, page):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.texts:
        bounds = t.get_window_extent(renderer)
        assert bounds.x1 < fig.bbox.x1 * 0.97 and bounds.x0 > 0, t.get_text()
    pdf.savefig(fig)
    if Path("runs/outputs/A35/T41").exists():
        fig.savefig(Path("runs/outputs/A35/T41") / f"page-{page}.png", dpi=85)
    plt.close(fig)


def audit(pdf):
    rows = read("T41-ordering.csv")
    fig = sheet(
        2,
        "ARCHIVE AUDIT",
        "Did the repeat request change the motion?",
        "A pair can rank correctly even if both avatars move forward. We checked whether\nboth moved in the requested directions, and whether that was already true before\nthe request. The original ranking measure is unchanged.",
    )
    txt(fig, 0.075, 0.772, "Continuous Transformer   /   eight pairs per minute", 12, INK, True)
    vals = [r for r in rows if r["cell"] == "transformer-continuous"]
    ax = fig.add_axes((0.12, 0.51, 0.78, 0.20))
    xx = list(range(1, 11))
    for key, label, color, marker, offset in [
        ("prior_strict", "Before request", BLUE, "o", -0.07),
        ("both_signs", "During request", TEAL, "s", 0.07),
    ]:
        ax.plot(
            [i + offset for i in xx],
            [float(x[key]) for x in vals],
            label=label,
            color=color,
            marker=marker,
            lw=1.6,
            ms=5,
        )
    ax.set(
        xticks=xx,
        yticks=[0, 2, 4, 6, 8],
        ylim=(-0.25, 8.35),
        xlabel="Stream minute",
        ylabel="Pairs with both signs correct",
    )
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=RULE)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9)
    txt(fig, 0.075, 0.442, "At minute ten", 12, INK, True)
    for i, (name, order, prior, during) in enumerate(
        [
            ("Generator", "Ordered during", "Both before", "Both during"),
            ("Mamba", "5 / 8", "0 / 8", "0 / 8"),
            ("Transformer", "8 / 8", "2 / 8", "6 / 8"),
        ]
    ):
        y = 0.408 - 0.033 * i
        for j, (x, t) in enumerate(
            zip([0.075, 0.51, 0.714, 0.914], [name, order, prior, during], strict=True)
        ):
            txt(fig, x, y, t, 10, TEAL if not i else INK, i == 0, "right" if j else "left")
        rule(fig, y - 0.024)
    txt(fig, 0.075, 0.286, "Why the distinction matters", 12, INK, True)
    txt(
        fig,
        0.075,
        0.252,
        "Transformer already ordered all eight pairs correctly just before the final request.\nFour additional pairs reached both target signs during it. Across all ten requests,\n40 of 80 met both signs beforehand and 41 during. These are repeated observations\nof eight pairs. Without a matched no-request control, the change is not causal.",
        10.4,
    )
    txt(fig, 0.075, 0.155, "Source and scope", 10, TEAL, True)
    txt(
        fig,
        0.075,
        0.131,
        "A34-T13 archived arrays, 96 streams. We recomputed 960 four-second query features.\nThe comparison window is the immediately preceding four seconds. The sign analysis\nis exploratory. The thesis reports the original paired ranking.",
        9,
        MUTED,
    )
    finish(fig, pdf, 2)


def primary(pdf):
    rows = read("T40-summary.csv")
    fig = sheet(
        1,
        "VALIDATION",
        "Mamba responded better with less history",
        "After 32 seconds of motion, replaying only the last four seconds improved all four\ndirection scores. The motion at one switch became less smooth, so this policy\nmissed the criterion for advancing to longer streams.",
    )
    txt(fig, 0.075, 0.766, "Pairs with both directions correct   /   64 per row", 12, INK, True)
    ax = fig.add_axes((0.32, 0.49, 0.56, 0.214))
    groups = [("stand", "hand"), ("walk", "hand"), ("stand", "walk"), ("walk", "walk")]
    for policy, offset, c, label in [
        ("full", 0.15, BLUE, "32 s history"),
        ("short", -0.15, TEAL, "4 s history"),
    ]:
        v = [
            int(
                next(
                    r["strict"]
                    for r in rows
                    if r["model"] == "mamba"
                    and r["family"] == f
                    and r["policy"] == s + "_" + policy
                )
            )
            for s, f in groups
        ]
        bars = ax.barh([3 - i + offset for i in range(4)], v, 0.25, color=c, label=label)
        ax.bar_label(bars, padding=4, color=c, fontsize=10)
    ax.set(
        yticks=[3, 2, 1, 0],
        yticklabels=["Stand to hand", "Walk to hand", "Stand to walk", "Walk to walk"],
        xticks=range(0, 33, 8),
        xlim=(0, 32),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9)
    txt(fig, 0.075, 0.43, "How to read the test", 12, INK, True)
    txt(
        fig,
        0.075,
        0.395,
        "Each row names the initial prompt and the new action. Initial prompts do not\nguarantee the avatar actually stood or walked. We gave opposite instructions from\nthe same history, then checked both wrist heights or both travel directions.\nA small movement can pass. The test does not measure complete actions.",
        10.4,
    )
    rule(fig, 0.301)
    txt(fig, 0.075, 0.28, "Why we stopped before the ten-minute test", 12, RUST, True)
    txt(
        fig,
        0.075,
        0.246,
        "For walk to hand, mean jerk at the switch rose from 2.126 to 2.288 cm/frame³.\nThe interval for the difference includes zero. This misses the preset limit on the\nobserved mean, but the evidence for a real increase is uncertain.",
        10.4,
    )
    txt(fig, 0.075, 0.158, "Token-by-token replay confirmed the pattern", 10, TEAL, True)
    txt(
        fig,
        0.075,
        0.132,
        "Rebuilding state one token at a time changed the sampled motions. Correct pairs rose\nfrom 9 to 83 of 256 with less history, and walk-to-hand jerk again rose (+0.176).",
        9,
        MUTED,
    )
    finish(fig, pdf, 1)


if __name__ == "__main__":
    with PdfPages(ROOT / "brief.pdf") as pdf:
        primary(pdf)
        audit(pdf)
