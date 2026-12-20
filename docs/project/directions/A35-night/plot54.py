
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from plot53 import save, style

from render import BLUE, INK, MUTED, ROOT, RUST, TEAL, read, rule, sheet, txt


def report(pdf):
    rows = read("T54-summary.csv")
    data = {(r["model"], r["family"], r["arm"]): r for r in rows if r["split"] == "all"}
    fig = sheet(
        3,
        "T54",
        "Does the shorter history help after lookup?",
        "On new draws we let each model retrieve a caption from memory. Both settings\nkept the preceding instruction. Only the amount of past motion changed.\nEach group contains 128 matched histories across 16 validation captions.",
    )
    groups = [
        ("mamba", "hand"),
        ("mamba", "walk"),
        ("transformer", "hand"),
        ("transformer", "walk"),
    ]
    for j, (metric, title) in enumerate(
        [("correct", "Correct sign"), ("above_010", "Above 0.1 in the requested direction")]
    ):
        ax = fig.add_axes((0.12 + 0.435 * j, 0.525, 0.36, 0.19))
        ax.set_title(title, fontsize=9.5, loc="center", color=INK, weight="bold", pad=10)
        for arm, dx, c, label in [
            ("base_retrieved", -0.175, BLUE, "4 seconds"),
            ("brief_retrieved", 0.175, TEAL, "0.2 seconds"),
        ]:
            values = [int(data[m, f, arm][metric]) for m, f in groups]
            bars = ax.bar([i + dx for i in range(4)], values, 0.33, label=label, color=c)
            ax.bar_label(bars, padding=2, fontsize=8, color=c)
        ax.set_xticks(range(4), ["M\nhand", "M\nwalk", "T\nhand", "T\nwalk"])
        ax.set(yticks=[0, 32, 64, 96, 128], ylim=(0, 128))
        style(ax)
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.779),
        frameon=False,
        fontsize=9,
    )
    txt(
        fig,
        0.075,
        0.46,
        "M = Mamba     /     T = Transformer     /     Direction and size checks as on page 1",
        9,
        MUTED,
    )
    txt(
        fig, 0.075, 0.414, "Mean cost with 4 seconds and 0.2 seconds of prior motion", 11, INK, True
    )
    for i, name in enumerate(["Model", "Mamba", "Transformer"]):
        y = 0.38 - i * 0.038
        values = [name]
        for f, metric, title in [
            ("hand", "onset", "Hand jerk"),
            ("walk", "onset", "Walk jerk"),
            ("walk", "slide", "Walk slide"),
        ]:
            if i == 0:
                values.append(title)
            else:
                values.append(
                    " to ".join(
                        f"{float(data[name.lower(), f, a][metric]):.3f}"
                        for a in ("base_retrieved", "brief_retrieved")
                    )
                )
        for x, t in zip([0.075, 0.305, 0.533, 0.75], values, strict=True):
            txt(fig, x, y, t, 9, TEAL if not i else INK, i == 0)
        rule(fig, y - 0.027)
    txt(fig, 0.075, 0.254, "Reading the cost table", 11, INK, True)
    txt(
        fig,
        0.075,
        0.22,
        "Jerk at the switch averages the three third differences across the boundary in\ncm/frame³. Walking slide is the average speed of a foot judged to be in contact\nwith the ground, in m/s. Lower values are preferable for both measurements.",
        10,
    )
    txt(fig, 0.075, 0.142, "Scope", 10, RUST, True)
    txt(
        fig,
        0.075,
        0.116,
        "One switch at 40 seconds on reused validation captions. The test does not show that\nthe same behavior persists during long, uninterrupted generation.",
        9,
        MUTED,
    )
    save(fig, pdf, 3, 3)


if __name__ == "__main__":
    with PdfPages(ROOT / "switch-study.pdf") as pdf:
        from plot53 import context, retrieval

        retrieval(pdf, 3)
        context(pdf, 3)
        report(pdf)
