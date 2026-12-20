from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from render import BLUE, INK, MUTED, ROOT, RULE, RUST, TEAL, read, rule, sheet, txt


def save(fig, pdf, page, total):
    for artist in fig.texts:
        if artist.get_text() == f"{page}   /   2":
            artist.set_text(f"{page}   /   {total}")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.texts:
        bounds = t.get_window_extent(renderer)
        assert bounds.x1 < fig.bbox.x1 * 0.96 and bounds.x0 > 0, t.get_text()
    pdf.savefig(fig)
    path = Path("runs/outputs/A35/T53")
    if path.exists():
        fig.savefig(path / f"report-{page}.png", dpi=82)
    plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=5)
    ax.grid(axis="y", color=RULE, lw=0.6)


def retrieval(pdf, total=2):
    fig = sheet(
        1,
        "T51",
        "Did retrieval improve the response?",
        "A memory lookup can find the right caption while the avatar barely moves.\nWe checked three outcomes on new prompts after 40 seconds of motion.\nEach group contains 64 histories, with the T50 adjustment enabled.",
    )
    data = [
        r
        for r in read("T51-summary.csv")
        if r["split"] == "fresh" and r["arm"] == "retrieved" and r["head"] == "hidden"
    ]
    strength = [
        r
        for r in read("T51-strength.csv")
        if r["split"] == "fresh"
        and r["arm"] == "retrieved"
        and r["head"] == "hidden"
        and r["target"] == "0"
    ]
    for r, q in zip(data, strength, strict=True):
        assert (r["model"], r["family"]) == (q["model"], q["family"])
        r.update(q)
    ax = fig.add_axes((0.125, 0.50, 0.78, 0.22))
    for j, (col, title, c) in enumerate(
        [
            ("hits", "Event found", BLUE),
            ("correct", "Correct sign", TEAL),
            ("at_010", "Above 0.1", RUST),
        ]
    ):
        v = [int(x[col]) for x in data]
        bars = ax.bar([i + 0.23 * (j - 1) for i in range(4)], v, 0.21, label=title, color=c)
        ax.bar_label(bars, padding=2, color=c, fontsize=9)
    ax.set_xticks(
        range(4), ["Mamba\nhand", "Mamba\nwalk", "Transformer\nhand", "Transformer\nwalk"]
    )
    ax.set(yticks=[0, 16, 32, 48, 64], ylim=(0, 70))
    style(ax)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=9)
    txt(fig, 0.075, 0.425, "The three counts are separate measurements", 12, INK, True)
    txt(
        fig,
        0.075,
        0.39,
        "The blue bar counts correct lookups. The green bar counts all movements with the\nrequested sign, including lucky matches after a wrong lookup. Orange adds a size\ncheck of 10 cm in mean wrist height difference or 0.1 m/s in travel speed. These\nthresholds illustrate sensitivity and have no established perceptual interpretation.",
        10,
    )
    rule(fig, 0.296)
    txt(fig, 0.075, 0.275, "The walking gain did not replicate", 12, INK, True)
    txt(
        fig,
        0.075,
        0.24,
        "Mamba went from 31 to 41 correct walking directions when retrieval replaced a\ndirection-free request in the replay. On new prompts it went from 39 to 37. Both\nsets used the same frozen adjustment. The second set also changed the draws.",
        10,
    )
    txt(fig, 0.075, 0.155, "What to check next", 10, TEAL, True)
    txt(
        fig,
        0.075,
        0.126,
        "By supplying the intended caption directly, we can measure how the generator handles\na change of action even when event selection is perfect. See page two.",
        9,
        MUTED,
    )
    save(fig, pdf, 1, total)


def pool(rows, m, f, arm, key):
    vals = [float(r[key]) for r in rows if r["model"] == m and r["family"] == f and r["arm"] == arm]
    assert len(vals) == 2
    return sum(vals) if key in ["above_010", "correct"] else sum(vals) / 2


def context(pdf, total=2):
    fig = sheet(
        2,
        "T52 / T53",
        "How much motion history should we keep?",
        "We supplied the correct instruction and kept the full motion in the decoder.\nThe original generators saw different amounts of prior motion. Each group\npools 128 histories from the replay and the new validation prompts.",
    )
    rows = read("T53-summary.csv")
    groups = [(m, f) for m in ["mamba", "transformer"] for f in ["hand", "walk"]]
    ax = fig.add_axes((0.125, 0.522, 0.78, 0.207))
    for j, (arm, label, color) in enumerate(
        [
            ("base", "4 s", BLUE),
            ("one", "1 s", TEAL),
            ("brief", "0.2 s", "#96733b"),
            ("clear", "Restart", RUST),
        ]
    ):
        v = [pool(rows, m, f, arm, "above_010") for m, f in groups]
        bars = ax.bar([i + 0.19 * (j - 1.5) for i in range(4)], v, 0.18, label=label, color=color)
        ax.bar_label(bars, padding=2, color=color, fontsize=8)
    ax.set_xticks(
        range(4), ["Mamba\nhand", "Mamba\nwalk", "Transformer\nhand", "Transformer\nwalk"]
    )
    ax.set(
        yticks=[0, 32, 64, 96, 128], ylim=(0, 128), ylabel="Above 0.1 in the requested direction"
    )
    style(ax)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.025), frameon=False, fontsize=9)
    txt(fig, 0.075, 0.45, "What changed at a full restart?", 12, INK, True)
    for i, (name, hand, walk) in enumerate(
        [("Model", "Hand onset jerk", "Walking slide")]
        + [
            (
                m.title(),
                *[
                    f"{pool(rows, m, f, 'base', key):.3f} to {pool(rows, m, f, 'clear', key):.3f}"
                    for f, key in [("hand", "onset"), ("walk", "slide")]
                ],
            )
            for m in ["mamba", "transformer"]
        ]
    ):
        y = 0.412 - 0.034 * i
        for j, (x, t) in enumerate(zip([0.075, 0.60, 0.92], [name, hand, walk], strict=True)):
            txt(fig, x, y, t, 10, TEAL if not i else INK, i == 0, "right" if j else "left")
        rule(fig, y - 0.024)
    txt(
        fig,
        0.075,
        0.299,
        "Jerk is measured in cm/frame³ and slide in m/s. Lower values are smoother.",
        9,
        MUTED,
    )
    txt(fig, 0.075, 0.254, "Why this matters", 12, INK, True)
    txt(
        fig,
        0.075,
        0.219,
        "With the same instruction and random draws, a restart produced larger requested\nmovements but increased hand jerk and walking slide. It also discarded the prior\ncaption. The 4 s, 1 s and 0.2 s conditions all retained that caption.",
        10,
    )
    txt(
        fig,
        0.075,
        0.14,
        "The shared tokenizer preserved the direction counts in the 32 human reference clips.\nThe above-threshold count was 31 before and after reconstruction. Clips shorter than\nfour seconds were scored at their available length.",
        9,
        MUTED,
    )
    save(fig, pdf, 2, total)


if __name__ == "__main__":
    with PdfPages(ROOT / "context-only.pdf") as pdf:
        retrieval(pdf)
        context(pdf)
