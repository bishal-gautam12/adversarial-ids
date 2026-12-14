"""Draw the cross-dataset figures from results/cross_dataset/comparison.json.

    python experiments/compare_datasets.py      # writes comparison.json
    python scripts/plot_cross_dataset.py        # draws the figures

Plots only numbers recorded in comparison.json (which names the source of each).
Colour always means the dataset: blue CICIDS2017, orange UNSW-NB15. In the
before/after panels an open circle is the original model and a filled circle
the changed one (retrained without the shortcut features, or adversarially
trained). Values are printed beside the marks, so the figures also work in
greyscale print.

Writes results/cross_dataset/figures/
  cross_undefended.png         white-box PGD on the MLP by budget; random-search
                               oracle on every model at k = 1.5
  cross_shortcut_defence.png   random search at k = 1.5 before/after dropping the
                               shortcut features, and before/after adversarial
                               training of the trees
"""
import _bootstrap  # noqa: F401
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SRC = "results/cross_dataset/comparison.json"
OUT = "results/cross_dataset/figures"
DS = ("cicids2017", "unsw_nb15")
NAME = {"cicids2017": "CICIDS2017", "unsw_nb15": "UNSW-NB15"}
COLOR = {"cicids2017": "#257de0", "unsw_nb15": "#f47230"}   # validated pair (dataviz palette slots 1-2)
TEXT, TEXT2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
MODEL = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "SVM": "SVM", "MLP": "MLP"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
    "font.size": 8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def pct(x):
    return f"{100 * x:.1f}%"


def frame(ax, xmax=100):
    ax.set_xlim(-2.5, xmax)             # room for a whole dot at 0%
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))


def dot(ax, x, y, ds, filled=True, size=5.2):
    ax.plot([x], [y], "o", ms=size, mfc=COLOR[ds] if filled else SURFACE, mec=COLOR[ds],
            mew=1.6, zorder=4)


def legend(fig, with_states=None):
    h = [Line2D([], [], color=COLOR[d], marker="o", ms=5, lw=2, label=NAME[d]) for d in DS]
    if with_states:
        h += [Line2D([], [], color=TEXT2, marker="o", ms=5, mfc=SURFACE, lw=0, label=with_states[0]),
              Line2D([], [], color=TEXT2, marker="o", ms=5, lw=0, label=with_states[1])]
    fig.legend(handles=h, loc="upper left", ncol=len(h), frameon=False, fontsize=8,
               bbox_to_anchor=(0.01, 1.0), handlelength=1.8, columnspacing=1.6,
               labelcolor=TEXT)


def fig_undefended(c):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.075, right=0.955, top=0.80, bottom=0.17, wspace=0.42)

    # (a) consistent PGD on the MLP, by budget
    ks = [1.5, 2.0, 5.0, 20.0]
    for ds in DS:
        rows = {r["k"]: r[ds] for r in c["whitebox_mlp"] if r["attack"] == "PGD" and r["k"] in ks}
        ys = [100 * rows[k]["asr"] for k in ks]
        a.plot(ks, ys, color=COLOR[ds], lw=2, solid_capstyle="round", solid_joinstyle="round",
               zorder=3)
        a.plot(ks, ys, "o", ms=5.5, color=COLOR[ds], mec=SURFACE, mew=1.5, zorder=4)
        a.annotate(pct(rows[20.0]["asr"]), (20.0, ys[-1]), xytext=(5, 4 if ys[-1] < 5 else 0),
                   textcoords="offset points", va="center", fontsize=7.5, color=TEXT)
    a.set_xscale("log")
    a.set_xticks(ks, ["1.5", "2", "5", "20"])
    a.minorticks_off()
    a.set_xlim(1.35, 34)
    a.set_ylim(0, 100)
    a.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    a.tick_params(axis="y", colors=TEXT2, labelsize=7.5)
    a.grid(axis="y", color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    a.set_xlabel("Budget k")
    a.set_title("(a) White-box PGD on the MLP")

    # (b) random-search oracle at k = 1.5, every model
    models = ["MLP", "SVM", "XGBoost", "RandomForest"]
    oracle = {r["model"]: r for r in c["query_vs_oracle"] if r["attack"] == "random-search oracle"}
    for i, m in enumerate(models):
        for j, ds in enumerate(DS):
            r = oracle[m][ds]
            y = i + (0.17 if j == 0 else -0.17)
            lo, hi = (100 * v for v in r["ci95"])
            b.plot([lo, hi], [y, y], color=COLOR[ds], lw=1.2, solid_capstyle="round", zorder=3)
            dot(b, 100 * r["asr"], y, ds)
            b.annotate(pct(r["asr"]), (hi, y), xytext=(4, 0), textcoords="offset points",
                       va="center", fontsize=7.5, color=TEXT)
    b.set_yticks(range(len(models)), [MODEL[m] for m in models])
    b.set_ylim(-0.6, len(models) - 0.4)
    frame(b)
    b.set_xlabel("Valid evasions, % of flows detected (95% interval)")
    b.set_title("(b) Random-search oracle, k = 1.5")
    a.set_ylabel("Valid evasions")
    legend(fig)
    return fig


def dumbbells(ax, rows, title, xlabel):
    """rows: list of (label, dataset, before, after); drawn top to bottom."""
    n = len(rows)
    for i, (label, ds, before, after) in enumerate(rows):
        y = n - 1 - i
        x0, x1 = 100 * before, 100 * after
        ax.plot([x0, x1], [y, y], color=COLOR[ds], lw=2, solid_capstyle="round", zorder=3)
        dot(ax, x0, y, ds, filled=False)
        dot(ax, x1, y, ds, filled=True)
        ax.annotate(f"{pct(before)} → {pct(after)}", (1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=TEXT)
    ax.set_yticks(range(n), [r[0] for r in reversed(rows)])
    ax.set_ylim(-0.7, n - 0.3)
    frame(ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)


def fig_shortcut_defence(c):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.3, 4.3), gridspec_kw={"height_ratios": [6, 4]})
    fig.subplots_adjust(left=0.285, right=0.81, top=0.88, bottom=0.1, hspace=0.62)

    abl = [r for r in c["shortcut_ablation"]["rows"]
           if r.get("attack") == "random" and r["k"] == 1.5]
    rows = []
    for m in ("RandomForest", "XGBoost", "MLP"):
        r = next(x for x in abl if x["model"] == m)
        for ds in DS:
            rows.append((f"{MODEL[m]} · {NAME[ds]}", ds, r[ds]["original"]["asr"],
                         r[ds]["ablated"]["asr"]))
    dumbbells(a, rows, "(a) Retrained without the shortcut features",
              "Random-search evasion at k = 1.5")

    rows = []
    for m in ("RandomForest", "XGBoost"):
        r = next(x for x in c["tree_defence"]["rows"] if x["model"] == m and x["k"] == 1.5)
        for ds in DS:
            rows.append((f"{MODEL[m]} · {NAME[ds]}", ds, r[ds]["original"]["asr"],
                         r[ds]["hardened"]["asr"]))
    dumbbells(b, rows, "(b) Adversarial training of the trees",
              "Random-search evasion at k = 1.5")
    legend(fig, with_states=("original model", "retrained / hardened"))
    return fig


def main():
    with open(SRC, encoding="utf-8") as f:
        c = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("cross_undefended.png", fig_undefended),
                     ("cross_shortcut_defence.png", fig_shortcut_defence)):
        fig = fn(c)
        path = os.path.join(OUT, name)
        fig.savefig(path, dpi=250)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
