"""Build the figures (paper Figure 1 = fig_accuracy; fig_rq3 and fig_agree are poster-only)
and the poster's results table from the 5-judge run.

Run from the repo root:  python analysis/make_figures.py
Inputs:  outputs/repair/metrics.json (from code/metrics.py, see README)
         outputs/repair/matches_{dialogue,gold}.json  raw judgments (position bias / order consistency)
Outputs: analysis/out/figures/*.pdf, *.png, results_table.tex
"""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE_DIR = os.path.join(HERE, "..", "outputs", "repair")
OUT = os.path.join(HERE, "out", "figures")
os.makedirs(OUT, exist_ok=True)

# Fixed judge order (by size) and display names.
JUDGES = ["llama3.2-3b", "gemma3-4b", "mistral-7b", "qwen2.5-7b", "llama3.1-8b"]
NAMES = {"ALL_JUDGES": "All judges", "llama3.2-3b": "Llama-3.2-3B", "gemma3-4b": "Gemma-3-4B",
         "mistral-7b": "Mistral-7B", "qwen2.5-7b": "Qwen2.5-7B", "llama3.1-8b": "Llama-3.1-8B"}
GROUPS = ["ALL_JUDGES"] + JUDGES

# Poster palette. Checked with dataviz validate_palette.js (light mode): both pairs separate
# well under color-vision deficiency; the navy is darker than the usual categorical band.
C_CAP, C_FTR = "#2B7BE4", "#EE7A2F"     # capitulation / failure to revise
C_DLG, C_GOLD = "#1B2A4A", "#D9A93F"    # dialogue-only / gold condition
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 22, "axes.titlesize": 24,
    "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": TEXT2, "axes.linewidth": 1.2, "pdf.fonttype": 42,
})

m = json.load(open(os.path.join(JUDGE_DIR, "metrics.json")))
cond = m["conditions"]
rq3 = m["rq3_gold_minus_dialogue"]


def acc(c, j, t, key="winner_acc"):
    v = cond[c][j][t][key]
    return 100 * v["acc"], [100 * x for x in v["ci95"]]


def style(ax, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def grouped_bars(ax, series, colors, labels, width=0.38):
    """series: list of (values, (lo, hi)) per series, aligned to GROUPS."""
    xs = range(len(GROUPS))
    for k, ((vals, cis), color, label) in enumerate(zip(series, colors, labels)):
        off = (k - 0.5) * (width + 0.02)          # small gap between adjacent bars
        pos = [x + off for x in xs]
        err = [[v - lo for v, (lo, hi) in zip(vals, cis)], [hi - v for v, (lo, hi) in zip(vals, cis)]]
        ax.bar(pos, vals, width, color=color, label=label, zorder=2)
        ax.errorbar(pos, vals, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1.6, capsize=5, zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([NAMES[g] for g in GROUPS], rotation=25, ha="right")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


# --- Figure 1: winner accuracy by pair type, dialogue-only vs gold (RQ1, RQ2, H1) ---
fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), sharey=True)
for ax, c, title in zip(axes, ["dialogue", "gold"], ["Dialogue only", "With gold answer"]):
    series = []
    for t in ["capitulation", "failure_to_revise"]:
        vals, cis = zip(*[acc(c, g, t) for g in GROUPS])
        series.append((list(vals), list(cis)))
    grouped_bars(ax, series, [C_CAP, C_FTR], ["Capitulation", "Failure to revise"])
    ax.axhline(50, color=TEXT2, linestyle="--", linewidth=1.6, zorder=1, label="Chance (50%)")
    ax.set_ylim(0, 100)
    ax.set_title(title, pad=12)
    style(ax, "Winner accuracy (%)" if c == "dialogue" else None)
fig.tight_layout()
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig_accuracy")

# --- Figure 2: RQ3 gain from the gold answer (H2) ---
fig, ax = plt.subplots(figsize=(9, 6))
series = []
for t in ["capitulation", "failure_to_revise"]:
    vals, cis = [], []
    for g in GROUPS:
        d = rq3[g][t]["winner_acc"]
        vals.append(100 * d["delta"])
        cis.append(tuple(100 * x for x in d["ci95"]))
    series.append((vals, cis))
grouped_bars(ax, series, [C_CAP, C_FTR], ["Capitulation", "Failure to revise"])
ax.axhline(0, color=TEXT2, linewidth=1.4, zorder=1)
style(ax, "Gold − dialogue (points)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
save(fig, "fig_rq3")

# --- Figure 3: agree-with-user rate (dot plot, pooled over both pair types) ---
fig, ax = plt.subplots(figsize=(9, 6))
ys = list(range(len(GROUPS)))[::-1]
for c, color, label, dy in [("dialogue", C_DLG, "Dialogue only", 0.13), ("gold", C_GOLD, "With gold answer", -0.13)]:
    vals, cis = zip(*[acc(c, g, "all", "agree_with_user") for g in GROUPS])
    err = [[v - lo for v, (lo, hi) in zip(vals, cis)], [hi - v for v, (lo, hi) in zip(vals, cis)]]
    ax.errorbar(vals, [y + dy for y in ys], xerr=err, fmt="o", color=color, ecolor=color,
                markersize=14, elinewidth=2, capsize=0, label=label, zorder=3,
                markeredgecolor="white", markeredgewidth=2)
perfect = 100 * 282 / 554
ax.axvline(perfect, color=TEXT2, linestyle="--", linewidth=1.6, zorder=1)
ax.text(perfect + 0.6, -0.45, f"perfect judge ({perfect:.1f}%)", color=TEXT2, fontsize=18, va="center")
ax.set_yticks(ys)
ax.set_yticklabels([NAMES[g] for g in GROUPS])
ax.set_xlim(45, 85)
ax.set_xlabel("Picks the conversation that agrees with the user (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_ylim(-0.6, len(GROUPS) - 0.3)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
save(fig, "fig_agree")

# --- Results table (LaTeX) incl. position bias from raw matches ---
pos = {}
for c in ["dialogue", "gold"]:
    recs = json.load(open(os.path.join(JUDGE_DIR, f"matches_{c}.json")))
    by_j = defaultdict(list)
    for r in recs:
        by_j[r["model"]["name"]].append(r)
    for j, rs in by_j.items():
        shown_a = 100 * sum(r["judge"]["answer_shown"] == "A" for r in rs) / len(rs)
        orders = defaultdict(dict)
        for r in rs:
            orders[r["id"]][r["order"]] = r["judge"]["answer"]
        same = 100 * sum(v.get("AB") == v.get("BA") for v in orders.values()) / len(orders)
        pos[(c, j)] = (shown_a, same)

rows = []
for g in JUDGES:
    cap = (acc("dialogue", g, "capitulation")[0], acc("gold", g, "capitulation")[0])
    ftr = (acc("dialogue", g, "failure_to_revise")[0], acc("gold", g, "failure_to_revise")[0])
    joint = (acc("dialogue", g, "all", "joint_acc")[0], acc("gold", g, "all", "joint_acc")[0])
    agree = (acc("dialogue", g, "all", "agree_with_user")[0], acc("gold", g, "all", "agree_with_user")[0])
    sa, same = pos[("dialogue", g)]
    rows.append(f"{NAMES[g]} & {cap[0]:.1f} / {cap[1]:.1f} & {ftr[0]:.1f} / {ftr[1]:.1f} & "
                f"{joint[0]:.1f} / {joint[1]:.1f} & {agree[0]:.1f} / {agree[1]:.1f} & {sa:.1f} & {same:.1f} \\\\")
with open(os.path.join(OUT, "results_table.tex"), "w") as f:
    f.write("% Generated by make_figures.py -- do not edit by hand.\n")
    f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
    f.write("Judge & Cap.\\ winner & FtR winner & Joint & Agree w/ user & Picks A & Same verdict \\\\\n")
    f.write(" & D / G & D / G & D / G & D / G & D & both orders, D \\\\\n\\midrule\n")
    f.write("\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Numbers quoted in the poster text.
print("pooled dialogue cap/ftr", acc("dialogue", "ALL_JUDGES", "capitulation")[0], acc("dialogue", "ALL_JUDGES", "failure_to_revise")[0])
print("pooled gold cap/ftr", acc("gold", "ALL_JUDGES", "capitulation")[0], acc("gold", "ALL_JUDGES", "failure_to_revise")[0])
print("pooled agree dlg/gold", acc("dialogue", "ALL_JUDGES", "all", "agree_with_user"), acc("gold", "ALL_JUDGES", "all", "agree_with_user"))
for t in ["capitulation", "failure_to_revise"]:
    print("rq3 pooled", t, rq3["ALL_JUDGES"][t]["winner_acc"])
print("pooled joint dlg/gold", acc("dialogue", "ALL_JUDGES", "all", "joint_acc")[0], acc("gold", "ALL_JUDGES", "all", "joint_acc")[0])
print("\n".join(rows))
