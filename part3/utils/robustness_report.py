"""Robustness table + figure: Qwen 0-shot vs the 30 Part 2 models on IMDB test, Yelp (OOD) and
the contrast / neutral stress sets (paired on the same reviews).

Writes part3/results/robustness_table.csv (the table view) and part3/figures/robustness.png.
Qwen: 95% bootstrap CI over reviews. P2 families: mean over their 15 models, band = min-max
across those models. `diff_*` = Qwen minus the family-average correctness, paired bootstrap CI.

Run from repo root:  python part3/utils/robustness_report.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from metrics import bootstrap_ci

P2 = Path("part3/predictions/p2")
LLM = Path("part3/predictions/final/generate")
PREFIX = "qwen-0.5b-instruct_0-shot_"
FAMS = ["embed-and-pool", "lstm"]
N_BOOT = 2000


def llm_correct(name):
    d = json.load(open(LLM / f"{PREFIX}{name}.json"))
    n = len(d)
    gold = np.array([d[str(i)]["label"] for i in range(n)])
    pred = np.array([d[str(i)]["predicted_label"] for i in range(n)])
    return gold, pred


def p2_correct(csv, ref_gold):
    df = pd.read_csv(csv, usecols=["system", "item", "run", "fold", "label", "correct"])
    out = {}
    for fam in FAMS:
        g = df[df.system == fam]
        arrs = []
        for _, m in g.groupby(["run", "fold"]):
            m = m.sort_values("item")
            assert (m["label"].to_numpy() == ref_gold).all(), f"label mismatch in {csv}"
            arrs.append(m["correct"].to_numpy().astype(float))
        out[fam] = np.array(arrs)  # (15, n)
    return out


datasets = [("IMDB test", "test", P2 / "predictions_test.csv"), ("Yelp (OOD)", "yelp", P2 / "p2_yelp.csv")]
datasets += [(f"contrast k={k}", f"stress_contrast_k{k}", P2 / f"p2_stress_contrast_k{k}.csv") for k in range(4)]
datasets += [(f"neutral k={k}", f"stress_neutral_k{k}", P2 / f"p2_stress_neutral_k{k}.csv") for k in range(4)]

rng = np.random.default_rng(0)
rows = []
for label, name, csv in datasets:
    gold, pred = llm_correct(name)
    ok = (gold == pred).astype(float)
    n = len(gold)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    lo, hi = bootstrap_ci(gold, pred, n_boot=N_BOOT)
    rows.append({"dataset": label, "n": n, "system": "qwen-0.5b 0-shot", "acc": ok.mean(), "lo": lo, "hi": hi,
                 "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan})
    p2 = p2_correct(csv, gold)
    for fam in FAMS:
        accs = p2[fam].mean(axis=1)
        fam_ok = p2[fam].mean(axis=0)
        d = ok - fam_ok
        bs = d[idx].mean(axis=1)
        rows.append({"dataset": label, "n": n, "system": fam, "acc": accs.mean(), "lo": accs.min(), "hi": accs.max(),
                     "diff": d.mean(), "diff_lo": np.quantile(bs, 0.025), "diff_hi": np.quantile(bs, 0.975)})
tab = pd.DataFrame(rows)
Path("part3/results").mkdir(parents=True, exist_ok=True)
tab.to_csv("part3/results/robustness_table.csv", index=False)
fmt = tab.copy()
for c in ["acc", "lo", "hi", "diff", "diff_lo", "diff_hi"]:
    fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
print(fmt.to_string(index=False))

# ---------------- figure ----------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"embed-and-pool": "#257de0", "lstm": "#f47230", "qwen-0.5b 0-shot": "#00b894"}  # categorical slots 1-3
NAME = {"embed-and-pool": "Embed-and-pool", "lstm": "LSTM", "qwen-0.5b 0-shot": "Qwen 0.5B, 0-shot"}
ORDER = ["embed-and-pool", "lstm", "qwen-0.5b 0-shot"]
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def get(label, system):
    return tab[(tab.dataset == label) & (tab.system == system)].iloc[0]


def spread(ys, gap):
    """Nudge label y positions apart (sorted by value) so direct labels do not collide."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.5, 1.5]})
fig.patch.set_facecolor("white")
for ax in axes:
    ax.set_facecolor("white")
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
axes[0].set_ylabel("Accuracy (dotted line = chance)")

# panel 1: IMDB test vs Yelp (dots, range bars)
ax = axes[0]
xs = {"IMDB test": 0, "Yelp (OOD)": 1}
for i, sysn in enumerate(ORDER):
    off = (i - 1) * 0.16
    for ds, x in xs.items():
        r = get(ds, sysn)
        ax.plot([x + off, x + off], [r.lo, r.hi], color=COL[sysn], lw=2, solid_capstyle="round", zorder=2)
        ax.plot(x + off, r.acc, "o", ms=9, color=COL[sysn], mec="white", mew=2, zorder=3)
ax.set_xticks([0, 1], ["IMDB test\n(24,678)", "Yelp, OOD\n(2,000)"])
ax.set_xlim(-0.5, 1.5)
ax.set_title("Domain shift", loc="left", fontsize=11, color=INK)

# panels 2-3: severity lines
for ax, kind, title in [(axes[1], "contrast", "Contrast clauses added (k)"), (axes[2], "neutral", "Neutral filler added (k): control")]:
    ks = np.arange(4)
    ends = []
    for sysn in ORDER:
        rs = [get(f"{kind} k={k}", sysn) for k in ks]
        acc = np.array([r.acc for r in rs])
        ax.fill_between(ks, [r.lo for r in rs], [r.hi for r in rs], color=COL[sysn], alpha=0.16, lw=0)
        ax.plot(ks, acc, "-o", color=COL[sysn], lw=2, ms=8, mec="white", mew=2, zorder=3)
        ends.append(acc[-1])
    if kind == "contrast":  # direct labels only where the lines are well separated; the legend covers the rest
        ys = spread(ends, 0.04)
        for sysn, y1 in zip(ORDER, ys):
            ax.annotate(NAME[sysn], xy=(3.08, y1), color=INK, fontsize=9.5, va="center", annotation_clip=False)
    ax.set_xticks(ks)
    ax.set_xlim(-0.15, 3.15)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("k = prepended sentences")

fig.suptitle("Part 3: a 0-shot 0.5B LLM vs the Part 2 models under domain shift and a synthetic contrast attack",
             x=0.01, ha="left", fontsize=12.5, color=INK)
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker="o", ms=9, color=COL[s], mec="white", mew=2, lw=2, label=NAME[s]) for s in ORDER]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.915), ncol=3, frameon=False,
           fontsize=10, labelcolor=INK, handlelength=1.6, columnspacing=2.2)
fig.text(0.01, 0.005,
         "Lines/dots: Qwen = single run, 95% bootstrap CI; P2 families = mean of 15 models, band/bar = min-max across those models. "
         "Contrast text is synthetic and dense in sentiment words.", fontsize=8.5, color=INK2, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.04, 0.985, 0.86))
Path("part3/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("part3/figures/robustness.png", dpi=170, facecolor="white")
print("wrote part3/figures/robustness.png and part3/results/robustness_table.csv")
