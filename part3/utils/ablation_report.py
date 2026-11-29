"""Ablation tables/plots + paired few-shot vs 0-shot on the IMDB test set.

Inputs: part3/predictions/ablation/<config>_s<seed>/*.stats.json,
        part3/predictions/final/fewshot/s<seed>/*test*.json, part3/predictions/final/generate/*_test.json.
Writes part3/results/ablation_table.csv and part3/figures/ablations.png.
Run from repo root:  python part3/utils/ablation_report.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from metrics import paired_bootstrap

# ---------------- ablation table ----------------
rows = []
for d in sorted(glob.glob("part3/predictions/ablation/*")):
    name = Path(d).name
    m = re.match(r"(.+)_s(\d+)$", name)
    stats = json.load(open(glob.glob(f"{d}/*.stats.json")[0]))
    preds = json.load(open(glob.glob(f"{d}/*[0-9].json")[0]))
    rows.append({"config": m.group(1), "seed": int(m.group(2)), "acc": stats["accuracy"],
                 "invalid": stats["invalid_first_pass"], "gpu_min": stats["gpu_minutes"],
                 "pos": float(np.mean([v["predicted_label"] == 1 for v in preds.values()]))})
runs = pd.DataFrame(rows)
summ = runs.groupby("config").agg(seeds=("seed", "count"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                  acc_min=("acc", "min"), acc_max=("acc", "max"), invalid=("invalid", "mean"),
                                  pos=("pos", "mean"), gpu_min=("gpu_min", "mean")).reset_index()
Path("part3/results").mkdir(parents=True, exist_ok=True)
summ.to_csv("part3/results/ablation_table.csv", index=False)
print(summ.round(4).to_string(index=False))

# ---------------- paired few-shot vs 0-shot on test ----------------
def load_test(path):
    d = json.load(open(path))
    n = len(d)
    return (np.array([d[str(i)]["label"] for i in range(n)]), np.array([d[str(i)]["predicted_label"] for i in range(n)]))


g0, p0 = load_test("part3/predictions/final/generate/qwen-0.5b-instruct_0-shot_test.json")
print(f"\n0-shot greedy test accuracy {np.mean(g0 == p0):.4f}")
fs_acc = []
for s in (0, 3, 5):
    f = glob.glob(f"part3/predictions/final/fewshot/s{s}/*test.json")[0]
    g, p = load_test(f)
    assert (g == g0).all()
    r = paired_bootstrap(g, p, p0)  # few-shot minus 0-shot
    fs_acc.append(np.mean(g == p))
    print(f"few-shot seed {s}: acc {np.mean(g == p):.4f}, diff vs 0-shot {100 * r['diff']:+.2f} pts "
          f"CI [{100 * r['ci'][0]:+.2f}, {100 * r['ci'][1]:+.2f}]; P(few-shot better by >1pt)={r['p_a']:.2f}, "
          f"P(tie)={r['p_tie']:.2f}, P(0-shot better by >1pt)={r['p_b']:.2f}")
print(f"few-shot mean {np.mean(fs_acc):.4f}, sample std {np.std(fs_acc, ddof=1):.4f}")

# ---------------- figure ----------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
fig.patch.set_facecolor("white")
for ax in axes:
    ax.set_facecolor("white")
    ax.set_ylim(0.84, 0.94)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
greedy = runs[runs.config == "sampling_T0"].acc.mean()
rng = np.random.default_rng(0)


def series(ax, x, ys, color, label=None):
    ys = np.array(ys)
    ax.scatter(x + rng.uniform(-0.05, 0.05, len(ys)), ys, s=26, color=color, alpha=0.55, lw=0, zorder=2)
    ax.errorbar([x], [ys.mean()], yerr=[ys.std(ddof=1)], color=color, lw=2, capsize=4, marker="o", ms=9,
                mec="white", mew=2, zorder=3, label=label)


ax = axes[0]
for j, (order, color, lab) in enumerate([("shuffled", BLUE, "Demos shuffled"), ("grouped", ORANGE, "Demos grouped by class")]):
    for i, k in enumerate((1, 4)):
        series(ax, i + (j - 0.5) * 0.28, runs[runs.config == f"demos_k{k}_{order}"].acc, color, lab if i == 0 else None)
ax.axhline(greedy, color=INK2, lw=1, ls="--")
ax.annotate("0-shot,\ngreedy", xy=(1.9, greedy), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
            fontsize=9, color=INK2)
ax.set_xticks([0, 1], ["1 per class", "4 per class"])
ax.set_xlim(-0.5, 1.95)
ax.set_ylabel("Accuracy (fold 0, 500 reviews)")
ax.set_title("Demo choice and order (5 seeds)", loc="left", fontsize=11)
ax.legend(frameon=False, loc="lower left", fontsize=9.5, labelcolor=INK)

ax = axes[1]
temps = [("T0", 0.0), ("T0.3", 0.3), ("T0.7", 0.7), ("T1.0", 1.0)]
for key, T in temps:
    ys = runs[runs.config == f"sampling_{key}"].acc
    if len(ys) > 1:
        series(ax, T, ys, BLUE)
    else:
        ax.plot(T, ys.iloc[0], "o", ms=9, color=BLUE, mec="white", mew=2, zorder=3)
means = [runs[runs.config == f"sampling_{k}"].acc.mean() for k, _ in temps]
ax.plot([t for _, t in temps], means, color=BLUE, lw=1.5, zorder=1)
ax.set_xticks([t for _, t in temps], ["greedy", "0.3", "0.7", "1.0"])
ax.set_xlabel("Sampling temperature")
ax.set_xlim(-0.12, 1.12)
ax.set_title("Sampling (0-shot, 5 seeds; greedy is one run)", loc="left", fontsize=11)

fig.suptitle("Prompting ablations, qwen-0.5b-instruct, word framing", x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, 0.005, "Dots: single seeds; marker and bar: mean and std over seeds. Run-level noise on 500 reviews is about +-2.5 points; "
         "y-axis starts at 0.84.", fontsize=8.5, color=INK2, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
Path("part3/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("part3/figures/ablations.png", dpi=170, facecolor="white")
print("wrote part3/figures/ablations.png and part3/results/ablation_table.csv")
