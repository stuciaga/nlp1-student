"""Robustness table + figure: prompted LLMs (Qwen 0-shot, Llama-1B wording 0 / 1, LoRA r8 when its runs exist) vs the
30 Part 2 models on IMDB test, Yelp (OOD) and the contrast / neutral stress sets (paired on the same reviews).

Writes part3/results/robustness_table.csv (the table view) and part3/figures/robustness.png.
LLMs: 95% bootstrap CI over reviews. P2 families: mean over their 15 models, band = min-max across those models.
`diff_*` = LLM minus the family-average correctness, paired bootstrap CI (only when the LLM run covers the same reviews
as the P2 files; the LoRA CPU run on a 2,000-review test subsample gets a CI but no paired diff).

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
PRED = Path("part3/predictions")
FAMS = ["embed-and-pool", "lstm"]
N_BOOT = 2000
# system -> (candidate dirs in priority order, filename pattern, display name, colour, linestyle, filled marker)
LLMS = {
    "qwen-0.5b 0-shot": (["final/generate"], "qwen-0.5b-instruct_0-shot_{}.json", "Qwen 0.5B, 0-shot", "#00b894", "-", True),
    "llama-1b w1": (["llama1b_w1/final/generate"], "llama-1b-instruct_0-shot_{}.json", "Llama 1B, wording 1", "#7b4fd1", "-", True),
    "llama-1b w0": (["llama1b/final/generate"], "llama-1b-instruct_0-shot_{}.json", "Llama 1B, wording 0", "#7b4fd1", "--", False),
    "lora r8": (["para_lora/lora_r8/generate"], "qwen-0.5b-instruct-ft-lora_0-shot_{}.json",
                "LoRA r8, as supplied", "#d6336c", "--", False),
    "lora r8fix": (["para_lora/lora_r8fix/generate"], "qwen-0.5b-instruct-ft-lora_0-shot_{}.json",
                   "LoRA r8, fixed", "#d6336c", "-", True),
}
MARK = {"embed-and-pool": "s", "lstm": "^", "qwen-0.5b 0-shot": "o", "llama-1b w1": "D", "llama-1b w0": "D", "lora r8": "X", "lora r8fix": "P"}  # marker shape = identity in greyscale
FAM_STYLE = {"embed-and-pool": ("Embed-and-pool", "#257de0"), "lstm": ("LSTM", "#f47230")}


def llm_correct(sysname, name):
    dirs, pat = LLMS[sysname][0], LLMS[sysname][1]
    for d in dirs:
        f = PRED / d / pat.format(name)
        if f.exists():
            r = json.load(open(f))
            n = len(r)
            return (np.array([r[str(i)]["label"] for i in range(n)]),
                    np.array([r[str(i)]["predicted_label"] for i in range(n)]))
    return None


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
    ref_gold, _ = llm_correct("qwen-0.5b 0-shot", name)
    n_ref = len(ref_gold)
    p2 = p2_correct(csv, ref_gold)
    idx_ref = rng.integers(0, n_ref, size=(N_BOOT, n_ref))
    for sysn in LLMS:
        got = llm_correct(sysn, name)
        if got is None:
            continue
        gold, pred = got
        ok = (gold == pred).astype(float)
        lo, hi = bootstrap_ci(gold, pred, n_boot=N_BOOT)
        rows.append({"dataset": label, "n": len(gold), "system": sysn, "acc": ok.mean(), "lo": lo, "hi": hi,
                     "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan, "diff_vs": ""})
        if len(gold) == n_ref:  # same reviews as the P2 files: paired difference vs each family
            assert (gold == ref_gold).all()
            for fam in FAMS:
                d = ok - p2[fam].mean(axis=0)
                bs = d[idx_ref].mean(axis=1)
                rows.append({"dataset": label, "n": n_ref, "system": f"{sysn} minus {fam}", "acc": np.nan, "lo": np.nan,
                             "hi": np.nan, "diff": d.mean(), "diff_lo": np.quantile(bs, 0.025),
                             "diff_hi": np.quantile(bs, 0.975), "diff_vs": fam})
    for fam in FAMS:
        accs = p2[fam].mean(axis=1)
        rows.append({"dataset": label, "n": n_ref, "system": fam, "acc": accs.mean(), "lo": accs.min(), "hi": accs.max(),
                     "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan, "diff_vs": ""})
tab = pd.DataFrame(rows)
Path("part3/results").mkdir(parents=True, exist_ok=True)
tab.to_csv("part3/results/robustness_table.csv", index=False)
fmt = tab.copy()
for c in ["acc", "lo", "hi", "diff", "diff_lo", "diff_hi"]:
    fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
print(fmt.to_string(index=False))

# ---------------- figure ----------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {f: (nm, c, "-", True) for f, (nm, c) in FAM_STYLE.items()}
STYLE.update({s: (v[2], v[3], v[4], v[5]) for s, v in LLMS.items()})
present = [s for s in list(FAMS) + list(LLMS) if ((tab.system == s) & tab.acc.notna()).any()]
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def pts(system, labels):
    out = []
    for i, lab in enumerate(labels):
        r = tab[(tab.dataset == lab) & (tab.system == system) & tab.acc.notna()]
        if len(r):
            out.append((i, r.iloc[0]))
    return out


def spread(ys, gap):
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.1, 1.5, 1.5]})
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

ax = axes[0]  # panel 1: IMDB test vs Yelp
labs = ["IMDB test", "Yelp (OOD)"]
for j, sysn in enumerate(present):
    nm, col, ls, filled = STYLE[sysn]
    off = (j - (len(present) - 1) / 2) * 0.12
    for x, r in pts(sysn, labs):
        ax.plot([x + off, x + off], [r.lo, r.hi], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(x + off, r.acc, MARK[sysn], ms=8, color=col if filled else "white", mec=col, mew=2, zorder=3)
ax.set_xticks([0, 1], ["IMDB test\n(24,678)", "Yelp, OOD\n(2,000)"])
ax.set_xlim(-0.6, 1.6)
ax.set_title("Domain shift", loc="left", fontsize=11, color=INK)

for ax, kind, title in [(axes[1], "contrast", "Contrast clauses added (k)"), (axes[2], "neutral", "Neutral filler added (k): control")]:
    labs = [f"{kind} k={k}" for k in range(4)]
    ends = []
    for sysn in present:
        nm, col, ls, filled = STYLE[sysn]
        p = pts(sysn, labs)
        if not p:
            continue
        ks = np.array([i for i, _ in p])
        acc = np.array([r.acc for _, r in p])
        ax.fill_between(ks, [r.lo for _, r in p], [r.hi for _, r in p], color=col, alpha=0.12 if len(p) > 1 else 0, lw=0)
        ax.plot(ks, acc, ls, marker=MARK[sysn], color=col, lw=2, ms=7, mec=col, mfc=col if filled else "white", mew=2, zorder=3)
        ends.append((sysn, acc[-1]))
    if kind == "contrast":
        ys = spread([e for _, e in ends], 0.035)
        for (sysn, _), y1 in zip(ends, ys):
            ax.annotate(STYLE[sysn][0], xy=(3.08, y1), color=INK, fontsize=8.5, va="center", annotation_clip=False)
    ax.set_xticks(range(4))
    ax.set_xlim(-0.15, 3.15)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("k = prepended sentences")

fig.suptitle("Part 3: prompted LLMs (and LoRA) vs the Part 2 models under domain shift and a synthetic contrast attack",
             x=0.01, ha="left", fontsize=12.5, color=INK)
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker=MARK[s], ms=8, color=STYLE[s][1], ls=STYLE[s][2], mfc=STYLE[s][1] if STYLE[s][3] else "white",
                  mec=STYLE[s][1], mew=2, lw=2, label=STYLE[s][0]) for s in present]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=len(present), frameon=False,
           fontsize=9.5, labelcolor=INK, handlelength=2.2, columnspacing=1.6)
fig.text(0.01, 0.005,
         "LLM lines/dots: single run, 95% bootstrap CI; Part 2 families: mean of 15 models, band/bar = min-max across those models. "
         "Contrast text is synthetic and dense in sentiment words. Dashed = Llama wording 0 / LoRA as supplied (labels cut off in training).",
         fontsize=8.5, color=INK2, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.04, 0.985, 0.86))
Path("part3/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("part3/figures/robustness.png", dpi=170, facecolor="white")
print("wrote part3/figures/robustness.png and part3/results/robustness_table.csv")
