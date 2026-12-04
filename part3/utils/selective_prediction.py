"""Selective prediction with the label-token log-odds as confidence (Q5 idea: abstain on low confidence).

confidence = |log P(positive) - log P(negative)| from the logit-scored runs. Abstain on the least confident
reviews; report accuracy on the answered ones at several coverages, and the mean confidence per dataset
(under shift the confidence should drop, otherwise abstaining cannot help).
Writes part3/results/selective_table.csv and part3/figures/risk_coverage.png.
Run from repo root:  python part3/utils/selective_prediction.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("part3/predictions")
SYSTEMS = {"Qwen-0.5B w0": (P / "final/logits", "qwen-0.5b-instruct_0-shot_{}_logits.json"),
           "Llama-1B w0": (P / "llama1b/final/logits", "llama-1b-instruct_0-shot_{}_logits.json"),
           "Llama-1B w1": (P / "llama1b_w1/final/logits", "llama-1b-instruct_0-shot_{}_logits.json"),
           "LoRA r8 as supplied": (P / "para_lora/lora_r8/logits", "qwen-0.5b-instruct-ft-lora_0-shot_{}_logits.json"),
           "LoRA r8 fixed": (P / "para_lora/lora_r8fix/logits", "qwen-0.5b-instruct-ft-lora_0-shot_{}_logits.json")}
DATASETS = [("IMDB test", "test"), ("Yelp", "yelp"), ("contrast k=3", "stress_contrast_k3")]
COVS = [1.0, 0.9, 0.8, 0.7, 0.5]


def load(sysname, name):
    d, pat = SYSTEMS[sysname]
    f = d / pat.format(name)
    if not f.exists():
        return None
    r = json.load(open(f))
    lo = np.array([r[str(i)]["log_odds"] for i in range(len(r))])
    gold = np.array([r[str(i)]["label"] for i in range(len(r))])
    return lo, gold


def curve(lo, gold):
    order = np.argsort(-np.abs(lo))  # most confident first
    ok = ((lo > 0).astype(int) == gold)[order]
    cov = np.arange(1, len(ok) + 1) / len(ok)
    return cov, np.cumsum(ok) / np.arange(1, len(ok) + 1)


rows, curves = [], {}
for s in SYSTEMS:
    for label, name in DATASETS:
        got = load(s, name)
        if got is None:
            continue
        lo, gold = got
        cov, acc = curve(lo, gold)
        curves[(s, label)] = (cov, acc)
        row = {"system": s, "dataset": label, "n": len(lo), "mean_confidence": float(np.abs(lo).mean())}
        for c in COVS:
            row[f"acc@{int(c * 100)}%"] = float(acc[int(round(c * len(lo))) - 1])
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv("part3/results/selective_table.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))

fig, axes = plt.subplots(1, len(DATASETS), figsize=(11, 3.4), sharey=False)
colors = {"Qwen-0.5B w0": "#2a6fdb", "Llama-1B w0": "#e07b00", "Llama-1B w1": "#0f9e8e", "LoRA r8 as supplied": "#7a4cc2", "LoRA r8 fixed": "#c2255c"}
styles = {"Qwen-0.5B w0": "-", "Llama-1B w0": ":", "Llama-1B w1": "--", "LoRA r8 as supplied": "-.", "LoRA r8 fixed": (0, (5, 1, 1, 1))}  # line style = identity in greyscale
for ax, (label, _) in zip(axes, DATASETS):
    for s in SYSTEMS:
        if (s, label) in curves:
            cov, acc = curves[(s, label)]
            keep = cov >= 0.01  # the first few most-confident reviews are too few to read
            ax.plot(cov[keep], acc[keep], ls=styles[s], label=s, color=colors[s], lw=2)
    ax.set_title(label)
    ax.set_xlabel("coverage (share answered)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("accuracy on answered (coverage from 1%)")
axes[0].legend(fontsize=8)
plt.tight_layout()
Path("part3/figures").mkdir(exist_ok=True)
plt.savefig("part3/figures/risk_coverage.png", dpi=150)
