"""Paired bootstrap of Llama-1B (word framing, wording 0 and 1, 0-shot) and LoRA r8 (generate runs) against Qwen-0.5B and the
30 Part 2 models, on IMDB test, Yelp and the contrast / neutral k=3 sets (same reviews, ROPE +-1 point).
P2 families: mean correctness over their 15 models (as in robustness_report.py), plus the per-model range on test.
Run from repo root:  python part3/utils/compare_llama.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("part3/predictions")
N_BOOT, ROPE = 2000, 0.01
SETS = [("IMDB test", "test", "predictions_test.csv"), ("Yelp", "yelp", "p2_yelp.csv"),
        ("contrast k=3", "stress_contrast_k3", "p2_stress_contrast_k3.csv"),
        ("neutral k=3", "stress_neutral_k3", "p2_stress_neutral_k3.csv")]
SYSTEMS = {"qwen": (P / "final/generate", "qwen-0.5b-instruct_0-shot_{}.json"),
           "llama-w0": (P / "llama1b/final/generate", "llama-1b-instruct_0-shot_{}.json"),
           "llama-w1": (P / "llama1b_w1/final/generate", "llama-1b-instruct_0-shot_{}.json"),
           "lora-r8": (P / "para_lora/lora_r8/generate", "qwen-0.5b-instruct-ft-lora_0-shot_{}.json"),
           "lora-fix": (P / "para_lora/lora_r8fix/generate", "qwen-0.5b-instruct-ft-lora_0-shot_{}.json")}


def load(sysname, name):
    d = json.load(open(SYSTEMS[sysname][0] / SYSTEMS[sysname][1].format(name)))
    n = len(d)
    return (np.array([d[str(i)]["label"] for i in range(n)]),
            np.array([d[str(i)]["predicted_label"] for i in range(n)]))


def p2_ok(csv, gold):
    df = pd.read_csv(P / "p2" / csv, usecols=["system", "item", "run", "fold", "label", "correct"])
    out = {}
    for fam in ("embed-and-pool", "lstm"):
        arrs = []
        for _, m in df[df.system == fam].groupby(["run", "fold"]):
            m = m.sort_values("item")
            assert (m["label"].to_numpy() == gold).all()
            arrs.append(m["correct"].to_numpy().astype(float))
        out[fam] = np.array(arrs)
    return out


def paired(a, b, idx):
    d = a[idx].mean(1) - b[idx].mean(1)
    return 100 * (a.mean() - b.mean()), 100 * np.quantile(d, .025), 100 * np.quantile(d, .975), \
        (d > ROPE).mean(), (abs(d) <= ROPE).mean(), (d < -ROPE).mean()


rng = np.random.default_rng(0)
print(f"{'set':<14}{'A':<10}{'vs B':<16}{'diff pts':>9}{'95% CI':>20}{'P(A>1)':>8}{'P(tie)':>8}{'P(B>1)':>8}")
for label, name, csv in SETS:
    gold, _ = load("qwen", name)
    n = len(gold)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    ok = {}
    for s in SYSTEMS:
        g, p = load(s, name)
        assert (g == gold).all()
        ok[s] = (p == gold).astype(float)
    fam = p2_ok(csv, gold)
    pairs = [("llama-w1", "qwen"), ("llama-w0", "qwen"), ("llama-w1", "llama-w0")]
    pairs += [("llama-w1", f) for f in fam] + [("llama-w0", f) for f in fam]
    pairs += [("lora-r8", "qwen"), ("lora-r8", "llama-w1")] + [("lora-r8", f) for f in fam]
    pairs += [("lora-fix", "lora-r8"), ("lora-fix", "qwen"), ("lora-fix", "llama-w1")] + [("lora-fix", f) for f in fam]
    for a, b in pairs:
        bv = ok[b] if b in ok else fam[b].mean(0)  # family-average correctness (paired, per review)
        r = paired(ok[a], bv, idx)
        print(f"{label:<14}{a:<10}{b:<16}{r[0]:>+9.2f}{f'[{r[1]:+.2f}, {r[2]:+.2f}]':>20}{r[3]:>8.2f}{r[4]:>8.2f}{r[5]:>8.2f}")
    print()

# Per-model view on test: Llama w1 vs each of the 15 LSTM models
gold, _ = load("qwen", "test")
n = len(gold)
idx = rng.integers(0, n, size=(N_BOOT, n))
w1 = (load("llama-w1", "test")[1] == gold).astype(float)  # per-model view below is for Llama w1
for fam, arrs in p2_ok("predictions_test.csv", gold).items():
    res = [paired(w1, a, idx) for a in arrs]
    diffs = [r[0] for r in res]
    print(f"test, Llama w1 minus each {fam} model: diff {np.mean(diffs):+.2f} pts (range {min(diffs):+.2f} to {max(diffs):+.2f}); "
          f"CI excludes 0 in {sum(r[1] > 0 or r[2] < 0 for r in res)}/{len(res)}; "
          f"mean P(A>1)={np.mean([r[3] for r in res]):.2f}, P(tie)={np.mean([r[4] for r in res]):.2f}, P(B>1)={np.mean([r[5] for r in res]):.2f}")
