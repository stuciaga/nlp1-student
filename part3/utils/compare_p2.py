"""Compare the frozen 0-shot LLM with the Part 2 models on the IMDB test set (paired).

Inputs (all local): part3/data/test.pkl, part3/predictions/final/generate/*test.json,
part3/predictions/p2/{predictions_test,features_test}.csv.
Prints: P2 accuracies (sanity), paired bootstrap of LLM vs each of the 30 P2 models
(ROPE 1 point), error overlap, and accuracy by input feature.

Run from repo root:  python part3/utils/compare_p2.py
"""
import json
import pickle

import numpy as np
import pandas as pd

ROPE, N_BOOT = 0.01, 1000
test = pickle.load(open("part3/data/test.pkl", "rb"))
gold = np.array([int(l) for _, l in test])
n = len(gold)

llm_file = "part3/predictions/final/generate/qwen-0.5b-instruct_0-shot_test.json"
d = json.load(open(llm_file))
llm_pred = np.array([d[str(i)]["predicted_label"] for i in range(n)])
assert (np.array([d[str(i)]["label"] for i in range(n)]) == gold).all()
llm_ok = (llm_pred == gold).astype(float)
print(f"LLM (qwen-0.5b, word framing, 0-shot) test accuracy: {llm_ok.mean():.4f} (n={n})")

# --- P2 models: correctness vector per (system, run, fold) ---
pr = pd.read_csv("part3/predictions/p2/predictions_test.csv")
models = {}
for (sys_, run, fold), g in pr.groupby(["system", "run", "fold"]):
    g = g.sort_values("item")
    assert len(g) == n and (g["item"].to_numpy() == np.arange(n)).all()
    assert (g["label"].to_numpy() == gold).all(), "label mismatch: test order differs from test.pkl"
    models[(sys_, run, fold)] = (g["pred"].to_numpy() == gold).astype(float)
print(f"{len(models)} P2 models; systems: {sorted({k[0] for k in models})}")

# --- paired bootstrap, shared resamples across all models ---
rng = np.random.default_rng(0)
idx = rng.integers(0, n, size=(N_BOOT, n))
llm_boot = llm_ok[idx].mean(axis=1)
rows = []
for (sys_, run, fold), ok in models.items():
    diffs = llm_boot - ok[idx].mean(axis=1)
    rows.append({"system": sys_, "run": run, "fold": fold, "p2_acc": ok.mean(), "diff": llm_ok.mean() - ok.mean(),
                 "lo": np.quantile(diffs, 0.025), "hi": np.quantile(diffs, 0.975),
                 "p_llm": (diffs > ROPE).mean(), "p_tie": (np.abs(diffs) <= ROPE).mean(),
                 "p_p2": (diffs < -ROPE).mean()})
res = pd.DataFrame(rows)
print("\n== Paired bootstrap, LLM minus P2 model (accuracy points), ROPE +-1 point ==")
for sys_, g in res.groupby("system"):
    print(f"{sys_}: P2 acc mean {g.p2_acc.mean():.4f} (min {g.p2_acc.min():.4f}, max {g.p2_acc.max():.4f}) over {len(g)} models; "
          f"diff mean {100 * g['diff'].mean():+.2f} pts (range {100 * g['diff'].min():+.2f} to {100 * g['diff'].max():+.2f}); "
          f"CI excludes 0 in {(g.lo > 0).sum()}/{len(g)}; mean P(LLM better by >1pt)={g.p_llm.mean():.2f}, "
          f"P(tie)={g.p_tie.mean():.2f}, P(P2 better by >1pt)={g.p_p2.mean():.2f}")
    for run, gr in g.groupby("run"):
        print(f"   seed-run {run}: acc {gr.p2_acc.mean():.4f}, diff {100 * gr['diff'].mean():+.2f} pts, "
              f"P(tie)={gr.p_tie.mean():.2f}, P(LLM>)={gr.p_llm.mean():.2f}")

# --- error overlap ---
print("\n== Error overlap (per-review wrong-rate of each family = share of its 15 models wrong) ==")
feat = pd.read_csv("part3/predictions/p2/features_test.csv")
assert (feat["label"].to_numpy() == gold).all()
fam_wrong = {}
for sys_ in sorted({k[0] for k in models}):
    fam_wrong[sys_] = 1 - np.mean([ok for k, ok in models.items() if k[0] == sys_], axis=0)
llm_wrong = 1 - llm_ok
for sys_, w in fam_wrong.items():
    maj = w > 0.5
    both = (llm_wrong == 1) & maj
    print(f"{sys_}: corr(LLM wrong, family wrong-rate)={np.corrcoef(llm_wrong, w)[0, 1]:.3f}; "
          f"LLM wrong {int(llm_wrong.sum())}, family-majority wrong {int(maj.sum())}, both {int(both.sum())} "
          f"({100 * both.sum() / llm_wrong.sum():.0f}% of LLM errors are also majority errors); "
          f"only LLM wrong {int(((llm_wrong == 1) & ~maj).sum())}, only family wrong {int(((llm_wrong == 0) & maj).sum())}")

# --- accuracy by feature bucket ---
print("\n== Accuracy by input feature (LLM vs family mean) ==")


def show(name, mask):
    s = f"{name:<26} n={int(mask.sum()):>6}  LLM {llm_ok[mask].mean():.3f}"
    for sys_, w in fam_wrong.items():
        s += f"  {sys_} {1 - w[mask].mean():.3f}"
    print(s)


for col, bins in [("n_tokens", [0, 128, 256, 512, 100000]), ("contrast_words", [-1, 0, 1, 100]),
                  ("negations", [-1, 0, 2, 100]), ("unk_rate", [-1, 0.02, 0.05, 1])]:
    b = pd.cut(feat[col], bins=bins)
    for iv in b.cat.categories:
        show(f"{col} {iv}", (b == iv).to_numpy())
