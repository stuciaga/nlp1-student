"""Paraphrase robustness: accuracy on the originals vs the DIPPER paraphrases (P's set, fold 0, 100 per class),
flip rates and match rate, paired bootstrap of the accuracy change.

Per system and per review i (same order in both files):
  original ok / paraphrase ok -> flip rate = P(correct -> wrong) among originals the system got right,
  repair rate = P(wrong -> correct) among originals it got wrong, match rate = P(same predicted label).
P2 families: only the 3 models per family trained on fold 0 (seeds 0/3/5) count, since the 200 reviews come from fold 0's
validation set and the folds 1-4 models trained on them (their accuracy on the originals is inflated to 0.93-0.96); metrics per model, averaged; bootstrap is on the family-average correctness.
Writes part3/results/paraphrase_table.csv. Run from repo root:  python part3/utils/paraphrase_report.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("part3/predictions")
N_BOOT = 2000
SYSTEMS = {  # name -> (dir, file prefix)
    "qwen 0-shot": ("para_lora/qwen/logits", "qwen-0.5b-instruct_0-shot_{}_logits.json"),
    "llama w0 0-shot": ("para_lora/llama_w0/logits", "llama-1b-instruct_0-shot_{}_logits.json"),
    "llama w1 0-shot": ("para_lora/llama_w1/logits", "llama-1b-instruct_0-shot_{}_logits.json"),
    "lora r8 (as supplied)": ("para_lora/lora_r8/logits", "qwen-0.5b-instruct-ft-lora_0-shot_{}_logits.json"),
    "lora r8 (fixed)": ("para_lora/lora_r8fix/logits", "qwen-0.5b-instruct-ft-lora_0-shot_{}_logits.json"),
}
ORIG, PARA = "originals_for_generation", "paraphrases_for_generation"



def load_llm(sysname, name):
    d, pat = SYSTEMS[sysname]
    r = json.load(open(P / d / pat.format(name)))
    n = len(r)
    return (np.array([r[str(i)]["label"] for i in range(n)]),
            np.array([r[str(i)]["predicted_label"] for i in range(n)]))


def load_p2(fam):
    out = {}
    for key, name in (("o", ORIG), ("p", PARA)):
        df = pd.read_csv(P / "p2" / f"p2_{name}.csv", usecols=["system", "item", "run", "fold", "label", "pred"])
        g = df[(df.system == fam) & (df.fold == 0)]  # only models trained on fold 0 held these reviews out
        arrs = [m.sort_values("item")[["label", "pred"]].to_numpy() for _, m in g.groupby(["run", "fold"])]
        out[key] = np.array(arrs)  # (models, n, 2)
    return out["o"], out["p"]


def stats(gold, po, pp):
    ok_o, ok_p = po == gold, pp == gold
    return {"acc_orig": ok_o.mean(), "acc_para": ok_p.mean(), "flip": (ok_o & ~ok_p).sum() / max(ok_o.sum(), 1),
            "repair": (~ok_o & ok_p).sum() / max((~ok_o).sum(), 1), "match": (po == pp).mean()}


rng = np.random.default_rng(0)
rows = []
for s in SYSTEMS:
    if not (P / SYSTEMS[s][0]).exists():
        continue
    g, po = load_llm(s, ORIG)
    g2, pp = load_llm(s, PARA)
    assert (g == g2).all()
    st = stats(g, po, pp)
    d = (pp == g).astype(float) - (po == g).astype(float)
    boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    rows.append({"system": s, **st, "delta_acc": d.mean(), "lo": np.quantile(boots, .025), "hi": np.quantile(boots, .975), "n": len(g)})
for fam in ("embed-and-pool", "lstm"):
    if not (P / "p2" / f"p2_{PARA}.csv").exists():
        continue
    o, p = load_p2(fam)
    sts = [stats(m[:, 0], m[:, 1], q[:, 1]) for m, q in zip(o, p)]
    gold = o[0][:, 0]
    d = (p[:, :, 1] == gold).mean(0) - (o[:, :, 1] == gold).mean(0)  # family-average correctness change per review
    boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    rows.append({"system": f"{fam} (mean of {len(sts)})", **{k: float(np.mean([x[k] for x in sts])) for k in sts[0]},
                 "delta_acc": d.mean(), "lo": np.quantile(boots, .025), "hi": np.quantile(boots, .975), "n": len(gold)})

df = pd.DataFrame(rows)
Path("part3/results").mkdir(exist_ok=True)
df.to_csv("part3/results/paraphrase_table.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
