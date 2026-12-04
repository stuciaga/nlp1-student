"""Five-fold LoRA (fixed) vs Qwen 0-shot on each fold's validation set (same reviews), paired bootstrap per fold.
LoRA: logit-scored runs in part3/predictions/lora_fix_folds/f<k>/; Qwen: generate runs in part3/predictions/final/generate.
Run from repo root:  python part3/utils/lora_folds_report.py
"""
import json
from pathlib import Path

import numpy as np

P = Path("part3/predictions")
rng = np.random.default_rng(0)
rows = []
for k in range(5):
    lf = P / f"lora_fix_folds/f{k}/qwen-0.5b-instruct-ft-lora_0-shot_{k}_logits.json"
    qf = P / f"final/generate/qwen-0.5b-instruct_0-shot_{k}.json"
    if not (lf.exists() and qf.exists()):
        print(f"fold {k}: missing", lf.exists(), qf.exists())
        continue
    L, Q = json.load(open(lf)), json.load(open(qf))
    n = len(L)
    gold = np.array([L[str(i)]["label"] for i in range(n)])
    assert (gold == np.array([Q[str(i)]["label"] for i in range(n)])).all()
    lok = (np.array([L[str(i)]["predicted_label"] for i in range(n)]) == gold).astype(float)
    qok = (np.array([Q[str(i)]["predicted_label"] for i in range(n)]) == gold).astype(float)
    d = lok - qok
    bs = d[rng.integers(0, n, size=(2000, n))].mean(1)
    rows.append((k, n, lok.mean(), qok.mean(), 100 * d.mean(), 100 * np.quantile(bs, .025), 100 * np.quantile(bs, .975)))
    print(f"fold {k}: n={n} LoRA fixed {lok.mean():.4f}  Qwen 0-shot {qok.mean():.4f}  diff {100*d.mean():+.2f} pts [{100*np.quantile(bs,.025):+.2f}, {100*np.quantile(bs,.975):+.2f}]")
if rows:
    a = np.array([r[2] for r in rows]); b = np.array([r[3] for r in rows])
    print(f"mean over {len(rows)} folds: LoRA fixed {a.mean():.4f} +- {a.std(ddof=1) if len(a) > 1 else float('nan'):.4f}, "
          f"Qwen 0-shot {b.mean():.4f} +- {b.std(ddof=1) if len(b) > 1 else float('nan'):.4f}, diff {100*(a-b).mean():+.2f} pts")
