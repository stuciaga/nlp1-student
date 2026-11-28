"""Local analysis of part3/predictions/final (no GPU): truncation effect, per-class accuracy
under contrast, paired bootstrap of contrast k vs k=0, and Yelp vs IMDB length.

Run from repo root:  python part3/utils/analyze_final.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from metrics import bootstrap_ci, paired_bootstrap

D = Path("part3/predictions/final/generate")
P = "qwen-0.5b-instruct_0-shot_"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def load(name):
    d = json.load(open(D / f"{P}{name}.json"))
    items = [d[str(i)] for i in range(len(d))]
    return (np.array([v["label"] for v in items]), np.array([v["predicted_label"] for v in items]),
            [v["sentence"] for v in items])


def ntok(texts):
    return np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])


print("== Truncation (limit 512 tokens), generate predictions ==")
for name in ["test", "yelp"]:
    g, p, s = load(name)
    n = ntok(s)
    cut = n > 512
    ok = g == p
    print(f"{name}: truncated {cut.mean():.3f} ({cut.sum()}/{len(g)}); "
          f"acc untruncated {ok[~cut].mean():.3f} (n={(~cut).sum()}), truncated {ok[cut].mean():.3f} (n={cut.sum()}); "
          f"median tokens {int(np.median(n))}")
g, p, s = load("test")
n = ntok(s)
print("IMDB test accuracy by length bucket (tokens):")
for lo, hi in [(0, 128), (128, 256), (256, 512), (512, 768), (768, 100000)]:
    m = (n >= lo) & (n < hi)
    print(f"  {lo:>4}-{hi if hi < 100000 else 'inf':<6} n={m.sum():>5}  acc={(g == p)[m].mean():.3f}")

print("\n== Contrast stress: per-class accuracy and paired bootstrap vs k=0 (same reviews) ==")
g0, p0, _ = load("stress_contrast_k0")
for k in range(4):
    g, p, _ = load(f"stress_contrast_k{k}")
    assert (g == g0).all()
    lo, hi = bootstrap_ci(g, p)
    neg, pos = (p[g == 0] == 0).mean(), (p[g == 1] == 1).mean()
    line = f"k={k}: acc {np.mean(g == p):.3f} [{lo:.3f},{hi:.3f}]  acc|neg {neg:.3f}  acc|pos {pos:.3f}"
    if k:
        r = paired_bootstrap(g, p, p0)
        line += f"  diff vs k0 {r['diff']:+.3f} CI [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]"
    print(line)
print("Neutral control, same comparison:")
for k in range(1, 4):
    g, p, _ = load(f"stress_neutral_k{k}")
    r = paired_bootstrap(g, p, p0)
    print(f"k={k}: acc {np.mean(g == p):.3f}  diff vs k0 {r['diff']:+.3f} CI [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]")
