"""Score the 30 Part 2 models (embed-and-pool-trainable, lstm; seeds 0/3/5; folds 0-4) on
model-free robustness datasets (pickles of (text, label)): Yelp (OOD) and the stress sets.

Same recipe as part2/predict_imdb.py (same tokenizer, embeddings, models), but reads pickles.
Writes <out>/p2_<dataset>.csv with the columns of predictions_test.csv, so part3/utils can
join it with the LLM runs. Run from repo root on a node that has the Part 2 results:
  python part3/utils/predict_p2.py --inputs part3/data/robustness/yelp.pkl ... --out part3/predictions/p2
"""
import argparse
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
# part2/__init__ imports part2.analysis (jax/numpyro/arviz), which scoring does not need
sys.modules.setdefault("part2.analysis", types.ModuleType("part2.analysis"))
import part2  # noqa: E402
from part2.pruned_embeddings import PrunedEmbeddings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--out", default="part3/predictions/p2")
ap.add_argument("--results", default="part2/results/imdb")
ap.add_argument("--batch_size", type=int, default=64)
args = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
# checkpoints were saved from a GPU; make torch.load work on CPU-only nodes (a no-op effect on GPU nodes)
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{"map_location": "cpu", **k})

emb_model = PrunedEmbeddings(Path(args.results) / "embeddings")
base_tok = part2.clslib.BasicTokenizer(
    lowercase=True, remove_punct=False, remove_stopwords=False, language="english", vocab=emb_model.vocab,
)


class MemoTokenizer:
    """Tokenize each text once (nltk is slow); all 15 models per family reuse the ids."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def ids(self, text):
        if text not in self.cache:
            self.cache[text] = self.tok.ids(text)
        return self.cache[text]


tokenizer = MemoTokenizer(base_tok)
families = {"embed-and-pool": f"{args.results}/embed-and-pool-trainable/baseline",
            "lstm": f"{args.results}/lstm/baseline"}
Path(args.out).mkdir(parents=True, exist_ok=True)

for path in args.inputs:
    data = pickle.load(open(path, "rb"))
    texts = [t for t, _ in data]
    labels = np.array([int(l) for _, l in data])
    name = Path(path).stem
    table = []
    for sid, (family, folder) in enumerate(families.items()):
        for run, seed in enumerate([0, 3, 5]):
            for fold in range(5):
                model = part2.experiment.load(f"{folder}/seed-{seed}/fold-{fold}/model", emb_model, device=device)
                logprobs = np.asarray(part2.experiment.predict_logprobs(model, tokenizer, texts, args.batch_size, device))
                preds = logprobs.argmax(-1)
                conf = np.exp(logprobs).max(-1)
                table.append(pd.DataFrame({
                    "system": family, "item": np.arange(len(texts)), "system_id": sid, "item_id": np.arange(len(texts)),
                    "run": run, "fold": fold, "label": labels, "pred": preds,
                    "correct": (preds == labels).astype(int), "confidence": conf}))
    df = pd.concat(table, ignore_index=True)
    df.to_csv(Path(args.out) / f"p2_{name}.csv", index=False)
    acc = df.groupby("system")["correct"].mean().round(4).to_dict()
    print(f"{name}: n={len(texts)} mean accuracy {acc}", flush=True)
