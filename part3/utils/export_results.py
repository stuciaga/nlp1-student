"""Export every prompting run and the Part 2 baselines to the frozen results schema:

    model, method, setting, fold, seed, metric, value, gpu_minutes

One row per (run, metric), long format, so merging with the LoRA results is a concatenation.
stdlib only. Run from the repo root:  python3 part3/utils/export_results.py [--out part3/results/results_A.csv]

Naming (proposal, to agree with P):
  setting: id-cv | id-cv-sub<N> (fixed N-review subsample of the fold) | id-test | ood-yelp |
           stress-contrast-k<k> | stress-neutral-k<k>   (paraphrase settings: P names them)
  method (prompting): <0-shot|few-shot>[-k<demos per class>-<shuffled|grouped>][-chat][-T<temp>][-letter][-w<id>][-logits]
           frozen config = "0-shot" (word framing, wording 0, greedy, generate); letter framing is marked, word is the default.
  method (Part 2 baselines): "from-scratch" with model = embed-and-pool | lstm
  setting also: paraphrase-original | paraphrase-dipper (P's 200-review fold-0 set, paired).
  method (LoRA): lora-<adapter tag>, e.g. lora-r8 (model = qwen-0.5b-instruct-ft-lora).
  fold: CV fold, or the training fold for Part 2 models on non-CV settings; -1 = not applicable (prompting on test/OOD/stress).
  seed: --seed for prompting (demo draw / sampling); CV seed 0/3/5 for Part 2 models.
  gpu_minutes: wall-clock of the run (prompting); empty for Part 2 (not logged here).
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

SKIP_DIRS = ("pilot", "smoke", "lora_r8_cpu")  # lora_r8_cpu: CPU fallback, superseded by the GPU run (para_lora/lora_r8)
P2_SEEDS = {0: 0, 1: 3, 2: 5}  # P2 csv "run" index -> CV seed
P2_FILES = {"predictions_test.csv": "id-test", "p2_yelp.csv": "ood-yelp",
            "p2_originals_for_generation.csv": "paraphrase-original", "p2_paraphrases_for_generation.csv": "paraphrase-dipper"}
P2_FILES.update({f"p2_stress_{kind}_k{k}.csv": f"stress-{kind}-k{k}" for kind in ("contrast", "neutral") for k in range(4)})


def macro_f1(gold, pred):
    f1s = []
    for c in (0, 1):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)  # invalid (-1) counts as a miss
    return sum(f1s) / 2


def setting_and_fold(name, subsample):
    name = str(name)
    if name.isdigit():
        return ("id-cv" + (f"-sub{subsample}" if subsample else "")), int(name)
    sfx = f"-sub{subsample}" if subsample else ""
    if name == "test":
        return "id-test" + sfx, -1
    if name == "yelp":
        return "ood-yelp" + sfx, -1
    if name in ("originals_for_generation", "paraphrases_for_generation"):
        # P's DIPPER set (fold 0 validation, 100 per class): originals are the paired control
        return ("paraphrase-original" if name.startswith("originals") else "paraphrase-dipper"), 0
    m = re.fullmatch(r"stress_(contrast|neutral)_k(\d)", name)
    if m:
        return f"stress-{m.group(1)}-k{m.group(2)}" + sfx, -1
    raise ValueError(f"unknown dataset name {name!r}")


def method_name(a):
    m = a["instruction_type"]
    if a["model_name"].endswith("lora"):
        m = "lora-" + os.path.basename(a["adapter_path"].rstrip("/"))  # e.g. lora-r8 (P's tag)
    if m == "few-shot":
        m += f"-k{a['num_examples_per_class']}-{a['demo_order']}"
        if a.get("demo_format", "system") == "chat":
            m += "-chat"
    if a["temperature"] > 0:
        m += f"-T{a['temperature']}"
    if a["framing"] == "letter":
        m += "-letter"
    if a["instruction_id"] != 0:
        m += f"-w{a['instruction_id']}"
    if a["score"] == "logits":
        m += "-logits"
    return m


def prompting_rows(pred_root):
    for sf in sorted(glob.glob(os.path.join(pred_root, "**", "*.stats.json"), recursive=True)):
        rel = os.path.relpath(sf, pred_root).split(os.sep)
        if any(d in SKIP_DIRS for d in rel[:-1]):
            continue
        s = json.load(open(sf))
        a = s["args"]
        if a.get("label_order", "negative,positive") != "negative,positive":
            continue  # LoRA is P's; label-order runs would need their own setting name
        setting, fold = setting_and_fold(s["name"], a.get("subsample"))
        d = json.load(open(sf.replace(".stats.json", ".json")))
        gold = [d[k]["label"] for k in d]
        pred = [d[k]["predicted_label"] for k in d]
        metrics = {"accuracy": s["accuracy"], "macro_f1": macro_f1(gold, pred),
                   "invalid_first_pass": s["invalid_first_pass"], "peak_mem_gb": s["peak_mem_gb"],
                   "truncated_frac": s["truncated"] / s["seen"] if s.get("seen") else None}
        for extra in ("auroc", "accuracy_median_threshold", "frac_pred_positive"):
            if extra in s:
                metrics[extra] = s[extra]
        for metric, value in metrics.items():
            if value is not None:
                yield [a["model_name"], method_name(a), setting, fold, a["seed"], metric, value, s["gpu_minutes"]]


def p2_rows(p2_root):
    for fname, setting in P2_FILES.items():
        path = os.path.join(p2_root, fname)
        if not os.path.exists(path):
            continue
        groups = defaultdict(lambda: ([], []))
        with open(path) as f:
            for r in csv.DictReader(f):
                g = groups[(r["system"], int(r["run"]), int(r["fold"]))]
                g[0].append(int(r["label"]))
                g[1].append(int(r["pred"]))
        for (system, run, fold), (gold, pred) in sorted(groups.items()):
            acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
            for metric, value in (("accuracy", acc), ("macro_f1", macro_f1(gold, pred))):
                yield [system, "from-scratch", setting, fold, P2_SEEDS[run], metric, value, ""]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_root", default="part3/predictions")
    ap.add_argument("--out", default="part3/results/results_A.csv")
    args = ap.parse_args()
    rows = list(prompting_rows(args.pred_root)) + list(p2_rows(os.path.join(args.pred_root, "p2")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "method", "setting", "fold", "seed", "metric", "value", "gpu_minutes"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
