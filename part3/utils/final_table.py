"""Merged comparison table (workplan section 4) from part3/results/results_A.csv.

Rows: Part 2 systems, prompting (Qwen 0-shot / few-shot, Llama wording 0 / 1) and LoRA r8. Columns: accuracy on
IMDB test, Yelp (OOD), contrast k=3, neutral k=3 (control), the DIPPER paraphrases and their originals, plus cost
(GPU minutes and peak GPU memory of the IMDB-test run). Cells are mean (and std over seeds / the 15 Part 2 models).
Writes part3/results/final_table.csv.
"""
import numpy as np
import pandas as pd

ROWS = [("embed-and-pool (P2)", "embed-and-pool", "from-scratch"),
        ("LSTM (P2)", "lstm", "from-scratch"),
        ("Qwen-0.5B 0-shot", "qwen-0.5b-instruct", "0-shot"),
        ("Qwen-0.5B few-shot (4/class)", "qwen-0.5b-instruct", "few-shot-k4-shuffled-w1"),
        ("Llama-1B 0-shot, wording 0", "llama-1b-instruct", "0-shot"),
        ("Llama-1B 0-shot, wording 1", "llama-1b-instruct", "0-shot-w1"),
        ("LoRA r8, as supplied (labels cut off)", "qwen-0.5b-instruct-ft-lora", "lora-r8"),
        ("LoRA r8, fixed (Qwen-0.5B, fold 0)", "qwen-0.5b-instruct-ft-lora", "lora-r8fix")]
SETTINGS = [("IMDB test", "id-test"), ("Yelp (OOD)", "ood-yelp"), ("contrast k=3", "stress-contrast-k3"),
            ("neutral k=3", "stress-neutral-k3"), ("paraphrase orig.", "paraphrase-original"),
            ("paraphrase DIPPER", "paraphrase-dipper")]


def build(path="part3/results/results_A.csv", digits=3):
    df = pd.read_csv(path)
    out = []
    for label, model, method in ROWS:
        d = df[(df.model == model) & (df.method == method)]
        row = {"system": label}
        for col, setting in SETTINGS:
            dd = d
            if setting.startswith("paraphrase"):
                # same scorer for every LLM (logit runs); Part 2: only the fold-0 models held these fold-0 reviews out
                dd = d[d.fold == 0] if model in ("embed-and-pool", "lstm") else \
                    df[(df.model == model) & (df.method == (method if method.endswith("logits") else method + "-logits"))]
            v = dd[(dd.setting == setting) & (dd.metric == "accuracy")].value
            if len(v) == 0:
                row[col] = "n/a"
            elif len(v) == 1:
                row[col] = f"{v.iloc[0]:.{digits}f}"
            else:
                row[col] = f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"
        t = d[d.setting == "id-test"]
        gm = t.gpu_minutes.dropna()
        row["GPU min (test run)"] = f"{gm.mean():.1f}" if len(gm) else "n/a"
        pm = t[t.metric == "peak_mem_gb"].value
        row["peak GPU GB"] = f"{pm.mean():.1f}" if len(pm) else "n/a"
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    t = build()
    t.to_csv("part3/results/final_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
