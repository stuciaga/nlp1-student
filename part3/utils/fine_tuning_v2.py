"""LoRA fine-tuning, fixed version (A, 2026-12-04). Same task format and LoRA config as P's fine_tuning.py, two fixes:

1. Truncate the REVIEW (not the whole chat text). P's script cut the sequence at max_length=256 tokens, so for 55% of
   fold-0 training examples (median 271 tokens) the assistant answer at the end was cut off and the model never saw the label.
2. Loss on the answer tokens only (prompt tokens get label -100). P's run used assistant_only_loss=False, so the label was
   about 0.6% of the tokens the loss was computed on (reported train loss 2.77, i.e. mostly review-text modelling).

Uses the plain transformers Trainer (no TRL), so the masking does not depend on the TRL version. The adapter is saved as
<output_dir>/<model_name>-fold-<fold>/lora-adapter, which is where generate.py (--adapter_path <output_dir> --fold <fold>) looks.

Dry run (tokenizer only, no model, no GPU):  python part3/utils/fine_tuning_v2.py --dry_run --fold 0
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prompts import answer_token, build_instruction  # noqa: E402

MODEL_IDS = {"qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct", "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct"}


def build_example(tok, instruction, text, label, review_cap):
    """input_ids / attention_mask / labels for one review; labels are -100 everywhere except the answer (+ end-of-turn) tokens."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > review_cap:  # same review truncation as at inference (generate.py); the answer is never cut
        text = tok.decode(ids[:review_cap])
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": f"Input: {text}\nAnswer:"}],
        add_generation_prompt=True, tokenize=False)
    completion = answer_token(label, framing="word") + tok.eos_token  # "positive<|im_end|>" for Qwen
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + c, "attention_mask": [1] * (len(p) + len(c)), "labels": [-100] * len(p) + c}


def build_dataset(tok, data, review_cap):
    instruction = build_instruction(instruction_id=0, framing="word")
    return [build_example(tok, instruction, t, l, review_cap) for t, l in data]


def dataset_stats(examples):
    lens = [len(e["input_ids"]) for e in examples]
    n_lab = [sum(x != -100 for x in e["labels"]) for e in examples]
    return {"n": len(examples), "median_tokens": sorted(lens)[len(lens) // 2], "max_tokens": max(lens),
            "examples_with_label": sum(n > 0 for n in n_lab) / len(examples),
            "label_tokens_share": sum(n_lab) / sum(lens)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cv_run", type=int, default=0)
    ap.add_argument("--model_name", default="qwen-0.5b-instruct")
    ap.add_argument("--input_path", default="part3/data/cross_validation_sets.pkl")
    ap.add_argument("--output_dir", required=False, default="part3/lora-models/r8fix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_train_epochs", type=int, default=1)
    ap.add_argument("--per_device_train_batch_size", type=int, default=8)  # 32 ran out of memory: float logits are batch x 565 x 152k vocab
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)  # effective batch 64, as in P's run
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    ap.add_argument("--review_cap", type=int, default=512, help="max review tokens (inference uses 512 too)")
    ap.add_argument("--dry_run", action="store_true", help="build the data and print stats only; no model, no training")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    mid = MODEL_IDS[args.model_name]
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    folds = pickle.load(open(args.input_path, "rb"))[args.cv_run]
    train = build_dataset(tok, folds[args.fold]["training"], args.review_cap)
    stats = dataset_stats(train)
    print("training set:", json.dumps(stats))
    ex = train[0]
    print("example 0 supervised text:", repr(tok.decode([t for t in ex["labels"] if t != -100])))
    assert stats["examples_with_label"] == 1.0, "some examples lost their label"
    if args.dry_run:
        sys.exit(0)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments)

    random.seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16)
    model.to("cuda")
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    fold_dir = f"{args.output_dir}/{args.model_name}-fold-{args.fold}"
    os.makedirs(fold_dir, exist_ok=True)
    targs = TrainingArguments(output_dir=fold_dir, num_train_epochs=args.num_train_epochs,
                              per_device_train_batch_size=args.per_device_train_batch_size,
                              gradient_accumulation_steps=args.gradient_accumulation_steps,
                              learning_rate=args.learning_rate, bf16=True, logging_steps=25, save_strategy="no",
                              eval_strategy="no", report_to="none", remove_unused_columns=False, seed=args.seed)
    collator = DataCollatorForSeq2Seq(tokenizer=tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
    trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_list(train), data_collator=collator)
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    model.save_pretrained(f"{fold_dir}/lora-adapter")
    tok.save_pretrained(f"{fold_dir}/lora-adapter")
    meta = {"fix": "review truncated not answer; loss on answer tokens only; plain Trainer", "args": vars(args),
            "train_stats": stats, "trainable_params": n_train, "train_seconds": train_seconds,
            "peak_train_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    with open(f"{fold_dir}/meta_data.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("done:", json.dumps({k: meta[k] for k in ("trainable_params", "train_seconds", "peak_train_mem_gb")}))
