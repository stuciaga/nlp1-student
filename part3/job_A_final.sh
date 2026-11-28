#!/bin/bash
#SBATCH --job-name=p3-A-final
#SBATCH --time=01:15:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Frozen prompting config from the fold-0 sweep: word framing, instruction wording 0, 0-shot,
# qwen-0.5b-instruct, greedy. Runs ID (all 5 folds of cv_run 0 = every one of the 24,902 reviews
# once; 0-shot greedy is deterministic so extra seeds add nothing), the IMDB test set, Yelp (OOD)
# and the contrast / neutral stress sets, each with generation and with logit scoring.
# Submit from the repo root:  sbatch part3/job_A_final.sh
# Results: part3/predictions/final/{generate,logits}/
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

COMMON="--model_name qwen-0.5b-instruct --framing word --instruction_id 0 --instruction_type 0-shot --batch_size 16"

for score in generate logits; do
  out=part3/predictions/final/${score}
  date "+[%H:%M:%S] ${score}: CV folds"
  python3 part3/utils/generate.py ${COMMON} --score ${score} --output_path ${out} 2>&1 | grep '^{' || true
  for f in part3/data/test.pkl part3/data/robustness/yelp.pkl part3/data/robustness/stress_*_k*.pkl; do
    date "+[%H:%M:%S] ${score}: ${f}"
    python3 part3/utils/generate.py ${COMMON} --score ${score} --output_path ${out} --input_path "${f}" 2>&1 | grep '^{' || true
  done
done

python3 - <<'PY'
import glob, json, os
print(f"{'run':<58}{'n':>7}{'acc':>7}{'acc_med':>8}{'auroc':>7}{'pos':>6}{'trunc':>7}")
for f in sorted(glob.glob("part3/predictions/final/*/*.stats.json")):
    s = json.load(open(f)); d = json.load(open(f.replace(".stats.json", ".json")))
    pos = sum(v["predicted_label"] == 1 for v in d.values()) / len(d)
    name = f.split("final/")[1].replace(".stats.json", "").replace("qwen-0.5b-instruct_0-shot_", "")
    print(f"{name:<58}{s['n']:>7}{s['accuracy']:>7.3f}{s.get('accuracy_median_threshold', float('nan')):>8.3f}"
          f"{s.get('auroc', float('nan')):>7.3f}{pos:>6.2f}{s['truncated']:>7}")
PY
date '+[%H:%M:%S] done'
