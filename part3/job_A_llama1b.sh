#!/bin/bash
#SBATCH --job-name=p3-A-llama1b
#SBATCH --time=01:15:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Second model (workplan ablation 5): meta-llama/Llama-3.2-1B-Instruct. Chosen because it is a different
# family at a similar scale (about 2.5x the 0.5B Qwen) and the closest to the tutorial's own second
# model (llama-3b-instruct) at much lower compute. Gated model: needs a Hugging Face login with the
# Llama 3.2 license accepted, and the model cached on the login node first:
#   source .venv/bin/activate && huggingface-cli login      (or: hf auth login)
#   huggingface-cli download meta-llama/Llama-3.2-1B-Instruct     (or: hf download ...)
# Submit from the repo root:  sbatch part3/job_A_llama1b.sh
#  0. smoke test (32 reviews) so a template/tokenizer problem fails in seconds
#  1. fold-0 prompt sweep like the Qwen one: framing x wording 0-3 x demos per class {0,1}; 500 reviews
#  2. frozen Qwen config (word framing, wording 0, 0-shot) on IMDB test, Yelp, contrast/neutral stress sets,
#     with generation and with logit scoring
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

M=llama-1b-instruct
BASE="python3 part3/utils/generate.py --model_name ${M} --batch_size 16"

date '+[%H:%M:%S] smoke test'
${BASE} --framing word --fold 0 --subsample 32 --output_path part3/predictions/llama1b/smoke 2>&1 | grep -E '^\{|Error|Traceback' || true
${BASE} --framing word --fold 0 --subsample 32 --score logits --output_path part3/predictions/llama1b/smoke 2>&1 | grep -E '^\{|Error|Traceback|assert' || true

date '+[%H:%M:%S] sweep'
for framing in letter word; do for id in 0 1 2 3; do for k in 0 1; do
  if [ "$k" -eq 0 ]; then type=0-shot; else type=few-shot; fi
  date "+[%H:%M:%S] ${framing} id=${id} k=${k}"
  ${BASE} --framing ${framing} --instruction_id ${id} --instruction_type ${type} --num_examples_per_class $(( k > 0 ? k : 1 )) \
      --fold 0 --subsample 500 --output_path part3/predictions/llama1b/sweep/${framing}_id${id}_k${k} 2>&1 | grep '^{' || true
done; done; done

COMMON="${BASE} --framing word --instruction_id 0 --instruction_type 0-shot"
for score in generate logits; do
  out=part3/predictions/llama1b/final/${score}
  for f in part3/data/test.pkl part3/data/robustness/yelp.pkl part3/data/robustness/stress_*_k*.pkl; do
    date "+[%H:%M:%S] ${score}: ${f}"
    ${COMMON} --score ${score} --output_path ${out} --input_path "${f}" --fold 0 2>&1 | grep '^{' || true
  done
done

python3 - <<'PY'
import glob, json, os
print(f"{'run':<62}{'n':>7}{'acc':>7}{'invalid':>9}{'pos':>6}{'trunc':>7}{'min':>7}")
for f in sorted(glob.glob("part3/predictions/llama1b/*/*/*.stats.json") + glob.glob("part3/predictions/llama1b/*/*.stats.json")):
    s = json.load(open(f)); d = json.load(open(f.replace(".stats.json", ".json")))
    pos = sum(v["predicted_label"] == 1 for v in d.values()) / len(d)
    name = f.split("llama1b/")[1].replace(".stats.json", "").replace("llama-1b-instruct_", "")
    print(f"{name:<62}{s['n']:>7}{s['accuracy']:>7.3f}{s['invalid_first_pass']:>9.3f}{pos:>6.2f}{s['truncated']:>7}{s['gpu_minutes']:>7.2f}")
PY
date '+[%H:%M:%S] done'
