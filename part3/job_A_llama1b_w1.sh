#!/bin/bash
#SBATCH --job-name=p3-A-llama1b-w1
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Llama-1B with word framing, wording 1 (best 0-shot wording on the fold-0 sweep: 0.904 vs 0.828 for wording 0),
# on IMDB test, Yelp and the stress sets, generate and logits. Reported as a separate, labelled row
# (wording picked on one 500-review fold). Submit from the repo root: sbatch part3/job_A_llama1b_w1.sh
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

COMMON="python3 part3/utils/generate.py --model_name llama-1b-instruct --batch_size 16 --framing word --instruction_id 1 --instruction_type 0-shot"
for score in generate logits; do
  out=part3/predictions/llama1b_w1/final/${score}
  for f in part3/data/test.pkl part3/data/robustness/yelp.pkl part3/data/robustness/stress_*_k*.pkl; do
    date "+[%H:%M:%S] ${score}: ${f}"
    ${COMMON} --score ${score} --output_path ${out} --input_path "${f}" --fold 0 2>&1 | grep '^{' || true
  done
done
date '+[%H:%M:%S] done'
