#!/bin/bash
#SBATCH --job-name=p3-A-lora-fix
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Retrain LoRA r8 on fold 0 with the fixed script (part3/utils/fine_tuning_v2.py: review truncated instead of the answer,
# loss on the answer tokens only), then evaluate like the first LoRA: generate + logits on IMDB test, Yelp, stress sets and
# the paraphrase pair. Adapter: /scratch-shared/$USER/lora-models/r8fix; predictions: part3/predictions/para_lora/lora_r8fix.
# Submit from the repo root:  sbatch part3/job_A_lora_fix.sh
set -e -o pipefail
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1
OUT=/scratch-shared/${USER}/lora-models/r8fix

date '+[%H:%M:%S] dry run (data check)'
python3 part3/utils/fine_tuning_v2.py --dry_run --fold 0
date '+[%H:%M:%S] training'
python3 part3/utils/fine_tuning_v2.py --fold 0 --output_dir ${OUT} 2>&1 | grep -v -E "it/s|s/it|^\s*$" | tail -25

PD=part3/data/paraphrases/DipperParaphraser/0
ALL="part3/data/test.pkl part3/data/robustness/yelp.pkl part3/data/robustness/stress_*_k*.pkl ${PD}/originals_for_generation.pkl ${PD}/paraphrases_for_generation.pkl"
for score in generate logits; do
  for f in ${ALL}; do
    date "+[%H:%M:%S] lora_r8fix ${score}: $(basename ${f})"
    python3 part3/utils/generate.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path ${OUT} --batch_size 16 \
        --framing word --instruction_id 0 --instruction_type 0-shot --score ${score} --fold 0 --input_path "${f}" \
        --output_path part3/predictions/para_lora/lora_r8fix/${score} 2>&1 | grep -E '^\{|Error|Traceback' || true
  done
done
date '+[%H:%M:%S] done'
