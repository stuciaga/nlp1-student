#!/bin/bash
#SBATCH --job-name=p3-lora-fix-fold
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Fixed LoRA (part3/utils/fine_tuning_v2.py: review truncated instead of the answer, loss on the answer tokens only)
# for ONE cross-validation fold: train r8 on that fold's training set, then evaluate on that fold's validation set
# (logit scoring). Run from ~/nlp1-student (venv and data are there):
#   cd ~/nlp1-student && FOLD=1 sbatch part3/job_A_lora_fix_fold.sh        # repeat for FOLD=2,3,4
# Adapters go to /scratch-shared/$USER/lora-models/r8fix/qwen-0.5b-instruct-fold-<FOLD>/ (fold 0 is already there);
# predictions to part3/predictions/lora_fix_folds/f<FOLD>/.
set -e -o pipefail
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1
: "${FOLD:?set FOLD=0..4}"
OUT=/scratch-shared/${USER}/lora-models/r8fix
date "+[%H:%M:%S] train fold ${FOLD}"
python3 part3/utils/fine_tuning_v2.py --fold ${FOLD} --output_dir ${OUT} 2>&1 | grep -v -E "it/s|s/it|^\s*$" | tail -8
date "+[%H:%M:%S] evaluate fold ${FOLD} validation"
python3 part3/utils/generate.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path ${OUT} --batch_size 16 \
    --framing word --instruction_id 0 --instruction_type 0-shot --score logits --fold ${FOLD} \
    --output_path part3/predictions/lora_fix_folds/f${FOLD} 2>&1 | grep -E '^\{|Error|Traceback'
date '+[%H:%M:%S] done'
