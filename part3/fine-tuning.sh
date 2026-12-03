#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

# PROJECT_HOME=${HOME}/nlp1-student
PROJECT_HOME="${PROJECT_HOME:-${HOME}/nlp1-student}"
cd ${PROJECT_HOME}
FOLD="${FOLD:-0}"
MODEL_NAME="qwen-0.5b-instruct"
# INPUT_PATH="${part3/data/cross_validation_sets.pkl}"
INPUT_PATH="${INPUT_PATH:-part3/data/cross_validation_sets.pkl}"   
TAG="${TAG:-r8}"
R="${R:-8}"
LR="${LR:-2e-4}"
TARGETS="${TARGETS:-q_proj k_proj v_proj o_proj}"
OUTPUT_DIR="/scratch-shared/${USER}/lora-models/${TAG}"

echo "Activating environment"
#Add the path to the virtual environment you have created
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ${HOME}/envs/nlp1-2026/bin/activate
export HF_HOME=/scratch-shared/${USER}/hf_cache
export HF_HUB_OFFLINE=1

echo "Starting fine-tuning"
python3 part3/utils/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --fold "${FOLD}" \
  --r "${R}" \
  --learning_rate "${LR}" \
  --num_train_epochs 1 \
  --target_modules ${TARGETS}

date '+[%H:%M:%S-%d/%m/%y]'
