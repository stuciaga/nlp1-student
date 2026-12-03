#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME="${PROJECT_HOME:-${HOME}/nlp1-student}"
cd ${PROJECT_HOME}
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct-ft-lora"
INPUT_ID_PATH="${INPUT_PATH:-part3/data/cross_validation_sets.pkl}"
TAG="${TAG:-r8}"
OUTPUT_ID_PATH="part3/predictions/lora/${TAG}"
ADAPTER_PATH="/scratch-shared/${USER}/lora-models/${TAG}"

echo "Activating environment"
#Add the path to the virtual environment you have created
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ${HOME}/envs/nlp1-2026/bin/activate
export HF_HOME=/scratch-shared/${USER}/hf_cache
export HF_HUB_OFFLINE=1

echo "Executing python script"

# In order to generate the in-distribution predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  --fold "${FOLD:-0}" \
  --framing word \
  --instruction_id 0 \
  --score logits \
  --subsample "${SUB:-500}"

date '+[%H:%M:%S-%d/%m/%y]'
