#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/nlp1-student
cd ${PROJECT_HOME}
FOLD=0  
PARAPHRASE_MODEL="DipperParaphraser"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_PATH="part3/data/paraphrases"
NUM_SAMPLES_PER_CLASS=100

echo "Activating environment"
#Add the path to the virtual environment you have created
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source ${HOME}/envs/nlp1-2026/bin/activate


export HF_HOME=/scratch-shared/${USER}/hf_cache
export HF_HUB_OFFLINE=1

echo "Starting paraphrasing"
python3 part3/utils/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'
