#!/bin/bash
#SBATCH --job-name=p3-A-p2
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Score the 30 Part 2 models (embed-and-pool, LSTM) on Yelp and the contrast/neutral stress sets.
# Submit from the repo root:  sbatch part3/job_A_p2.sh
# One-off prerequisites on the LOGIN node (compute nodes may have no internet):
#   source .venv/bin/activate && pip install nltk tabulate
#   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
# Output: part3/predictions/p2/p2_<dataset>.csv
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"

date '+[%H:%M:%S] start'
python3 part3/utils/predict_p2.py --out part3/predictions/p2 --inputs \
  part3/data/robustness/yelp.pkl part3/data/robustness/stress_*_k*.pkl
date '+[%H:%M:%S] done'
