#!/bin/bash
#SBATCH --job-name=p3-A-sweep
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Fold-0 prompt sweep (workplan section 2, ablations 1-2): framing x instruction wording x demos.
# 500 fixed reviews per run, greedy, seed 0, qwen-0.5b-instruct. Submit from the repo root:
#   sbatch part3/job_A_sweep.sh
# Results: part3/predictions/sweep/<framing>_id<i>_k<k>/*.stats.json, summary table at the end.
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

for framing in letter word; do
  for id in 0 1 2 3; do
    for k in 0 1 2 4; do          # k = demos per class; 0 = 0-shot
      out=part3/predictions/sweep/${framing}_id${id}_k${k}
      if [ "$k" -eq 0 ]; then type=0-shot; else type=few-shot; fi
      date "+[%H:%M:%S] ${framing} id=${id} k=${k}"
      python3 part3/utils/generate.py --model_name qwen-0.5b-instruct --fold 0 --subsample 500 \
        --framing ${framing} --instruction_id ${id} --instruction_type ${type} \
        --num_examples_per_class $(( k > 0 ? k : 1 )) --output_path "${out}" 2>&1 | grep '^{' || true
    done
  done
done

python3 - <<'PY'
import glob, json, os, collections
rows = []
for f in sorted(glob.glob("part3/predictions/sweep/*/*.stats.json")):
    s = json.load(open(f))
    d = json.load(open(f.replace(".stats.json", ".json")))
    pos = sum(v["predicted_label"] == 1 for v in d.values()) / len(d)
    rows.append((os.path.basename(os.path.dirname(f)), s["accuracy"], s["invalid_first_pass"], pos, s["gpu_minutes"]))
print(f"{'config':<18}{'acc':>7}{'invalid':>9}{'%pos':>7}{'min':>7}")
for r in rows:
    print(f"{r[0]:<18}{r[1]:>7.3f}{r[2]:>9.3f}{r[3]:>7.2f}{r[4]:>7.2f}")
PY
date '+[%H:%M:%S] done'
