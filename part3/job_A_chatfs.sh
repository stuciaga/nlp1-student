#!/bin/bash
#SBATCH --job-name=p3-A-chatfs
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Fair few-shot comparison: demos as alternating user/assistant chat turns (--demo_format chat) instead of
# text appended to the system message (Llama continued the "Input:" pattern: 75% invalid at k=1).
# Fold 0, same fixed 500 reviews as the sweep, word framing, wording 0, demos per class k in {1,4}, seeds 0/3/5,
# both models, generate and logits. Compare against the 0-shot rows and the system-format few-shot rows.
# Submit from the repo root:  sbatch part3/job_A_chatfs.sh
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

for M in llama-1b-instruct qwen-0.5b-instruct; do
  short=${M%%-*}
  date "+[%H:%M:%S] ${M} smoke"
  python3 part3/utils/generate.py --model_name ${M} --framing word --instruction_type few-shot --demo_format chat \
      --num_examples_per_class 1 --fold 0 --subsample 16 --output_path part3/predictions/chatfs/smoke_${short} 2>&1 | grep -E '^\{|Error|Traceback' || true
  for k in 1 4; do for seed in 0 3 5; do for score in generate logits; do
    date "+[%H:%M:%S] ${M} k=${k} seed=${seed} ${score}"
    python3 part3/utils/generate.py --model_name ${M} --framing word --instruction_id 0 --instruction_type few-shot \
        --demo_format chat --num_examples_per_class ${k} --seed ${seed} --score ${score} --fold 0 --subsample 500 \
        --output_path part3/predictions/chatfs/${short}_k${k}_s${seed} 2>&1 | grep '^{' || true
  done; done; done
done

python3 - <<'PY'
import glob, json
print(f"{'run':<44}{'n':>5}{'acc':>7}{'inv1':>7}{'pos':>6}{'min':>6}")
for f in sorted(glob.glob("part3/predictions/chatfs/*/*.stats.json")):
    s = json.load(open(f)); d = json.load(open(f.replace(".stats.json", ".json")))
    pos = sum(v["predicted_label"] == 1 for v in d.values()) / len(d)
    name = f.split("chatfs/")[1].replace(".stats.json", "").replace("-instruct", "")
    print(f"{name:<44}{s['n']:>5}{s['accuracy']:>7.3f}{s['invalid_first_pass']:>7.3f}{pos:>6.2f}{s['gpu_minutes']:>6.2f}")
PY
date '+[%H:%M:%S] done'
