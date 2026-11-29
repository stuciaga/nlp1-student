#!/bin/bash
#SBATCH --job-name=p3-A-abl
#SBATCH --time=02:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=part3/logs/%x-%j.out
#
# Combined prompting job, qwen-0.5b-instruct, word framing (frozen from the fold-0 sweep).
#  A. Demo choice and order (workplan 2.3): k in {1,4} per class x {shuffled, grouped} x seeds 0-4,
#     fold 0, 500 fixed reviews, wording 1.
#  B. Sampling (workplan 2.4): greedy vs T in {0.3, 0.7, 1.0} x seeds 0-4, 0-shot wording 0,
#     fold 0, 500 fixed reviews (greedy is deterministic: one run).
#  C. Best few-shot on the full IMDB test set (24,678 reviews): word wording 1, 4 demos per class,
#     demos drawn from fold-0 training data, seeds 0, 3, 5. About 20 min per seed.
# Every run writes its own outputs immediately, so a timeout still leaves partial results.
# Submit from the repo root:  sbatch part3/job_A_ablations.sh
set -e
PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "${PROJECT_HOME}"
source "${PROJECT_HOME}/.venv/bin/activate"
export HF_HUB_OFFLINE=1

BASE="python3 part3/utils/generate.py --model_name qwen-0.5b-instruct --framing word --batch_size 16"
run() { out=$1; shift; date "+[%H:%M:%S] ${out}"; ${BASE} --output_path "part3/predictions/ablation/${out}" "$@" 2>&1 | grep '^{' || true; }

# A. demo choice / order
for k in 1 4; do for order in shuffled grouped; do for seed in 0 1 2 3 4; do
  run demos_k${k}_${order}_s${seed} --fold 0 --subsample 500 --instruction_id 1 --instruction_type few-shot \
      --num_examples_per_class ${k} --demo_order ${order} --seed ${seed}
done; done; done

# B. sampling
run sampling_T0_s0 --fold 0 --subsample 500 --instruction_id 0 --instruction_type 0-shot
for T in 0.3 0.7 1.0; do for seed in 0 1 2 3 4; do
  run sampling_T${T}_s${seed} --fold 0 --subsample 500 --instruction_id 0 --instruction_type 0-shot \
      --temperature ${T} --seed ${seed}
done; done

# summary of A and B (mean +- std over seeds) before the long run C starts
cat > "${SLURM_TMPDIR:-/tmp}/summ.py" <<'PY'
import glob, json, os, re, collections, statistics as st
groups = collections.defaultdict(list)
for f in sorted(glob.glob("part3/predictions/ablation/*/*.stats.json")):
    d = os.path.dirname(f); name = os.path.basename(d)
    s = json.load(open(f)); preds = json.load(open(f.replace(".stats.json", ".json")))
    pos = sum(v["predicted_label"] == 1 for v in preds.values()) / len(preds)
    groups[re.sub(r"_s\d+$", "", name)].append((s["accuracy"], s["invalid_first_pass"], pos, s["gpu_minutes"]))
print(f"{'config':<26}{'seeds':>6}{'acc mean':>10}{'std':>7}{'min':>7}{'max':>7}{'invalid':>9}{'%pos':>7}{'min/run':>9}")
for g, rows in groups.items():
    a = [r[0] for r in rows]
    print(f"{g:<26}{len(rows):>6}{st.mean(a):>10.3f}{(st.stdev(a) if len(a) > 1 else 0):>7.3f}{min(a):>7.3f}{max(a):>7.3f}"
          f"{st.mean(r[1] for r in rows):>9.3f}{st.mean(r[2] for r in rows):>7.2f}{st.mean(r[3] for r in rows):>9.2f}")
PY
python3 "${SLURM_TMPDIR:-/tmp}/summ.py"

# C. few-shot on the full test set
for seed in 0 3 5; do
  date "+[%H:%M:%S] fewshot test seed ${seed}"
  ${BASE} --output_path "part3/predictions/final/fewshot/s${seed}" --input_path part3/data/test.pkl \
      --fold 0 --instruction_id 1 --instruction_type few-shot --num_examples_per_class 4 \
      --demo_order shuffled --seed ${seed} 2>&1 | grep '^{' || true
done
date '+[%H:%M:%S] done'
