# Part 3, A: handoff snapshot (written 2026-11-29)

Read this first in a new session, then `part3/A_Notes.md` (full log, decisions, numbers) and `part3/workplan.md` (the plan; "A" = Abhishek's items, "P" = Park's).

## Where things live
- Work is in the git worktree `/Users/akumar/Documents/uva/nlp1/nlp1-student/.claude/worktrees/part3-A-setup`, branch `worktree-part3-A-setup`. The main checkout (`.../nlp1-student`, branch `main`) does not have these files unless the branch is merged (open question).
- Remotes: `origin` = nlp-illc/nlp1-student (course repo; `yungshekwes` cannot push). `colleague` = stuciaga/nlp1-student (branch was pushed here). Local `main` was reworded to `5dc799e`; `colleague/main` may still hold the old `2e258d7` (force-push never decided).
- Rule: Claude does not commit or push (org attribution line). Leave changes uncommitted; the user commits.
- Snellius: login as `scur0097`, repo `~/nlp1-student`, venv `.venv` (torch 2.15 cu132 works on A100, transformers, peft, datasets, nltk, tabulate). No GitHub SSH key there, so code is copied with `rsync -av <file> scur0097@snellius.surf.nl:nlp1-student/<same path>` from the worktree; results come back with rsync the other way. Run `sbatch` from `~/nlp1-student`; logs in `part3/logs/`. Model cache is the default `~/.cache/huggingface`. `part3/data/` (gitignored) was built locally and copied.

## Done (details and numbers in A_Notes.md)
- Setup: `utils/{prompts,metrics,build_folds,generate}.py`, folds rebuilt (24,902 train after dedup, 24,678 test, seeds 0/3/5).
- Finding: letter framing is position-biased; word framing (answer "positive"/"negative") fixes it. Frozen config: qwen-0.5b-instruct, word framing, wording 0, 0-shot, greedy. Test accuracy 0.918 (CV 0.915); Yelp 0.952.
- Paired comparison with Part 2 (30 models): +1.4 points over the LSTM (0.904), +3.3 over embed-and-pool (0.885); both far worse than the LLM on Yelp (about 0.85) and under the synthetic contrast stress (k=3: 0.634 / 0.586 vs 0.859); neutral control flat.
- Ablations: demo count/order irrelevant, few-shot never beats 0-shot (test: 0.918 / 0.916 / 0.900 over 3 seeds vs 0.918), sampling hurts (T=1.0: 0.866).
- Figures/tables: `part3/figures/{robustness,ablations}.png`, `part3/results/{robustness_table,ablation_table}.csv`; analysis scripts `utils/{analyze_final,compare_p2,predict_p2,robustness_report,ablation_report}.py`; jobs `job_A_{pilot,sweep,final,p2,ablations,llama1b}.sh`.

## In progress
- Second model: `llama-1b-instruct` (meta-llama/Llama-3.2-1B-Instruct) added to `generate.py`; `job_A_llama1b.sh` written (smoke test, fold-0 sweep, frozen config on test/Yelp/stress, generate + logits), NOT yet confirmed submitted. Access request accepted; model download on Snellius not confirmed. Check: `ls ~/.cache/huggingface/hub | grep -i llama`, then `sbatch part3/job_A_llama1b.sh`, then read the smoke test lines first. Results go to `part3/predictions/llama1b/`. Reason for the choice is in the A_Notes decisions table.

### Update (Llama job 29830950, submitted and running; smoke test passed)
- Partial results seen (fold 0, 500 reviews, from the log): Llama-1B letter framing 0-shot is at chance (0.49-0.52) like Qwen; **word framing 0-shot wording 0 = 0.828** (Qwen 0.910), so the framing fix generalises but Llama-1B is weaker. Few-shot with 1 demo per class is broken for Llama: word id0 k1 = 0.510 with 75% invalid at first pass, 44% after retries.
- Diagnosis (output counts): most answers parse ("Answer: negative", "Answer: positive", "negative"...); the invalid ones are `Input: ...` continuations, i.e. Llama continues the demo pattern. Accuracy among answered reviews is about 0.91 (0.51 / (1 - 0.44)). Cause is our few-shot prompt format (demos appended to the system message, not chat turns), not Llama's classification ability.
- Still to read: the full log table `tail -75 part3/logs/p3-A-llama1b-29830950.out` (word wordings 1-3, then test, Yelp, contrast/neutral stress, generate and logits) and `sacct` state. Results will be in `part3/predictions/llama1b/{sweep,final}/` on Snellius; rsync to the worktree before analysing.
- Decision pending: (1) just report the few-shot format limitation, or (3) add `--demo_format chat` (demos as alternating user/assistant turns) and re-run fold-0 few-shot for both Qwen and Llama (500 reviews, 3 seeds, about 10-15 min GPU) as the fair few-shot comparison; it could change the "demos do not help" conclusion, so worth doing before the blog. Also fix the `truncated`/`seen` counters in `generate.py` so retries do not inflate them (use first-pass reviews only).
- Check whether logit scoring (`--score logits`) already recovers few-shot for Llama (it cannot produce invalid output).

### UPDATE ~21:45: 5-fold fixed LoRA DONE: 0.9448 +- 0.0012 vs Qwen 0-shot 0.9149 +- 0.0029 (+2.99, every fold CI excludes 0; one seed per fold). In notes, blog, notebook.

### UPDATE 2026-12-04 ~21:00: fixed LoRA DONE (job 30169153). Test 0.9489 vs 0.9171 as supplied vs 0.9184 Qwen 0-shot; wired into final_table, compare_llama, robustness_report (figure), paraphrase_report, selective_prediction, project.ipynb (re-executed, no errors), A_Notes, blog_A_draft. Park's 5 `ft-final` jobs (`~/nlp1-part3`, pending) probably still use the flawed script: tell her. Remaining: AI-usage note (user), slides, commit, tell Park, find out what is submitted, oral prep. The section below ('STATE AT ~18:15') is the older state; its 'in flight' and 'when it finishes' items are now done.

### STATE AT 2026-12-04 ~18:15 (deadline tonight 23:59; read this first after a compact)
- **Access:** `ssh snellius2` works from the Mac (user scur0097, shared with Park). Park's checkout is `~/nlp1-part3`; her adapters in `/scratch-shared/scur0097/lora-models/{r2,r8,r64,lr5e5,qv}` are backed up to `~/park_lora_backup` (338 MB). Never delete her files.
- **Done and in the repo (uncommitted unless user committed):** `results/results_A.csv` (about 1,850 rows incl. Llama, LoRA r8, paraphrases, P2 paraphrase), `final_table.py` -> `results/final_table.csv`, `compare_llama.py` (paired bootstrap incl. LoRA), `paraphrase_report.py` -> `results/paraphrase_table.csv` (Part 2 rows use fold-0 models only: the 200 paraphrase originals come from fold 0 validation, other folds trained on them), `selective_prediction.py` (risk-coverage, now with LoRA), `robustness_report.py` (figure has Llama, LoRA; marker shapes for greyscale), `project.ipynb` (clean results notebook, re-run with `.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace part3/project.ipynb`), `blog_A_draft.md`, `results/stress_review.txt` (A's verdicts: 19/20 OK, #243 has no stated sentiment, #1647 mixed but negative), `results/lora_resources.csv`.
- **Key findings:** Qwen frozen 0-shot 0.918 test; Llama-1B wording 0 = 0.825, wording 1 = 0.898 (7.3-point swing from wording alone); chat few-shot fixes Llama invalid outputs; Qwen few-shot never beats 0-shot. Paraphrases (n=200): LLMs lose about 0-2 points (CI includes 0), Part 2 fold-0 models lose 3.5-5.3 (CI excludes 0), tentative. Selective prediction: 80% coverage lifts Qwen contrast k=3 from 0.855 to 0.926.
- **LoRA problem (important):** P's LoRA r8 (fold 0, 1 epoch) ties plain 0-shot everywhere (test 0.916 vs 0.918, paired -0.14 [-0.43, +0.14]). Cause found: P's `fine_tuning.py` truncates the whole chat text at 256 tokens, so for 55% of training examples (median 271 tokens) the answer at the end is cut off, and the loss covers all tokens (`assistant_only_loss: false`, label about 0.6% of tokens, train loss 2.77). Her prompt itself is correct (word framing). Fix: `utils/fine_tuning_v2.py` (truncate the review, loss on answer tokens only, plain Trainer, batch 8 x accumulation 8 because batch 32 ran out of GPU memory at the float logits). Dry run passed (19,921 examples, all keep their label).
- **In flight:** job **30168390** (`job_A_lora_fix.sh`: dry run, train r8fix on fold 0, then generate+logits on test, Yelp, stress, paraphrases, about 25-30 GPU min), pending in `gpu_a100`, no start estimate (no idle GPU node at 18:10). Adapter -> `/scratch-shared/scur0097/lora-models/r8fix`; predictions -> `part3/predictions/para_lora/lora_r8fix/{generate,logits}` on Snellius. If still pending after about 15 min: lower `--cpus-per-task` to 2 and resubmit. First attempt 30165795 failed with CUDA OOM only.
- **When it finishes:** rsync `para_lora` back (`rsync -av snellius2:nlp1-student/part3/predictions/para_lora part3/predictions/`), re-run `export_results.py` (method `lora-r8fix`), then add an r8fix row to `final_table.py` ROWS (`("LoRA r8 fixed", "qwen-0.5b-instruct-ft-lora", "lora-r8fix")`), `compare_llama.py` (SYSTEMS "lora-fix": `para_lora/lora_r8fix/generate`, `qwen-0.5b-instruct-ft-lora_0-shot_{}.json`), `robustness_report.py` and `paraphrase_report.py` and `selective_prediction.py` (dir `lora_r8fix`), re-run the notebook, update notes and blog. Report BOTH LoRA runs (as supplied, fixed) and say the supplied script dropped labels.
- **Still open:** slides (not started; format and limit unknown), tell Park about the LoRA bug and what A covered, find out what exactly is submitted tonight, commit (user commits; no attribution line), blog `[[ ]]` spots (LoRA fixed numbers, paraphrases, AI-usage note rewritten by the user), oral prep. Not done and stated as limits: LoRA on one fold / one seed, fold-0 paraphrases only (n=200).

### Llama result (job finished, table read 2026-11-29)
Frozen config on Llama-1B: test 0.825 (below the P2 LSTM 0.904 and embed-and-pool 0.885), Yelp 0.922, contrast k=3 0.750, neutral flat; median-threshold logits recover to 0.879. Word wording 1 is Llama's best on fold 0 (0.904 vs 0.828 for wording 0). Full table in A_Notes. Open: run Llama with wording 1 on test/Yelp/stress and report both rows.

### Update 2026-11-30: both follow-up jobs done and analysed
Llama wording 1 (0-shot): test 0.898, Yelp 0.948, contrast k=3 0.872 (Qwen 0.918 / 0.952 / 0.859). Chat few-shot: Qwen no gain, Llama gains only over its weak wording 0 and never beats wording 1 0-shot. Details in A_Notes. Exporter has 1,496 rows incl. Llama and chatfs. Next: paired bootstrap Llama w1 vs the P2 LSTM and vs Qwen; Park's names; blog.

### Update 2026-11-29 (later)
- Done: `--demo_format chat` in `generate.py`, counters fixed (first pass only), `job_A_chatfs.sh` written (not submitted), `utils/export_results.py` -> `results/results_A.csv` (Qwen + P2; Llama/chatfs after rsync).
- Next: rsync `generate.py`, `prompts.py`, `job_A_chatfs.sh` to Snellius; `sbatch part3/job_A_chatfs.sh` (read the smoke lines first); read the Llama table (`tail -75 part3/logs/p3-A-llama1b-29830950.out`); rsync `predictions/{llama1b,chatfs}` back; re-run the exporter; ask Park to confirm setting/method names.

## Uncommitted at time of writing
`part3/utils/generate.py`, `part3/job_A_llama1b.sh`, `part3/job_A_chatfs.sh`, `part3/utils/export_results.py`, `part3/results/results_A.csv`, `part3/A_Notes.md`, this file.

## Next, in order
1. Finish the Llama run (above), then a Llama-vs-Qwen table (framing/wording sensitivity, test, Yelp, contrast) into A_Notes and the blog.
2. Schema exporter: one CSV in the frozen columns `model, method, setting, fold, seed, metric, value, gpu_minutes` covering Qwen, Part 2 models (and Llama), so the merge with Park's LoRA results is a concatenation. Agree `setting`/`method` names with Park first (proposal: id-cv, id-test, ood-yelp, stress-contrast-k2, ...).
3. Ask Park: setting/method names, paraphrase set status (needed to run prompting on paraphrases and paraphrased instructions), LoRA runs, whether she runs Snellius jobs, access to the `colleague` branch.
4. Blog outline for A's sections (framing, instruction, demos, sampling, comparisons, OOD, stress test, AI-usage note) and oral prep; cross-read with Park. TODO(blog) markers are in A_Notes.
5. Open small questions: rename `part3/predictions/p2/` (holds Part 2 models' predictions; name may confuse) or leave; merge the branch into `main` or keep working from the worktree; force-push of reworded `main` to `colleague`.
6. Optional: head+tail truncation (LLM trails the LSTM on reviews over 512 tokens), SST-2, label-order stress test, P1 BoW MLP on Yelp/stress.

## Gotchas learned
- Always run Snellius checks from `~/nlp1-student` (a past `ls` from `~` failed).
- The invalid-rate guard cannot catch a constant-answer model; always check `%pos` too.
- Palette validator for charts needs `node` (not installed here); the charts use the dataviz default categorical slots 1-3 and must be checked in greyscale before the blog.
