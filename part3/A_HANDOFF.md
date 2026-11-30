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
