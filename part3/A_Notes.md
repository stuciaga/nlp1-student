# Part 3: A's notes (running log for slides and blog)

Scope: A's items in `workplan.md` (setup, prompting track, OOD, own stress test, comparison table).
Add one entry per session: what was done, what was decided and why, numbers, caveats. Mark `TODO(blog)` where a sentence is needed.

## Status

| Item | State |
|---|---|
| Setup: folds rebuild | Done, ran 2026-11-27 |
| Setup: binary prompt + parser | Done, unit-tested; not yet run on a model |
| Setup: metrics helper | Done, unit-tested |
| Prompting track (§2) | Partly done: wording and demo-count ablations (fold 0, one seed), frozen 0-shot config run on all folds + test. Missing: demo seeds, sampling, second model family, per-ablation plots |
| OOD dataset (§5) | Done for LLM and P2 models (Yelp); LoRA pending (P) |
| Own stress test (§5) | Done for LLM and P2 models (contrast k=0..3 + neutral control); LoRA pending (P) |
| Merged comparison table (§4) | LLM vs P2 done (test, Yelp, stress, paired). Missing: few-shot row, LoRA row (P), results in the agreed CSV schema |

## Remaining work (as of 2026-11-28)

1. Demo choice/order with 3-5 seeds (ablation 3); sampling greedy vs T in {0.3, 0.7, 1.0} with seeds (ablation 4, flags exist); second model family (ablation 5, undecided: ~1B model or llama-3b-instruct). One table + plot per ablation with error bars.
2. Best few-shot (e.g. word wording 1, 4 demos per class) on the full test set, seeds 0/3/5 (about 65 min GPU), for the 0-shot vs few-shot vs LoRA row of the §4 table. Plan: one combined Snellius job with 1 and 2 (fold-0 subsample for ablations, test set for few-shot).
3. Exporter from my JSON/CSV results to the frozen schema `model, method, setting, fold, seed, metric, value, gpu_minutes`; hand inference time/memory data to P for the resource plots.
4. Blocked on Park: run prompting on her paraphrase set (and paraphrased instruction); merged table with LoRA; confirm she runs Snellius jobs; SBU budget.
5. Writing: A's blog sections, AI-usage note, oral prep, cross-read with Park (see TODO(blog) markers).
6. Optional: head+tail truncation (long-review gap), SST-2, label-order stress, P1 BoW MLP on Yelp/stress.

## Decisions so far

| Decision | Choice | Why |
|---|---|---|
| Output framing | Multiple-choice letter (A = negative, B = positive) | Constrained output, trivial to parse, same format as the tutorial |
| Label order | Configurable (`--label_order`) | Label-order permutation is a ready-made stress test |
| Parser | Strict letter regex, then lone label word; ambiguous = invalid (-1) | Tutorial's `"A" in s` mapped "Answer: B" to class 0 |
| Invalid outputs | Retry up to 3x with sampling, log first-pass and final invalid rate | Report both, since retries can hide a weak prompt |
| `max_new_tokens` | 8 (was 300) | Answer is one letter; saves time |
| Review truncation | 512 tokens, count logged per run | Cost control; must report how many were cut |
| Ablation subsample | `--subsample N`, fixed seed 1234 | Same reviews for every config; N still open (workplan §9) |
| OOD dataset | Yelp polarity test split, 1,000 pos + 1,000 neg, seed 0 | Real domain shift (restaurants vs movies, different vocabulary). SST-2 was rejected: also movie reviews, so it mostly tests length. Caveats for blog: star-to-binary mapping (3 stars dropped upstream), label noise near the 2/4-star boundary, shorter reviews (median 100 words) than IMDB |
| Own stress test | Contrast (workplan option 1), label-preserving: k opposite-sentiment concessions + "However," prepended to the original review, k = 0..3 | Builds on the Part 2 finding that contrast words hurt; applies to every system (P1, P2, prompting, LoRA). Label-preserving, since the original verdict follows "However", so the true label is unchanged and any drop is due to contrast. Control: k neutral filler sentences, to separate contrast from longer input. Base: 2,000 balanced IMDB test reviews (seed 0). Caveats: templated concessions are artificial and few (6 per sentiment); 512-token truncation keeps the start, so the added clauses push a little of the original ending out of long reviews |
| Second model (ablation 5) | meta-llama/Llama-3.2-1B-Instruct (`llama-1b-instruct`) | Closest to what the tutorial suggests (it names `llama-3b-instruct` as the other supported model, i.e. the Llama 3.2 family) but at much lower compute: 1.24B vs 3.21B parameters, so about 2.5x instead of 6.5x the 0.5B Qwen (about 4-5 GB vs 9-11 GB peak GPU memory and roughly 10-15 vs 25-40 min for the frozen config on test + Yelp + stress, estimated). The project notebook asks to "stick to a model of a similar size in terms of model parameters", and a 6.5x gap would make a 3B gain indistinguishable from a size effect. Different family from Qwen, so it tests whether the word-framing and 0-shot result depends on this one model. Caveat for the blog: family and size still differ together (about 2.5x), so we cannot separate them. Gated model: needs a Hugging Face login and the Llama 3.2 license |
| Folds | Part 1 cleaning + dedup, seeds 0/3/5, 5 folds | Same folds as P1/P2 so results are comparable |

## Data facts (for the blog)

- Train after dedup: 24,902 reviews. Test: 24,678 (matches the workplan).
- Folds: about 4,980 validation reviews each; fold 0 is 49.4% positive.
- Test set is never used for tuning.

## Code map

- `part3/utils/build_folds.py`: rebuilds `part3/data/cross_validation_sets.pkl` and `test.pkl` (gitignored).
- `part3/utils/prompts.py`: instruction wordings (ids 0-3), demos, parser.
- `part3/utils/metrics.py`: accuracy, macro-F1, confusion matrix, bootstrap CI, paired bootstrap.
- `part3/utils/generate.py`: flags `--instruction_id --label_order --cv_run --temperature --top_p --subsample --max_review_tokens --demo_path`. Writes `<model>_<type>_<fold>.json` and `.stats.json` (accuracy, invalid rates, truncation, minutes, peak GPU memory).
- `part3/utils/build_ood.py`: writes `part3/data/robustness/yelp.pkl` (list of `(text, label)`; gitignored).
- `part3/utils/build_stress.py`: writes the contrast and neutral-control datasets to `part3/data/robustness/` (gitignored).
- `part3/utils/test_setup.py`: sanity tests for parser and metrics.

## Log

### 2026-11-27
- Built setup (see code map), rebuilt folds, wrote the notes file.
- Shell scripts `generate-0-shot.sh` and `generate-few-shot.sh` no longer hardcode `/home/eilia`. Park owns the rest.
- Not yet verified: any model run. `generate.py` has only been compile-checked.
- Chose Yelp polarity as OOD and built it with `part3/utils/build_ood.py` -> `part3/data/robustness/yelp.pkl` (2,000 reviews, 1,000 positive, median 100 words, max 910).
- Chose the contrast stress test and built it with `part3/utils/build_stress.py` -> `part3/data/robustness/stress_{contrast,neutral}_k{0..3}.pkl` (same 2,000 reviews, same order in every file).
- Snellius state at end of day: `part3/` rsynced to `~/nlp1-student/part3` (scur0097); pip install into `.venv` was running (torch pulled CUDA 13 wheels, GPU not yet tested); model not yet cached; job 29749174 was queued and will fail until that is fixed (`scancel 29749174` first).
- Tomorrow, in order: (1) finish install, `srun` GPU check, reinstall torch with cu124 if False; (2) `huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct`; (3) `sbatch part3/job_A_pilot.sh`; (4) read `part3/logs/` and `part3/predictions/pilot/*.stats.json`; (5) decide a remote to push the branch to (origin denies yungshekwes; colleague = stuciaga) and whether to force-push the reworded main.
- Next: fold-0 pilot (`--subsample 500`), check invalid rate and 0-shot accuracy; choose OOD dataset and stress test.

### 2026-11-28
- Fixed a `transformers` incompatibility in `_prompt_ids` (render chat template to text, then tokenize). First pilot job (29790759) then ran in 4m42s on one A100.
- **Pilot result (qwen-0.5b-instruct, letter framing, fold 0, 500 reviews):** 0-shot acc 0.488, 1-shot per class 0.662, invalid rate 0% for both. Yelp 0-shot 0.514, contrast and neutral stress sets 0.50-0.52, i.e. chance (contrast vs neutral shows nothing because of the floor effect).
- **Cause: letter bias, not parsing.** 0-shot: 489/500 predictions positive (outputs "B"/"(B)"). 1-shot: 418/500 predicted negative, so the bias flips with the demos. The invalid-rate guard cannot catch this; always check the prediction distribution too.
- Truncation: about 12% of reviews exceed 512 tokens (57/500 on the pilot, 240/2000 on the stress base). Truncation keeps the start; verdicts often come at the end. TODO(blog): report, maybe test a larger limit.
- Added `--framing word` (answer with "positive"/"negative") and `part3/job_A_sweep.sh` (framing x instruction id 0-3 x k in {0,1,2,4} per class, fold 0, 500 reviews, writes a summary table). Not yet run.
- Idea for later (also feeds P's mitigation): score the two answer tokens' logits instead of generating, which removes invalid outputs and gives a confidence plus a way to calibrate away the letter prior.
- **Manual check of the contrast stress test (k=2, 10 negative + 10 positive reviews, seed 1).** Claude's skim: 18/20 read naturally, with the original verdict clearly after "However". Two reviews have murky labels in the original IMDB text (sample #4 = test review #1647: "worth seeing... respect the point"; sample #8 = review #243: sarcastic list with no explicit verdict). That is existing label noise, not caused by the perturbation. TODO(A): skim the 20 yourself before the blog says "label-preserving" (re-print with `python3 /Users/akumar/.claude/jobs/4caf69d9/tmp/show_stress.py` from the repo root, or ask Claude). Blog wording: "we checked 20 samples by hand; the perturbation preserved the label in all cases where the original label was itself clear".
- **Logit scoring (`--score logits`, new).** One forward pass; log-odds = log P(positive token) - log P(negative token) at the answer position. Needs no parsing, so the invalid rate is 0 by construction. Saves `log_odds` / `p_positive` per review and reports: `accuracy` (threshold 0), `accuracy_median_threshold` (label-free calibration that removes the letter/prior bias), `auroc` (threshold-free: does the model separate the classes at all?), `frac_pred_positive`. Local CPU check, word framing, 0-shot, 16 reviews: acc 0.81, AUROC 0.95, 62% predicted positive. Tiny sample, so only evidence that the code works and the signal is there. Gives Park a confidence signal for abstention. Outputs are named `..._logits.json` so they do not overwrite generate runs.
- **Sweep result (job 29798472, fold 0, 500 reviews, greedy, qwen-0.5b-instruct; 11m28s).** Framing x wording id 0-3 x demos per class k in {0,1,2,4}. n=500 so about ±2.5 points; one fold.
  - Letter framing is unstable: 0-shot `%pos` ranges 0.98 to 0.02 by wording, demos flip the bias (`letter_id0`: 0.16 / 0.83 / 0.42 positive for k=1/2/4), acc 0.49-0.86 (best 0.862, `letter_id1_k2`).
  - Word framing is stable: 0-shot `%pos` 0.37-0.53. Wordings 0, 1, 3 at k0: 0.910 / 0.908 / 0.906 (tie); wording 2: 0.860. Roughly equal to the Part 2 LSTM (0.904 test).
  - Demos do not help word framing (`word_id0`: 0.910 / 0.886 / 0.908 / 0.912 for k=0/1/2/4) and cost about 6x GPU time at k=4 (0.44 vs 0.07 min per 500). One collapse: `word_id2_k4` = 0.58 with 7% positive (TODO(blog): example of prompt sensitivity).
  - Caveat: picking the best of 32 noisy rows on the same 500 reviews overstates it (winner's curse), so confirm on the full folds.
- **Frozen config:** word framing, wording id 0, 0-shot (tied best; simplest; few-shot costs more without helping). 0-shot greedy is deterministic, so seeds add nothing and one pass over `cv_run 0` covers all 24,902 reviews once. `part3/job_A_final.sh` runs ID folds, IMDB test, Yelp and stress sets with generate and logits. Not yet run.
- Still needed for workplan 4: a best few-shot comparison point (e.g. word id 1, k=4 per class, seeds 0/3/5), the second model family, and P1/P2 on Yelp/stress.
- Next (old): run the sweep, pick the best config, then re-run Yelp and the stress sets with it (0-shot letter results are not usable).

### 2026-11-29
- **Decision: add `--demo_format chat`** (demos as alternating user/assistant turns; default `system` keeps the old behaviour). Why: Llama-1B continues the `Input:` demo pattern under the system-message format (75% invalid at k=1), so the "few-shot never beats 0-shot" conclusion rests on a format Llama mishandles. Job `part3/job_A_chatfs.sh`: fold 0, same 500 reviews, word framing, wording 0, k in {1,4}, seeds 0/3/5, Qwen and Llama, generate + logits (about 15-20 min GPU, not yet run). Outputs `part3/predictions/chatfs/<model>_k<k>_s<seed>/`; file tags carry `_chat`. Read: `%pos` and first-pass invalid next to accuracy.
- Fixed the `truncated`/`seen` counters: retries no longer count (first pass only). Earlier stats files can have `seen` slightly above n (e.g. test: 24,684 vs 24,678).
- **Exporter** `part3/utils/export_results.py` -> `part3/results/results_A.csv` (frozen schema, 990 rows: Qwen runs, 30 Part 2 models on id-test, ood-yelp, stress sets). Metrics: accuracy, macro_f1, invalid_first_pass, peak_mem_gb, truncated_frac, plus auroc / accuracy_median_threshold / frac_pred_positive for logits runs. Names are proposals to agree with P (see script docstring). Llama and chatfs rows appear after their predictions are rsynced to `part3/predictions/llama1b/` and `.../chatfs/` and the script is re-run. The fold-0 sweep (`predictions/sweep`) is not local yet either.

## Open questions

- Second model family: ~1B model vs `llama-3b-instruct`.
- Subsample size for ablations.
- Stress test sanity: read ~20 perturbed reviews by hand to confirm the label is really preserved (do this before the blog claims it).
- Label order (`--label_order`) is a free extra stress for prompted LLMs only, if time allows.
- Snellius budget and scratch availability.

## Results

### Prompting, frozen config (job 29798762, 19m46s): qwen-0.5b-instruct, word framing, wording 0, 0-shot, greedy

| Setting | n | Accuracy (generate) | Accuracy (logits) | AUROC | Truncated |
|---|---|---|---|---|---|
| IMDB CV fold 0-4 | 4981/4981/4980/4980/4980 | 0.912 / 0.919 / 0.912 / 0.914 / 0.917 (mean 0.915) | 0.912 / 0.917 / 0.911 / 0.915 / 0.914 | 0.968-0.970 | 597-659 per fold |
| **IMDB test** | 24,678 | **0.918** (95% CI about ±0.35) | 0.918 | 0.972 | 2,902 (11.8%) |
| Yelp (OOD) | 2,000 | **0.952** | 0.952 | 0.986 | 75 (3.8%) |
| Contrast k=0 / 1 / 2 / 3 | 2,000 | 0.917 / 0.913 / 0.881 / 0.859 | 0.917 / 0.912 / 0.882 / 0.855 | 0.969 / 0.972 / 0.958 / 0.943 | 240-273 |
| Neutral control k=0 / 1 / 2 / 3 | 2,000 | 0.917 / 0.908 / 0.911 / 0.911 | 0.917 / 0.908 / 0.912 / 0.911 | 0.969 each | 240-271 |

Reading:
- Beats the Part 2 systems on IMDB test (LSTM 0.904, embed-and-pool 0.885) by about 1.4 points over the LSTM, roughly at the 1-point ROPE. Paired bootstrap done, see below: better than the LSTM by a small margin (+1.4 points), not a tie.
- CV (0.915) and test (0.918) agree: a 0-shot model has no training, so no CV optimism (Part 2 saw CV overstate embed-and-pool by 1.3 points). Test is the cleaner headline.
- Yelp is higher than IMDB, so the "drop from IMDB" is negative (-3.4 points). Not a like-for-like difficulty: Yelp polarity keeps only 1-2 and 4-5 stars (clearer labels) and the reviews are shorter (3.8% truncated vs 11.8%). TODO(blog): say this plainly and do not claim "LLMs generalise better" from it alone. Still missing: P1/P2 on Yelp for the comparison.
- Contrast hurts, dose-dependent: -0.4 / -3.6 / -5.8 points at k=1/2/3 (n=2,000 so about ±1.2 points: k=2,3 clearly real, k=1 not). The neutral control stays flat, so it is the contrast and not longer input. AUROC falls too (0.972 to 0.943), so the ranking degrades, not just the threshold; median-threshold calibration recovers only about 1 point at k=3. `%pos` drifts from 0.50 to 0.45.
- Generate and logits agree within 0.5 points, so the parser and prompt are sound; logits add a confidence score (for P's abstention).
- Local analysis (`part3/utils/analyze_final.py`, generate predictions):
  - Truncation (512 tokens): IMDB test accuracy 0.924 on untruncated (n=21,776) vs 0.879 on truncated (n=2,902). By length bucket it is flat at 0.920-0.925 up to 512 tokens, then 0.882 (512-768) and 0.873 (>768). Consistent with losing the verdict at the end of long reviews, but long reviews may also just be harder, so not separable here. Upper bound on the overall cost is about 0.5 points. Optional test: head+tail truncation or a larger limit. Yelp: 0.953 vs 0.920 (n=75).
  - Contrast vs k=0 on the same 2,000 reviews (paired bootstrap, 95% CI): k=1 -0.4 [-1.1, +0.4] (not significant); k=2 -3.5 [-4.5, -2.6]; k=3 -5.8 [-7.0, -4.6]. Neutral control: -0.9 [-1.5, -0.3], -0.5 [-1.2, +0.1], -0.6 [-1.3, +0.1], so length costs at most about a point.
  - Per class under contrast: negative reviews 0.915 to 0.906 (k=0 to 3), positive reviews 0.919 to 0.812. Positive reviews (given negative-sounding concessions) are fooled far more. TODO(blog) caveat: confounded with the templates, since the negative concessions ("awful", "terrible", "a waste of time") may be stronger than the positive ones ("charming", "sharp"); do not claim the model is more swayed by negativity.
- **Paired comparison with Part 2 (`part3/utils/compare_p2.py`; files from `~/nlp1-student/part2/results/imdb/` on Snellius, copied to `part3/predictions/p2/`).** IMDB test, 24,678 reviews, LLM 0-shot 0.9184. P2 accuracies reproduce the workplan (embed-and-pool 0.8852, LSTM 0.9040). Paired bootstrap (1,000 resamples, ROPE +-1 point) of the LLM against each of the 30 P2 models:
  - vs embed-and-pool: +3.33 points (range +2.97 to +4.39), CI excludes 0 in 15/15, P(better by >1 pt) = 1.00.
  - vs LSTM: +1.44 points (range +1.11 to +2.31), CI excludes 0 in 15/15; mean P(LLM better by >1 pt) = 0.92, P(tie) = 0.08, P(LSTM better by >1 pt) = 0.00. Per seed-run: +1.40 / +1.63 / +1.29. The weakest pairing (+1.11) is only just outside the ROPE, so describe it as better by a small margin, not a landslide.
  - Bootstrap resamples reviews (test-set noise); P2 training variance is covered by comparing against all 15 models per family; the LLM has no training seed.
  - Error overlap: 38% of LLM errors are also majority errors of each P2 family; correlation of LLM-wrong with family wrong-rate 0.29 (embed-and-pool) and 0.35 (LSTM). So the LLM errs differently (part shared label noise); ensembling is a possible extra, not a workplan item.
  - By length: LLM leads at <=512 tokens (0.921-0.925 vs LSTM 0.899-0.908) but trails on >512 tokens (0.873 vs LSTM 0.902, n=2,451), consistent with the truncation effect. Natural contrast words hurt all three about equally (0 contrast words vs >1: LLM 0.935 to 0.907, LSTM 0.923 to 0.893, embed-and-pool 0.910 to 0.870), so no clear LLM robustness edge on natural contrast; only the synthetic stress test shows its weakness.
- **P2 models on Yelp and stress (job 29799697, `part3/utils/predict_p2.py` + `part3/job_A_p2.sh`; 30 models, same 2,000 reviews as the LLM).** Mean accuracy over the 15 models per family (CSV per dataset in `part3/predictions/p2/p2_*.csv`):

  | | embed-and-pool | LSTM | Qwen 0-shot |
  |---|---|---|---|
  | IMDB test | 0.885 | 0.904 | 0.918 |
  | Yelp (OOD) | 0.843 | 0.851 | 0.952 |
  | Contrast k=0 / 1 / 2 / 3 | 0.882 / 0.794 / 0.688 / 0.586 | 0.905 / 0.812 / 0.723 / 0.634 | 0.917 / 0.913 / 0.881 / 0.859 |
  | Neutral control k=0 / 1 / 2 / 3 | 0.882 / 0.880 / 0.882 / 0.878 | 0.905 / 0.902 / 0.902 / 0.901 | 0.917 / 0.908 / 0.911 / 0.911 |

  - OOD: P2 models lose 4.2 (embed-and-pool) and 5.3 (LSTM) points from IMDB to Yelp; the LLM gains 3.4, a gap of about 10 points over P2 on the same reviews. The Yelp-easier caveat (clear 1-2 vs 4-5 star labels, shorter reviews) applies to all three systems equally, so the comparison between them is fair even though the absolute drop is not.
  - Contrast k=0 to k=3: embed-and-pool -29.6 points, LSTM -27.1, LLM -5.8. Neutral control costs P2 under half a point, so it is the contrast, not length.
  - Caveat (TODO(blog)): the stress set is dense in strong sentiment words by design, which is exactly what lexical-averaging models are weak at, so it likely overstates the damage of natural contrast. Natural contrast words hurt all three systems about equally (see the feature-bucket analysis above). Call it the "synthetic contrast attack", not "contrast".
  - Table with CIs: `part3/results/robustness_table.csv`; figure: `part3/figures/robustness.png` (both from `part3/utils/robustness_report.py`). Qwen = 95% bootstrap CI; P2 = mean of 15 models with min-max across them; `diff` = Qwen minus the family-average correctness, paired bootstrap 95% CI.
  - Paired Qwen minus P2 (accuracy points, 95% CI): Yelp +10.9 [9.3, 12.3] vs embed-and-pool, +10.1 [8.7, 11.4] vs LSTM. Contrast k=3: +27.4 [25.2, 29.5] and +22.5 [20.4, 24.5]. k=1: +12.0 and +10.2. Neutral control: +2.8 to +3.5 (embed-and-pool) and +0.6 to +1.2 (LSTM), i.e. the same gap as on clean IMDB, so the contrast gaps are the attack, not length. All Yelp and contrast gaps are far outside the 1-point ROPE.
  - Figure notes: palette is the dataviz default categorical slots 1-3 (blue, orange, aqua). The palette validator could not be run (no `node` here); the skill documents slots 1-3 as passing all-pairs checks in light mode. Orange and aqua are under 3:1 on white, so the figure carries a legend, direct labels and this table as the text view. TODO(blog): check the figure in greyscale or a CVD simulator before it goes in the post.
- **Ablations (job 29800601, `part3/job_A_ablations.sh`, 1h11m; 36 ablation runs + 3 test runs, invalid rate at most 0.06% first pass).** qwen-0.5b-instruct, word framing, fold 0, same fixed 500 reviews (so about ±2.5 points per run; compare configs by the seed spread, not the run CI).
  - Demo choice and order, 5 seeds (mean ± std, range): 1/class grouped 0.912 ± 0.003 (0.908-0.914), 1/class shuffled 0.908 ± 0.002, 4/class grouped 0.910 ± 0.009 (0.896-0.920), 4/class shuffled 0.909 ± 0.005 (0.902-0.916); 0-shot greedy reference 0.910. Neither the number of demos nor their order matters, and none beat 0-shot. Spread across seeds is larger at 4/class (more ways to draw a bad set). Cost at 4/class: 0.34 min per 500 vs 0.07 for 0-shot (about 5x).
  - Sampling, 0-shot, 5 seeds: greedy 0.910; T=0.3 0.905 ± 0.008; T=0.7 0.888 ± 0.010; T=1.0 0.866 ± 0.010. Accuracy falls monotonically with temperature (-0.5 / -2.2 / -4.4 points); `%pos` stays 0.48-0.50 so sampling adds noise, not bias. Greedy is the right default (the frozen config).
  - **Few-shot on the full IMDB test set** (4 demos per class, wording 1, demos from fold-0 training data, 24,678 reviews): seed 0 0.9179, seed 3 0.9159, seed 5 0.8995; mean 0.911 ± 0.010 (sample std over 3 seeds) vs 0-shot greedy 0.9184. So few-shot is not better (-0.1 / -0.3 / -1.9 points) and seed 5 drew a clearly worse demo set (seed 5 was not among the 0-4 ablation seeds, which is why the 500-review ablation did not show it). Invalid rate after retries at most 0.016%; 2,902-2,906 reviews truncated (11.8%). 17-21 GPU min per run vs about a quarter of that for 0-shot (TODO: confirm exact 0-shot test GPU minutes from `final/generate` stats).
  - TODO(blog): headline = demos do not help a 0.5B instruct model once the answer format is fixed (word framing); the large few-shot gains seen with letter framing were fixing a position bias, not teaching the task. Few-shot is a ~5x cost for no gain and adds seed variance.
- **Paired few-shot vs 0-shot on IMDB test** (`part3/utils/ablation_report.py`; few-shot minus 0-shot, 95% CI, ROPE +-1 point): seed 0 -0.06 [-0.31, +0.19], seed 3 -0.25 [-0.53, +0.02] (both ties, P(tie) = 1.00); seed 5 -1.89 [-2.23, -1.58] (0-shot better by more than the ROPE, P = 1.00). Few-shot mean 0.9111, std 0.0101. So few-shot ties 0-shot at best and is sometimes clearly worse.
- Ablation table: `part3/results/ablation_table.csv`; figure: `part3/figures/ablations.png` (demo choice/order and sampling, dots = seeds, marker and bar = mean and std; y-axis starts at 0.84, stated in the caption). Colors: dataviz categorical slots 1-2 (blue, orange), legend present on the demo panel; the sampling panel has one series so no legend. Palette validator not run (no `node`).
- **Second model (ablation 5):** `llama-1b-instruct` added to `generate.py`; `part3/job_A_llama1b.sh` runs a 32-review smoke test (generate and logits), a fold-0 sweep (framing x wording 0-3 x demos {0,1}, 500 reviews) and the frozen config (word framing, wording 0, 0-shot) on IMDB test, Yelp and the stress sets with generate and logits. Not yet run; needs the Hugging Face login + model cache on Snellius first. Results go to `part3/predictions/llama1b/`.
- Llama results: see the Llama section above. Exporter: done for Qwen and P2 (re-run after rsyncing `predictions/llama1b`).

### Llama-3.2-1B-Instruct (job 29830950, 26m10s; fold 0, 500 reviews for the sweep; frozen Qwen config elsewhere)

| | Qwen-0.5B | Llama-1B (frozen config: word, wording 0) | Llama-1B logits |
|---|---|---|---|
| IMDB test | 0.918 | **0.825** | 0.822 (median threshold 0.879, AUROC 0.943 vs Qwen 0.972) |
| Yelp | 0.952 | 0.922 | 0.922 (AUROC 0.985) |
| Contrast k=0 / 1 / 2 / 3 | 0.917 / 0.913 / 0.881 / 0.859 | 0.837 / 0.811 / 0.780 / 0.750 | 0.835 / 0.802 / 0.773 / 0.754 |
| Neutral k=0 / 1 / 2 / 3 | 0.917 / 0.908 / 0.911 / 0.911 | 0.837 / 0.837 / 0.838 / 0.841 | 0.835 / 0.831 / 0.838 / 0.840 |

Sweep, fold 0, 500 reviews (about +-2.5 points), accuracy (`%pos`):
- Letter framing 0-shot is at chance for all four wordings (0.49-0.52, `%pos` 0.00-0.12): the position bias generalises across the two families.
- Word framing 0-shot by wording: id0 0.828 (0.34), **id1 0.904 (0.43)**, id2 0.514 (0.00, constant "negative"), id3 0.838 (0.36). Qwen was 0.910 / 0.908 / 0.860 / 0.906. So Llama is far more wording-sensitive, and the Qwen-frozen wording 0 is not Llama's best. Wording 1 would give about 0.90, roughly Qwen's level, but picking it from this table is winner's curse on one fold; it needs a test run.
- Few-shot, system-message format, 1 demo per class: wording 0 / 2 broken (69-87% invalid first pass), wording 1 / 3 usable (invalid 4-9%) but below 0-shot (0.822 vs 0.904, 0.756 vs 0.838). Format problem, see chatfs job.

Reading:
- With the frozen config Llama-1B is **below both Part 2 baselines on IMDB test** (0.825 vs LSTM 0.904, embed-and-pool 0.885) but above them on Yelp (0.922 vs 0.85) and on contrast k=3 (0.750 vs 0.634 / 0.586). So "LLM beats Part 2" is not model-independent; it holds for Qwen and for Llama only on the shifted data. Do not generalise from the 0.5B Qwen alone.
- Part of Llama's test loss is a prior, not ability: it predicts positive for only 35% of reviews, and a label-free median threshold lifts accuracy from 0.822 to 0.879 (+5.7 points). AUROC 0.943 is still below Qwen's 0.972, so Llama also ranks worse.
- Contrast costs Llama -8.7 points at k=3 (Qwen -5.8, P2 -27 to -30); neutral control flat (+0.4), so same attack effect. Llama is also less robust than Qwen in relative terms; the Qwen-vs-Llama gap in the stress set is size/family confounded (about 2.5x parameters), as noted in the decisions table.
- Generate and logits agree within 0.9 points on every set, so the parser is fine for Llama too.
- The `seen` counters in this run exceed n by a few (retries counted); fixed in `generate.py` for later runs. Truncation counts are right to within about 5.
- Pending: Llama with wording 1 on test / Yelp / stress (about 12 GPU min) to separate "Llama is weaker" from "Llama dislikes wording 0"; chat few-shot job; then report both the frozen-config and the best-wording rows, labelled as such.

### Llama wording 1 and chat few-shot (jobs 29841360 w1 19m, 29841361 chatfs 12m40s; exporter now 1,496 rows)

**Llama-1B, word framing, wording 1, 0-shot** (wording picked on the fold-0 sweep, so the test set is still untouched by this choice). Generate (logits in brackets):

| | Qwen-0.5B (w0) | Llama w0 | Llama w1 |
|---|---|---|---|
| IMDB test | 0.918 | 0.825 | **0.898** (0.896; AUROC 0.967; median thr 0.910) |
| Yelp | 0.952 | 0.922 | 0.948 (0.951; AUROC 0.990) |
| Contrast k=0 / 3 | 0.917 / 0.859 | 0.837 / 0.750 | 0.906 / 0.872 |
| Neutral k=0 / 3 | 0.917 / 0.911 | 0.837 / 0.841 | 0.906 / 0.909 |

- The wording explains most of Llama's gap: +7.3 points on test from changing the instruction text alone. Llama w1 is still 2 points under Qwen on test (0.898 vs 0.918) and about 0.6 under the Part 2 LSTM (0.904); TODO paired bootstrap before saying "tie" or "below". On Yelp it matches Qwen, and it loses less to contrast (-3.4 points k=0 to k=3 vs Qwen -5.8, same size as the neutral-control noise plus a real effect; the model-size/family confound applies, so no causal claim).
- Report both Llama rows (wording 0 = frozen Qwen config, wording 1 = per-model best on fold 0), labelled. TODO(blog): this is prompt sensitivity, a 7-point swing from the instruction text on a 1B model; Qwen's swing across wordings 0/1/3 was under 0.5 points (wording 2: 5 points).

**Chat-format few-shot** (fold 0, same 500 reviews, wording 0, word framing, 3 seeds; mean of seeds, generate; first-pass invalid at most 0.8%):

| | 0-shot | k=1 | k=4 |
|---|---|---|---|
| Qwen | 0.910 | 0.887 (0.876-0.894) | 0.911 (0.908-0.914) |
| Llama | 0.828 (w1: 0.904) | 0.851 (0.800-0.884) | 0.871 (0.832-0.896) |

- The chat format fixes Llama's invalid outputs (system format k=1: 75% invalid, 0.510), so the earlier few-shot collapse was our format, not the model.
- Qwen: chat few-shot is no better than 0-shot (k=1 -2.3, k=4 +0.1 points), same as the system format, so "demos do not help Qwen" does not depend on the format.
- Llama: demos help on the weak wording (+2 at k=1, +4 at k=4 over wording 0), but never beat just using wording 1 0-shot (0.904), at 2-7x the cost (0.17 / 0.69 min per 500 vs 0.10) and with a large seed spread (0.80-0.88 at k=1). Logit view: demos improve ranking (AUROC about 0.977 at k=1) and median-threshold accuracy (0.93), but the fixed threshold-0 accuracy varies with the demo draw (`%pos` 0.29-0.43), i.e. the demos move the prior.
- Headline for the blog: demos mostly act as calibration for a model with a prior bias or a poor instruction; once the instruction is good, 0-shot is as good and cheaper. n=500 so about +-2.5 per run; the Llama differences of 2-4 points are within noise individually, the k=1 vs system-format collapse is not.

**Paired bootstrap for Llama (`part3/utils/compare_llama.py`; 2,000 resamples, ROPE +-1 point, diff = A minus B in accuracy points, 95% CI):**
- IMDB test: Llama w1 vs Qwen **-2.07 [-2.45, -1.68]** (Qwen clearly better, outside the ROPE); w1 vs w0 +7.26 [+6.85, +7.67]; w1 vs embed-and-pool +1.26 [+0.84, +1.68] (15/15 models, P(better by >1) 0.74, so small margin); **w1 vs LSTM -0.62 [-1.02, -0.22]** (CI excludes 0 for 11/15 LSTM models, but P(tie within 1 point) = 0.86): practically a tie, nominally slightly below. Llama w0 is 6.0 below embed-and-pool and 7.9 below the LSTM (clearly worse).
- Yelp: Llama w1 vs Qwen -0.35 [-1.30, +0.65] (tie); w1 beats embed-and-pool by +10.5 and the LSTM by +9.7 (far outside the ROPE); w0 still +8.0 / +7.2.
- Contrast k=3: w1 vs Qwen +1.25 [-0.25, +2.85] (no clear difference, so "Llama w1 is more robust than Qwen" is NOT supported at k=3; its smaller k=0-to-3 drop of 3.4 vs 5.8 comes partly from a lower k=0 start, and the drops were not tested against each other); w1 vs embed-and-pool +28.6 and vs LSTM +23.7. w0 is 10.9 below Qwen.
- Neutral k=3: w1 vs Qwen -0.20 (tie), vs LSTM +0.82 [-0.58, +2.19] (tie), vs embed-and-pool +3.1.
- Summary sentence for the blog: with a good wording, a 1B Llama sits at the level of the Part 2 LSTM on IMDB (within 1 point), about 2 points under Qwen-0.5B, ties Qwen on Yelp and stress, and is far ahead of both Part 2 systems under distribution shift and the contrast attack; with a bad wording it loses 6-8 points on IMDB. Correction to the line above: do not claim Llama is more contrast-robust than Qwen.

### LoRA resources (P's fold-0 adapters; `part3/results/lora_resources.csv`) and selective prediction (2026-12-04)

- P's LoRA sweep (fold 0, 1 epoch, 500-review logit-scored eval, about +-2.5 points per run): r2 0.928, r8 0.920, r64 0.918, r8 with lr 5e-5 0.912, r8 on q+v only 0.912. Trainable parameters 270k to 8.65M (0.055% to 1.75% of 495M) but train time (about 200 s), peak training memory (2.12 GB over the base) and accuracy barely change with rank, so memory is dominated by activations, not by the adapter. Not covered: epochs, training-set size, several folds/seeds (P did not finish them). TODO(blog): say fold 0 / one seed plainly; r8 chosen as the default, not as "best".
- Her adapters and logs live in `~/nlp1-part3` and `/scratch-shared/scur0097/lora-models/<tag>/` (same Snellius account). `job_A_lora_r8.sh` (LoRA r8, logits only, on test, Yelp, stress, paraphrase pair) and `job_A_para.sh` (P2 models, Qwen, Llama w0/w1 on the paraphrase pair); the first combined job 30159367 sat in the queue with no start estimate and was split.
- **Selective prediction (Q5 idea, `part3/utils/selective_prediction.py`; `part3/results/selective_table.csv`, `part3/figures/risk_coverage.png`).** Confidence = |log-odds| of the two label tokens (logit-scored runs); abstain on the least confident. Qwen 0-shot, accuracy on answered reviews at 100/90/80/70/50% coverage: IMDB test 0.918 / 0.950 / 0.965 / 0.971 / 0.974; Yelp 0.952 / 0.976 / 0.985 / 0.989 / 0.994; contrast k=3 0.855 / 0.891 / 0.926 / 0.949 / 0.972. Answering 80% gives +7.1 points under the attack vs +4.7 on clean test, and 50% coverage brings contrast k=3 to about the clean-test level. Mean confidence falls from 4.9 (test) to 3.5 (contrast k=3), so the model is less sure under the attack. Caveats: (1) confidence does not flag the Yelp shift (mean 5.4, higher than test, because Yelp is easier), so it detects some shifts and not others; (2) abstention improves any dataset, so the claim is "helps more under the attack", not "fixes it"; (3) coverage is the price; (4) Llama w0 is poorly calibrated (prior bias): contrast k=3 only reaches 0.869 at 50% coverage, versus 0.973 for Llama w1 (calibrate or choose the wording first). One idea tested with numbers; not the full extra mile.

### Limitation to state in the slides and blog: LoRA is fold 0, one seed (2026-12-04)

- **What we did:** P trained five LoRA variants on fold 0 only (r2, r8, r64, r8 at lr 5e-5, r8 on q+v), one epoch, one seed, and evaluated them on the same fixed 500 reviews (about +-2.5 points per run). r8 (q, k, v, o; lr 2e-4) is the default we carry into the comparison.
- **What we did not do:** confirm the best config on all five folds and seeds 0/3/5 (as Part 2 did for its models), vary epochs or training-set size, or run LoRA on the full IMDB test set in the GPU queue (CPU runs on a 2,000-review test subsample instead; Yelp and contrast k=3 on 500 reviews).
- **Why:** the Snellius GPU partitions were full on deadline day (no idle node, our GPU job stayed pending with no start estimate), and the sweep covered one fold only. Not a claim that more folds would not matter.
- **What this means for the claims:** differences between LoRA variants (0.912-0.928) are inside the noise, so we do not call any variant best; "LoRA vs 0-shot" in-distribution (0.920 vs 0.910 on the same 500 reviews) is within the noise of a single run, so we call it a tie, not a win; no seed-to-seed or fold-to-fold variance is available for LoRA, unlike the Part 2 rows (15 models) and the prompting few-shot rows (3 to 5 seeds), so the LoRA row has no error bar over training randomness.
- **One-line slide wording:** "LoRA: single fold, single seed, so we report no winner among variants and treat LoRA vs prompting as a tie within noise; a full 5-fold x 3-seed confirmation is the first thing we would add."
- **If asked orally:** why not run it: budget (a full confirmation is 15 trainings of about 3.5 minutes each, plus evaluation, which is cheap in GPU time but the queue was the bottleneck); what we would expect: small differences between variants, since rank 2 to 64 barely moved accuracy, training time or memory.

### Stress-test manual check, A's own verdicts (2026-12-04; `part3/results/stress_review.txt`)

- Read all 20 (10 negative, 10 positive, k=2, seed 1). In all 20 the original verdict still comes after "However,".
- Label quality of the originals (A's judgment, differs from Claude's skim on #4): **#4 (review #1647, labelled negative): mixed, but the reviewer's own bottom line is "I did not enjoy it", so the negative label stands (hard case)**; **#8 (review #243, labelled negative): a sarcastic list of plot events with no stated sentiment, A calls it neutral, so the label is doubtful**. Everything else clear; #13, #17, #20 were hedged or implicit but point the labelled way (Claude's flag, not checked by A in detail).
- Blog wording used: 19 of 20 defensible, 1 with no stated sentiment (source label noise, 1 in 20 samples, about 5% of this small sample; real rate in the 2,000 is unknown). Not removed from the stress set: it is in k=0 as well, so every comparison between k values stays paired, and the effect on any accuracy is far below the 6-point drops.
- Caveat kept: samples are k=2; at k=3 more of a long review's ending is cut by the 512-token limit.

### LoRA: the supplied training setup dropped the labels; fixed run (2026-12-04, jobs 30169153 train+eval, 25 min)

- **Diagnosis.** P's LoRA r8 (fold 0) tied plain 0-shot Qwen on test (generate 0.9171 vs 0.9184; paired -0.14 [-0.43, +0.14], P(tie) 1.00), Yelp (+0.15) and contrast k=3 (+0.45). Cause (measured on 3,000 fold-0 training examples with Qwen's tokenizer and the word-framed chat template): median 271 tokens, **55% over `max_length` 256**, and the answer is the last thing in the sequence, so for those examples the label was truncated away; the loss also covered all tokens (`assistant_only_loss: false`, label about 0.6% of tokens; logged train loss 2.77). P's prompt itself matches ours (word framing, wording 0). Not a bug in P's evaluation; a weakness of the supplied training recipe (`max_length=256` plus full-sequence loss), which P kept.
- **Fix** (`part3/utils/fine_tuning_v2.py`, plain transformers Trainer, no TRL): truncate the review (512 tokens, as at inference) instead of the sequence, loss on the answer tokens only; same LoRA config as P's r8 (r 8, alpha 16, dropout 0.05, q/k/v/o), lr 2e-4, 1 epoch, effective batch 64 (8 x 8, because 32 ran out of GPU memory at the float logits: 32 x 565 tokens x 152k vocab), fold 0, seed 0. Dry run: 19,921 examples, all keep their label. Result: train loss 0.085 (was 2.77); 416 s training (was 200 s), 15.4 GB peak (was about 3 GB in total; longer sequences); 1,081,344 trainable parameters (0.22%).
- **Results (generate; fixed vs as supplied vs Qwen 0-shot):** IMDB test 0.9489 / 0.9171 / 0.9184; Yelp 0.962 / 0.953 / 0.952; contrast k=0 0.9435, k=3 0.909 / 0.8635 / 0.859; neutral k=3 0.9425 / 0.9115 / 0.911; paraphrase originals 0.965 / 0.905 / 0.910, DIPPER 0.955 / 0.920 / 0.900 (n=200; logits runs: 0.960 / 0.955).
- **Paired bootstrap (fixed LoRA minus ...), 95% CI:** IMDB test vs as-supplied +3.19 [+2.88, +3.51], vs Qwen +3.05 [+2.76, +3.33], vs Llama w1 +5.12, vs LSTM +4.50 [+4.20, +4.79], vs embed-and-pool +6.38; Yelp vs Qwen +1.05 [+0.20, +1.95] (small), vs Llama w1 +1.40; contrast k=3 vs Qwen +5.00 [+3.65, +6.35], vs Llama w1 +3.75, vs LSTM +27.5. Contrast drop k=0 to 3 for LoRA fixed is 3.5 points (Qwen 5.8, Llama w1 3.4): higher level, not immune.
- **Selective prediction with fixed LoRA** (`selective_table.csv`): at 80% coverage test 0.989, Yelp 0.998, contrast k=3 0.967 (at 100%: 0.949 / 0.962 / 0.910); mean confidence 4.3 / 4.1 / 3.7, so it also drops under the attack; fine-tuning makes the confidence usable (calibrated log-odds) without a threshold fix.
- **Paraphrases** (`paraphrase_table.csv`, logits runs, n=200, Part 2 = 3 fold-0 models per family because the other folds trained on these reviews): accuracy original -> paraphrase and change [95% CI]: Qwen 0.910 -> 0.900 [-5.0, +2.5]; Llama w0 0.870 -> 0.870; Llama w1 0.925 -> 0.905 [-5.5, +1.5]; LoRA as supplied 0.905 -> 0.910; **LoRA fixed 0.960 -> 0.955 [-3.0, +1.5], flip 1.6%, match 97.5%**; embed-and-pool 0.935 -> 0.882 [-8.5, -2.3]; LSTM 0.937 -> 0.902 [-6.5, -0.7]. LLM intervals include 0, Part 2 intervals exclude it, but 3 models x 200 reviews: suggestive, not established. Flip rates: LLMs 1.6-4.4%, Part 2 6.0-7.5%.
- **Caveats to state:** one fold, one seed, one configuration (hyperparameters carried over from P's sweep on the flawed setup, not re-tuned); the test set was never used for training or selection (adapter trained on fold-0 training data only); no error bar over training randomness; the supplied-setup LoRA sweep (r2 to r64 etc.) is only informative about the flawed setup. P's later `ft-final` jobs (5 folds, `~/nlp1-part3`) most likely still use the supplied script: tell P.

### Five-fold LoRA (fixed script), 2026-12-04 21:40 (jobs 30182604-30182607 folds 1-4, 30182652 fold-0 validation; `part3/utils/lora_folds_report.py`)

- Each fold: train r8 with `fine_tuning_v2.py` on that fold's training set (seed 0, same config as fold 0), evaluate on that fold's validation set, logit scoring; ~7 min training (412-414 s, train loss 0.084-0.088) + 1 min evaluation each, 9 min per job on an A100.
- Accuracy per fold, LoRA fixed vs Qwen 0-shot (same reviews), paired bootstrap difference [95% CI]: fold 0 0.9456 vs 0.9125 +3.31 [+2.67, +3.96]; fold 1 0.9434 vs 0.9187 +2.47 [+1.85, +3.11]; fold 2 0.9440 vs 0.9120 +3.19 [+2.53, +3.84]; fold 3 0.9464 vs 0.9143 +3.21 [+2.59, +3.88]; fold 4 0.9448 vs 0.9173 +2.75 [+2.11, +3.41]. **Mean over 5 folds: 0.9448 +- 0.0012 (std over folds) vs 0.9149 +- 0.0029, +2.99 points; every fold's CI excludes 0 and the +-1 point ROPE.** Fold-0 adapter on the IMDB test set: 0.9489, consistent with CV (0.945); no CV optimism, as expected for a method with no selection on the folds.
- **Limitation, updated:** five folds but still **one seed per fold (seed 0)** and one hyperparameter configuration (carried over from P's sweep on the flawed setup, not re-tuned); the +-0.0012 is the spread over folds, not over training seeds. No rank / learning-rate / epochs sweep on the fixed setup. Slide line: "LoRA fixed: 5 folds x 1 seed, +3.0 points over 0-shot in every fold; hyperparameters not re-tuned; seed variance not measured."
- Park's own evals of the same adapter (`ev-r8fix`, `ev-fix-yelp`, in `~/nlp1-part3`) agree with ours: fold-0 500-review sample 0.950, Yelp 0.962 (mine 0.962).

## Blog / slides snippets

- TODO(blog): why a letter instead of a label word.
- TODO(blog): how invalid outputs are counted and retried.
- TODO(blog): AI-usage note (Claude Code helped write the setup code; all choices reviewed by A).
