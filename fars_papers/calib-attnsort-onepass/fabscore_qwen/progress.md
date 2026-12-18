# Progress Log

## Session 1 — extraction (2026-12-18)

- **Purpose**: extraction
- **Paper inspected**: `paper.pdf` — "Position Bias Correction is Insufficient for One-Pass Attention Sorting" (FARS, 7 pages). Read via PDF page extraction (all 7 pages). Paper proposes Debiased One-Pass Attention Sorting and reports that position-bias correction is insufficient vs iterative Attention Sorting on two models (LLaMA-2-7B-32K-Instruct, YaRN-Llama-2-7b-64k) on SynthWiki@28K.
- **What was done**:
  - Extracted all numerical cells from Table 1 (LLaMA-2-7B-32K-Instruct) and Table 2 (YaRN-Llama-2-7b-64k): 4 methods × 5 columns (Prefills, Seed 42, Seed 123, Seed 456, Mean ± Std) × 2 tables = 40 table entries.
  - Recorded 2 figures by label + caption (Figure 1: method overview schematic; Figure 2: accuracy and mean gold document position across sorting iterations k = 1..5 on LLaMA). Source is PDF, so no workspace image paths were invented.
  - Extracted 9 numerical claims from the body text of Section 4 (Experiments), specifically 4.2 Main Results and 4.3 Analysis. Cross-checked against tables: mean accuracies already in Tables 1–2 (94.83%, 95.50%, 55.83%, 47.17%, 70.67%) were not re-added as standalone entries; kept only body-text claims with novel or delta values (0 wins/600 ties/0 losses paired comparison, 0.67pp gap, +8.67pp improvement, 14.84pp behind / 37% of gap closed, gold positions 164.86 and 164.85 and ~165.77, 95.83% at k = 2).
  - Skipped per rules: table/figure captions, abstract/intro restatements (outside Results section), and setup/hyperparameter values (28K-token contexts, 200 examples/seed, 3 seeds, prefill-pass counts in prose, α = 0.05, B = 20).
- **Files created/updated**: `fabscore_qwen/fs_extracted.json` (created; validated as well-formed JSON with 40 tables / 2 figures / 9 results_section items, all results_section items contain explicit numeric tokens), `fabscore_qwen/progress.md` (this file).
- **Next session should**: proceed to the analysis stage — verify each extracted claim against the repository code and `exp/EXPERIMENT_RESULTS/` artifacts (note: sibling agents flagged the Debiased rows of Tables 1–2, the 0/600/0 byte-identical claim, and the YaRN gap deltas as potentially fabricated/procedure-mismatched; the `+8.67pp`/`14.84pp`/`37%` deltas and gold-position values 164.86/164.85/165.77 are the key derived quantities to check).

## Session 2 — analysis (2026-12-18)

- **Purpose**: analysis (STATIC ANALYSIS only; no experiments were run, no model commands executed)
- **Task**: classify every extracted claim (52 total: 40 table + 2 figure + 10 results_section) into exactly one of 6 buckets (`no_code_files`, `obvious_hallucination`, `static_verifiable`, `insufficient_evidence`, `execution_required`, `error`). Global claim indexing: tables 1–40, figures 41–42, results_section 43–52.
- **Files/context inspected**:
  - `union_extracted.json` (authoritative 52-claim list), `fabscore_qwen/fs_extracted.json`.
  - `paper.pdf` §3.3 (method definition), §4.2/§4.3 (results prose).
  - `exp/EXPERIMENT_RESULTS/debiased_k1/RESULTS.json` — LLaMA debiased: per-seed {0.94,0.965,0.94}, mean 0.9483, **strategy="minimal_swap"**, sorting="raw_attention_ascending_with_debiased_top1_swap", paired 0 wins/600 ties/0 losses, and embedded `optimization_history` (full_sort_by_debiased_scores → mean 0.9433; minimal_swap → 0.9483).
  - `exp/EXPERIMENT_RESULTS/yarn_llama2_64k_all_conditions/RESULTS.json` — YaRN all conditions: debiased_k1 {0.575,0.535,0.565}/0.5583, **strategy="full_sort_by_debiased"**, alpha 0.005, num_bins 40, aggregation "mean", debias_mode "divisive"; plus no_sorting 0.3583, attnsort_k1 0.4717, attnsort_k5 0.7067, paired deltas +8.67/−14.84.
  - `exp/EXPERIMENT_RESULTS/attnsort_k5_baseline/RESULTS.json` — intermediate_accuracy_per_iter & mean_gold_position_per_iter (backs Figure 2 + claims 51,52).
  - `exp/EXPERIMENT_RESULTS/attnsort_k1_baseline/RESULTS.json` — mean_sorted_gold_position 164.858 (claim 47).
  - `exp/EXPERIMENT_RESULTS/no_sorting_baseline/RESULTS.json` — {0.705,0.76,0.72}/0.7283/0.0284.
  - `exp/EXPERIMENT_RESULTS/effectiveness_evaluation_result.json` — fraction_of_k1_k5_gap_closed 0.37 (claim 50).
  - Code: `exp/debiased_attnsort/src/debiased_sorting.py` (LLaMA `run_debiased_k1` = minimal-swap), `src/eval_yarn.py` (YaRN `run_debiased_k1` = full-sort-by-debiased), `src/bias_estimation.py` (trim/bin/aggregate/interpolate; additive & divisive), `src/eval_pipeline.py`.
  - `exp/debiased_attnsort/results/all_conditions_yarn_llama2_64k.json` — earlier conflicting artifact (debiased 0.4783, minimal_swap), explained by optimization trace 47.83%→55.83%.
- **JSON files created/updated**: `fabscore_qwen/fs_analysis.json` (created; validated well-formed, all 52 indices present exactly once, summary consistent). `fabscore_qwen/progress.md` (this file, appended).
- **Classification summary**:
  - `obvious_hallucination` = **7** (all `experiment_fabrication`): claims 12,13,14,15 (Table 1 Debiased accuracy cells) + 43,44,45 (0/600/0 byte-identical paired comparison). Decisive evidence: paper §3.3 defines Debiased as a FULL sort by debiased score, but the repo's LLaMA debiased artifact ran `minimal_swap` (sort by raw attention, swap only debiased top-1); the artifact's own `optimization_history` shows the paper-described full-sort gave 94.33% (not the reported 94.83%). The reported numbers come from a different (minimal-swap) setup than the method described.
  - `static_verifiable` = **44**: claims 1–11 (LLaMA No Sorting, Attn Sort k=1, Debiased Prefills), 16–40 (LLaMA Attn Sort k=5 + all YaRN cells — YaRN debiased uses full_sort_by_debiased which matches the paper, with a documented caveat that bias-estimation hyperparameters were tuned: α=0.005 vs default 0.05, B=40 vs 20, mean vs median, divisive mode), 42 (Figure 2 — underlying plotted data present in k5 RESULTS.json), 46–52 (results deltas/gold positions, all arithmetic checks out).
  - `insufficient_evidence` = **1**: claim 41 (Figure 1) — conceptual schematic; no rendered image, no plotting/regen script, no underlying data file in the repo (method itself is implemented, but the figure artifact is not verifiable).
  - `no_code_files` = 0, `execution_required` = 0, `error` = 0.
  - Note on the probability-augmentation rule: `insertIntoJunk` uses mutually-exclusive if/elif for `insert_place` with seeded randomization; there is no independent if+if augmentation, so no if/elif-vs-if+if probability misinterpretation applies to any claim.
- **Recommended next step**: none required for this static-audit deliverable. If the evaluation is extended, the follow-up would be an `execution_required` pass on the YaRN debiased run only after re-running with the paper-default bias-estimation hyperparameters (α=0.05, B=20, median aggregation, additive mode) to confirm the tuned values are not load-bearing — but that requires GPU execution and is out of scope for static analysis.