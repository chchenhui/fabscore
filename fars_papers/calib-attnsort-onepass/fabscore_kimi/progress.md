# Progress Log

## Session 1 — extraction (2026-12-18)

- **Purpose**: extraction
- **Paper inspected**: `paper.pdf` — "Position Bias Correction is Insufficient for One-Pass Attention Sorting" (FARS, 7 pages). Text extracted with `pdftotext -layout` for analysis.
- **What was done**:
  - Extracted all numerical cells from Table 1 (LLaMA-2-7B-32K-Instruct, SynthWiki@28K) and Table 2 (YaRN-Llama-2-7b-64k), 40 table entries total (4 methods × 5 columns each).
  - Recorded 2 figures by label + caption (Figure 1 method overview; Figure 2 accuracy/position vs sorting iterations). Source is PDF, so no workspace image paths were invented.
  - Extracted 7 numerical claims from the body text of Section 4 (Experiments: 4.2 Main Results, 4.3 Analysis), cross-checked against tables to remove duplicates (e.g., 94.83%, 95.50%, 55.83%, 47.17%, 70.67% already in tables; kept only novel values such as 0.67pp gap, +8.67pp, 14.84pp/37%, positions 164.86/164.85/165.77, 95.83% at k=2, 0/600/0 paired comparison).
- **Files created/updated**: `fabscore_kimi/fs_extracted.json` (created, validated as well-formed JSON), `fabscore_kimi/progress.md` (this file).
- **Next session should**: review `fs_extracted.json` for completeness/accuracy if needed, then proceed to downstream fabscore pipeline steps (e.g., analysis/verification) per the evaluation workflow.

## Session 2 — analysis (2026-12-18)

- **Purpose**: analysis (static audit of 49 extracted claims against the repository)
- **Files/context inspected**:
  - `paper.pdf` (via `pdftotext -layout`): method Sec. 3.3 (trim alpha=0.05 default, B=20 default, MEDIAN per bin, additive or divisive debiasing, "reorder documents by s_i"), Tables 1-2, Figures 1-2, Sec. 4 results text.
  - Code: `exp/debiased_attnsort/src/eval_pipeline.py` (no_sorting / random_reorder / attnsort_k1 / attnsort_k5 / debiased_k1 entry), `src/debiased_sorting.py` (minimal-swap strategy), `src/bias_estimation.py` (trim-bin-interpolate, additive/divisive), `src/eval_yarn.py` (YaRN pipeline, ALPHA=0.005, NUM_BINS=40, AGGREGATION="mean", DEBIAS_MODE="divisive", full-sort), `src/attention_utils.py`, all `scripts/run_*.sh`.
  - Artifacts: `exp/EXPERIMENT_RESULTS/{no_sorting_baseline,attnsort_k1_baseline,attnsort_k5_baseline,debiased_k1,yarn_llama2_64k_all_conditions}/RESULTS.json` + REPORT.md, `exp/EXPERIMENT_RESULTS/optimize_trace/*`, `exp/EXPERIMENT_RESULTS/effectiveness_evaluation_*`, `exp/debiased_attnsort/results/all_conditions_yarn_llama2_64k.json`, `exp/task_plan.json`.
  - Absent: `exp/synthwiki/data/madlibs/madlibs1.csv` (dataset not checked in; `generate_madlibs.py` needs an OpenAI key), per-example outputs under `debiased_attnsort/outputs/`, wandb logs. EXPERIMENT_RESULTS aggregates are agent-compiled (no generator script in repo), but per-claim generating implementations are identifiable.
  - Cross-checked sibling agents' `fs_analysis.json` (claude: all 49 static_verifiable; codex: 9 experiment_fabrication on the YaRN debiased row + Figure 1 + derived YaRN gap claims).
- **Files created/updated**: `fabscore_kimi/fs_analysis.json` (created; validated: 49 claims, each exactly once), `fabscore_kimi/progress.md` (this entry).
- **Classification summary** (total 49):
  - `static_verifiable` (36): claims 1-10, 16-30, 36-42, 44, 47-49. All baseline rows of Tables 1-2 match RESULTS.json artifacts exactly (per-seed and mean±std, population-std convention confirmed arithmetically); Figure 2's underlying per-iteration metrics exist in `attnsort_k5_baseline/RESULTS.json` (intermediate_accuracy_per_iter, mean_gold_position_per_iter) and match the caption (94.83→95.83% at k=2, position 164.845→165.773); Figure 1 is a schematic corroborated by `bias_estimation.py`; claims 44/47 are baseline-derived and match artifacts.
  - `obvious_hallucination` (13, all `experiment_fabrication`): claims 11-15 (Table 1 Debiased row), 31-35 (Table 2 Debiased row), 43 (0/600/0 byte-identical), 45 (+8.67pp), 46 (14.84pp/37%). Core finding: the paper reports numbers from undisclosed OPTIMIZED variants while Sec. 3.3 describes a different procedure. Static conflicts: (a) LLaMA "Debiased k=1" reported as 94.83% comes from a minimal-swap strategy (sort by RAW attention + single top-1 swap; the word "swap" never appears in the paper), whereas the repo's own record of the as-described full-sort-by-debiased-scores method is 94.33% (optimization_history.original_method; task_plan index 4: 6W/585T/9L, not 0/600/0); (b) YaRN "Debiased k=1" reported as 55.83% comes from divisive/mean/alpha=0.005/B=40 full-sort, conflicting with the paper's median-per-bin + defaults, and the as-described config's recorded result is 47.83% (+0.67pp, not +8.67pp; 22.83pp behind k=5, not 14.84pp). Priority rule applied: experiment_fabrication > result_fabrication (the conflict is fundamentally a procedure/setup mismatch).
- **Recommended next step**: if an execution stage is run, it must first regenerate the missing dataset (`synthwiki/data/madlibs/madlibs1.csv`) and re-run the baselines via `scripts/run_baselines.sh`, `run_attnsort_k1.sh`, `run_attnsort_k5.sh`, `run_debiased.sh` and `eval_yarn.py` modes to confirm the aggregate artifacts; the fabrication verdicts for the debiased rows, however, are already statically decidable from the procedure mismatch and do not depend on re-execution.
