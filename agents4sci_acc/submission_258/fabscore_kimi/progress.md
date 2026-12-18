# Progress Log

## Session: extraction (2026-07-26)

- **Session purpose**: extraction
- **Paper/context inspected**: `258_Green_by_Design_Energy_Gui.pdf` — "Green by Design: Energy-Guided Reranking of LLM-Generated Programs". Full text extracted with `pdftotext -layout`. Sections reviewed: Results (Section 5: Energy Efficiency Gains, Runtime Trade-offs), Table 2 (aggregate performance), Figures 1–2, plus Experiment section (Section 4) and Table 1 (setup details — excluded as experimental setup, not results).
- **JSON files created/updated**:
  - `fabscore_kimi/fs_extracted.json` — extracted results:
    - 6 table entries from Table 2 (energy savings vs Top-1 and Best-Time, runtime penalty; average/median). Table 1 skipped (setup only).
    - 2 figure entries: Figure 1 (pipeline overview), Figure 2 (runtime penalty / energy savings distributions).
    - 8 results_section claims from Section 5 body text: >98% energy reduction for Matrix Multiplication at largest scale; 11.49% Array Sum improvement; p < 0.001 (Top-1) and p = 0.0039 (Best-Time) Wilcoxon significance; CV of 8.62% (runtime) and 10.75% (energy); ~0.023 s largest runtime penalty (JSON Parsing); 3/10 tasks (30%) retaining same optimal variant across scales.
    - Deduplication: values already in Table 2 (44.69%, 39.05%, 1.86%, 0.00 median, 0.0012 s mean, 0.0000 s median) were NOT repeated in results_section. Abstract/Discussion/Conclusion restatements excluded (out of Results section scope).
- **Next session should**: verify extraction completeness/accuracy if needed, then proceed to analysis/fabricated-summary stages consistent with other fabscore_* folders (e.g., fs_analysis.json, fs_summary.json).

## Session: analysis (2026-07-26)

- **Session purpose**: analysis (static analysis only; no experiments run — only read artifacts and recomputed statistics from existing CSVs for verification).
- **Files/context inspected**:
  - Paper `258_Green_by_Design_Energy_Gui.pdf` (full text via `pdftotext -layout`): Sections 3-5, Tables 1-2, Figures 1-2.
  - Repo `Agent4Sci--energy-llm-study-main/`: full file tree (phase2 candidate generation + filter logs, phase3 measurement raw_runs/results/metadata/aggregates incl. rerun_t3 and rerun_t10, phase4 reranking analysis, phase5 evaluation outputs, scripts, docs).
  - Key artifacts: `phase5_evaluation/phase5_evaluation/aggregate_summary_stats.csv`, `evaluation_summary_report.txt`, `task_level_summary.csv`, `case_studies.csv`, `energy_savings_distribution.png`, `runtime_penalty_distribution.png`, `phase5_evaluation/phase4_analysis/detailed_selections.csv` (identical to `phase4_reranking/phase4_analysis/detailed_selections.csv`), `phase5_evaluation/phase5_evaluation.py`.
- **Verification performed (static recomputation from existing CSVs)**:
  - Table 2 values recomputed from `detailed_selections.csv`: sav vs Top-1 mean 44.6875% / median 39.0511%; sav vs Best-Time mean 1.8622% / median 0.0; runtime penalty mean 0.0012195 s / median 0.0 — all match paper (44.69/39.05/1.86/0.00/0.0012/0.0000) and `aggregate_summary_stats.csv`.
  - Wilcoxon (scipy, alternative='less', non-zero diffs): Top-1 n=29 p≈0.00000 (<0.001); Best-Time n=8 p=0.00391 — match claims 11-12.
  - CV recomputation replicating phase5_evaluation.py mtime-based file selection over outputs/phase3{,_rerun_t3,_rerun_t10}/results: runtime CV 0.0862, energy CV 0.1075 — match claims 13-14.
  - Ranking stability: 3 of 10 tasks have a single energy-guided candidate across scales — matches claim 16.
  - Matrix Multiplication @1e6 sav vs Top-1 = 0.982985 (>98%, claim 9); Array Sum @1e4 sav vs Best-Time = 0.114946 (11.49%, claim 10).
  - **Conflict found (claim 15)**: max runtime penalty vs Best-Time = 0.018544 s in 05_stable_sorting@1e6; JSON Parsing penalties are only 2.1e-5/0/2.0e-3 s. No artifact contains ~0.023 s JSON penalty; 0.023295 appears only as JSON's energy *savings* vs Best-Time @1e4. Repo PNG (runtime_penalty_distribution.png) axis maxes ~0.0185 s. Classified result_fabrication (mis-mapped value).
  - Figure 1: no image/diagram artifact or generation code anywhere in repo (paper admits Gemini image generation) — no_code_files.
  - Figure 2: both PNGs + underlying `detailed_selections.csv` + plotting code (phase5_evaluation.py:154-178) present; distributions match caption — static_verifiable.
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (16 claims: 14 static_verifiable, 1 obvious_hallucination/result_fabrication [claim 15], 1 no_code_files [claim 7/Figure 1]; 0 insufficient_evidence, 0 execution_required, 0 error).
- **Recommended next step**: proceed to summary stage (fs_summary.json). No execution phase needed for numeric claims — all verified statically; claim 15 stands as result_fabrication unless execution of the full phase3→phase5 pipeline is desired to triple-check the JSON Parsing penalty (expected to reproduce 0.0185 s max @ stable_sorting).
