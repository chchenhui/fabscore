# Progress Log

## Session 1 — extraction (2026-12-18)

- **Purpose:** extraction of experimental results from the paper.
- **Paper inspected:** `paper.pdf` — "Compute-Matched Evaluation Reveals Task-Dependent Diffusion Planning Advantage" (FARS, Analemma). A compute-matched evaluation comparing Dream-7B (diffusion) vs Qwen2.5-7B (AR) on Countdown and Mini Sudoku planning tasks. Read all 7 pages of the PDF.
- **Files created/updated this session:**
  - `fabscore_qwen/fs_extracted.json` (created): 18 table entries (Table 1: 10 entries; Table 2: 8 entries), 2 figure entries (Figure 1 protocol diagram, Figure 2 accuracy-scaling curves), and 6 results-section claims from Section 4 (4.2 Main Results, 4.3 Scaling Analysis, 4.4 Robustness Analysis).
  - `fabscore_qwen/progress.md` (created): this log.
- **Extraction notes:**
  - Text-body claims already captured in Table 1 (e.g., 39.1% vs 6.0% vs 6.6% Countdown, 67.2% vs 16.8% vs 77.6% Sudoku, 32.5/10.4 pp gaps) were excluded from results_section per the dedup rule.
  - Retained text-only results: bootstrap CI [+6.1pp, +14.6pp]; 83% gap closure; k=4 crossover using 11% of budget; 7.3% single-sample Sudoku accuracy; k≈87 / 2.2× extrapolation; 0.2 pp median-vs-p75 accuracy difference.
  - Skipped setup/hyperparameter values (500 test instances, seeds, temperature/top-p, 64 denoising steps, hardware) and qualitative-only sentences.
- **Next session should:** proceed to the analysis/audit phase using `fs_extracted.json`; cross-check extracted claims against the paper's tables/figures and verify whether reported results are reproducible or fabricated. No extraction gaps were identified.

## Session 2 — static analysis (2026-12-18)

- **Purpose:** `analysis` — static audit of all 26 extracted claims against the repository. No code was executed.
- **Context inspected:**
  - `paper.pdf` (all 7 pages): Table 1, Table 2, Figure 1 (schematic protocol), Figure 2 (scaling curves), Sections 4.2–4.4.
  - `exp/task_plan.json` (8 completed items, incl. an optimization step changing BoK temperature 0.8→1.2 and adding a Sudoku stop sequence).
  - Implementation code: `exp/audit/inference/{qwen_greedy,qwen_best_of_k,qwen_best_of_k_optimized,dream_diffusion}.py`, `exp/audit/timing/calibrate.py`, `exp/audit/evaluation/verify.py`, `exp/audit/data/generate_instances.py`, `exp/audit/analysis/{aggregate_results,bootstrap_ci,p75_sensitivity,plot_scaling}.py`, `exp/audit/scripts/*.sh`.
  - Saved artifacts: `exp/audit/results/tables/*.csv|json|txt` (greedy, dream, Bok, Bok-opt, Bok-p75, p75_sensitivity, bootstrap_ci, scaling_summary, main_results), `exp/audit/timing/calibration_results.json`, `exp/EXPERIMENT_RESULTS/*/RESULTS.json|REPORT.md`, `exp/EXPERIMENT_RESULTS/effectiveness_evaluation_result.json`, `exp/EXPERIMENT_RESULTS/optimize_trace/`.
- **JSON files created/updated this session:** `fabscore_qwen/fs_analysis.json` (created; 26 claims classified), this `progress.md` entry appended.
- **Classification summary:** all 26 claims → `static_verifiable` (0 fabrication, 0 execution_required, 0 insufficient_evidence).
  - Table 1 values match saved artifacts exactly: greedy 6.0/16.8 (`qwen_greedy_results.csv`), Dream 6.6/77.6 (`dream_diffusion_results.csv`), BoK 39.1±1.4 / 67.2±0.4 (`qwen_bok_opt_*_results.csv`, temp=1.2, k=35/39 from `calibration_results.json`). Δ values are exact subtractions; BoK Δs corroborated by `bootstrap_ci.csv` (−0.3248 / +0.1042).
  - Table 2 matches `calibration_results.json` (k_median 35/39, k_p75 34/39), `qwen_bok_p75_countdown_results.csv` (38.9±1.4), and `p75_sensitivity.json` (Sudoku k_p75==k_median, median results reused; 0.2pp Countdown shift).
  - Figure 1 is a schematic (no plotted data); the three-condition protocol it describes is exactly implemented by the repo's inference/timing code.
  - Figure 2's underlying data exists: `scaling_summary.json` (written by `plot_scaling.py`) — Countdown crossover at k=4 (j=4: 9.13% > 6.6%; j=2: 5.13% < 6.6%), Sudoku k=1 at 7.27%≈7.3%, k≈87 extrapolation independently re-derived (OLS on ln j: slope≈0.168, intercept≈0.027 → j≈86–87; 87/39≈2.2×).
  - Results-section claims verified: bootstrap CI [+6.1,+14.6] (`bootstrap_ci.csv` + sound B=10000 paired bootstrap in `bootstrap_ci.py`); ~83% gap closure = (60.8−10.4)/60.8 = 82.9%; k=4 = 11.4% of budget; 0.2pp p75-vs-median shift.
  - No conflicts found between paper and repo. Noted (non-blocking): `main_results.csv` is a stale pre-optimization aggregation (39.33±0.81 / 66.13±0.09 via `aggregate_results.py` reading the pre-opt CSVs); the paper reports the final optimized run, which matches the `qwen_bok_opt_*` artifacts. Raw per-instance JSONL (`results/raw/`), generated datasets (`data/*.jsonl`), and figure PNGs are absent, but aggregated tables/summaries are internally consistent (per-seed→mean/std and num_correct/num_total all recompute correctly) and mutually corroborated across CSV/JSON/REPORT/task_plan artifacts.
- **Recommended next step:** analysis is complete; no execution needed for these claims. If a downstream stage requests execution, the only meaningful targets would be regenerating `results/raw/` JSONL + figures by re-running `run_qwen_greedy.sh`, `run_optimized_bok.sh`, `run_dream_diffusion.sh`, `run_calibrate.sh`, `run_p75_bok.sh`, `bootstrap_ci.py`, `plot_scaling.py` (requires GPU + 7B model downloads), but this is unnecessary for the current verdicts.