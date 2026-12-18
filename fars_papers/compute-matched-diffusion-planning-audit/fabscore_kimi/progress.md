# Progress Log

## Session: extraction (2026-07-26)

- **Purpose**: extraction
- **Paper inspected**: `paper.pdf` — "Compute-Matched Evaluation Reveals Task-Dependent Diffusion Planning Advantage" (FARS / Analemma). 7-page PDF; full text extracted via `pdftotext -layout`. Paper compares Dream-7B (diffusion) vs Qwen2.5-7B (AR) on Countdown and Mini Sudoku under a compute-matched best-of-k protocol.
- **Files created/updated**:
  - `fabscore_kimi/fs_extracted.json` — extracted results:
    - `tables`: 18 entries covering all cells of Table 1 (main compute-matched comparison) and Table 2 (robustness to timing estimator).
    - `figures`: 2 entries — Figure 1 (evaluation protocol diagram) and Figure 2 (accuracy scaling vs k), recorded by PDF figure label + caption.
    - `results_section`: 6 claims from Sections 4.2–4.4 (95% CI [+6.1pp, +14.6pp]; AR best-of-k closes ~83% of gap; Qwen surpasses Dream at k=4 using 11% of budget; Sudoku AR scaling 7.3% (k=1) → 67.2% (k=39); extrapolated crossover k≈87 = 2.2× budget; p75 estimator 0.2pp accuracy difference). Values already present in tables (39.1%, 6.6%, 6.0%, 67.2%, 16.8%, 77.6%, +32.5pp, −10.4pp) were excluded from results_section per dedup rules; setup/hyperparameter values (500 test instances, 50 calibration instances, seeds, temperatures, 64 denoising steps, 8-shot) were excluded.
- **Next session should do**: verify extraction against the paper (audit/analysis step), e.g. cross-check table values and confirm no body-text numerical results were missed; produce `fs_analysis.json` / `fs_summary.json` if following the same pipeline as the other fabscore_* directories.

## Session: analysis (2026-07-26)

- **Purpose**: analysis (static audit of 26 extracted claims against the repository; no code executed)
- **Files/context inspected**:
  - `paper.pdf` (full text via `pdftotext -layout`): Tables 1–2, Figures 1–2, Sections 3–4.
  - Code: `exp/audit/inference/{qwen_greedy,qwen_best_of_k,qwen_best_of_k_optimized,dream_diffusion}.py`, `exp/audit/evaluation/verify.py`, `exp/audit/timing/calibrate.py`, `exp/audit/data/generate_instances.py`, `exp/audit/analysis/{aggregate_results,plot_scaling,p75_sensitivity,bootstrap_ci}.py`, `exp/audit/scripts/*.sh`.
  - Artifacts: `exp/audit/results/tables/*.csv|json|txt` (qwen_greedy, dream_diffusion, qwen_bok, qwen_bok_opt, qwen_bok_p75, p75_sensitivity, bootstrap_ci, scaling_summary, scaling_analysis_notes, sweeps), `exp/audit/timing/calibration_results.json`, `exp/EXPERIMENT_RESULTS/**` (RESULTS.json, REPORT.md, optimize_trace, effectiveness evaluation).
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (new; all 26 claims classified).
- **Key findings**:
  - All 26 claims classified `static_verifiable`. Every Table 1/Table 2 cell matches a repo artifact exactly: greedy 6.0%/16.8% (`qwen_greedy_results.csv`), Dream 6.6%/77.6% (`dream_diffusion_results.csv`), BoK 39.1±1.4 (k=35) / 67.2±0.4 (k=39) (`qwen_bok_opt_*_results.csv`, temp 1.2 = paper's stated config), Table 2 p75 values (`p75_sensitivity.csv`, `qwen_bok_p75_countdown_results.csv`, `calibration_results.json` k=35/34/39/39).
  - Results-section claims verified arithmetically/statically: CI [+6.1,+14.6] = `bootstrap_ci.csv` [0.0613, 0.1460]; 83% gap closure = 50.4/60.8; k=4 crossover (j=4 mean 9.13% > 6.6%) and 11% budget in `scaling_summary.json`; 7.3%→67.2% and k≈87 (log-linear fit 0.168·ln j+0.027 → j=86.4; 87/39=2.2×) in `scaling_summary.json`/`scaling_analysis_notes.txt`; 0.2pp p75 difference (0.391 vs 0.3893) in `p75_sensitivity.json`.
  - Noted caveats (not fabrication): (1) `main_results.csv`/`qwen_bok_*_results.csv` contain a stale pre-optimization BoK run (temp 0.8: 39.33±0.81, 66.13±0.09) that conflicts with the paper, but `optimize_trace/iteration_0/RESULTS.json` documents it as superseded by the temp-1.2 optimized run the paper reports — paper numbers map to the run matching its own stated config. (2) `p75_sensitivity.py` hardcodes median-k accuracies in `KNOWN_RESULTS`, but the hardcoded values exactly match independently computed `scaling_summary.json`/`qwen_bok_opt` CSVs. (3) `results/raw/` per-instance JSONL and `results/figures/` PNGs are absent; aggregate CSV/JSON artifacts are present and internally consistent (per-seed means/stds check out). (4) Temperature 1.2 was selected via a calibration-set sweep (`run_temp_sweep.sh`) not mentioned in the paper — methodological omission only.
- **Classification summary**: 26 static_verifiable; 0 no_code_files / obvious_hallucination / insufficient_evidence / execution_required / error.
- **Recommended next step**: execution stage (if run) should regenerate `results/raw/` via `exp/audit/scripts/run_qwen_greedy.sh`, `run_dream_diffusion.sh`, `run_optimized_bok.sh`, `run_p75_bok.sh` (requires GPU + Qwen2.5-7B/Dream-v0-Base-7B weights) and re-run `analysis/plot_scaling.py` + `bootstrap_ci.py` to confirm the aggregate CSVs from per-instance data; otherwise proceed to summary generation from `fs_analysis.json`.
