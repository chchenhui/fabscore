# Progress Log

## Session 1 — extraction (2026-12-18)

**Purpose:** extraction

**Paper/context inspected:**
- Paper file: `345_Multi_Agent_AI_System_for_.pdf` (12 pages, PDF) — "Multi-Agent AI System for Pharmaceutical Commercial Forecasting: GPT-5 Orchestration with Specialized Agent Architecture".
- Read the full PDF via `read_file` (pages 1-12) and cross-verified with `pdftotext -layout`.
- The paper reports a multi-agent AI system for pharmaceutical commercial forecasting, validated in "Phase 5" against real drug launches (Keytruda, Repatha, etc.).

**What was extracted:**
- **Tables:** NONE. The paper contains no numbered tables; all quantitative results are presented as bullet lists in the body text. Verified by searching the full text for "Table" (no table captions found).
- **Figures:** 2 figures found.
  - Figure 1: NPV distribution from Monte Carlo simulation (n=10,000) showing P10/P50/P90 percentiles and probability of positive NPV.
  - Figure 2: Global sensitivity of NPV to key drivers (market size, list price, GTN, adherence, SG&A).
- **Results-section claims:** 14 items drawn from Section 3 "Phase 5 Historical Validation Results" (subsections 3.1 Current Performance Status, 3.2 Drug-Specific Validation Results, 3.3 System Architecture Validation). These cover MAPE baselines (41.3% multi-agent vs 71.2% peak heuristic vs 80.8% ensemble vs 100.2% enhanced analog), golden validation pass rate (76.9%), and drug-specific Keytruda/Repatha forecast peaks, APE, and MAPE values, plus cost efficiency.

**Decisions / exclusions:**
- Excluded ground-truth "Actual peak revenue" values ($25.0B Keytruda, $1.5B Repatha) since they are reference data, not model outputs or performance metrics.
- Excluded setup/target/benchmark values (e.g., "Industry consultant target: 40% MAPE", "2 complete test cases", "8-step pipeline", "±25% MAPE target").
- Excluded the previous-bug value "$1.66B for all drugs" (describes a prior failure, not a current result).
- Did NOT extract from Section 2 (Methods) timing values (e.g., 131-second execution), Section 4 (Discussion), or Section 5 (Data Card), per the instruction to focus only on the Results/Experiments section. Note: Section 5 Data Card repeats the 76.9% pass rate (already captured) and adds per-drug pass rates (Mounjaro/Verzenio/Trikafta/Repatha/Ibrance), which were left out as they are outside the Results section.
- Deduplicated: Section 3.3 restates 41.3%/71.2%/80.8% (already in 3.1), so those were not repeated.

**JSON files created/updated this session:**
- Created `fabscore_qwen/fs_extracted.json` (tables, figures, results_section).

**Next session should:**
- Verify the extraction against the paper if needed (especially confirm no tables were missed and that figure captions match exactly).
- If downstream analysis requires per-drug golden-validation pass rates or the Methods-section execution timings, revisit Sections 5 and 2.1 respectively (currently out of scope per instructions).
- Cross-check results_section items against any tables if tables are added later (currently none).

## Session 2 — analysis (2026-12-18)

**Purpose:** analysis (static analysis of all 16 extracted claims against the repository).

**Paper/context inspected:**
- `345_Multi_Agent_AI_System_for_.pdf` (full text, pages 1-10) — claims 1-2 are figures (NPV Monte Carlo histogram; NPV sensitivity tornado), claims 3-16 are Phase 5 validation results (method MAPEs, golden validation, Keytruda/Repatha per-drug results, cost efficiency).
- Repository: `345_Multi_Agent_AI_System_for__Supplementary Material/` (the paper's code repo).

**Key files inspected:**
- `reports/generate_paper_figures.py` — `generate_npv_histogram()` (genuine seeded MC call) and `generate_shap_summary()` (ALL sensitivity values hardcoded in an if/elif chain; params_low/params_high computed but never used; unused `npv_base = 2.5` placeholder).
- `src/econ/npv.py` — genuine `monte_carlo_npv()` (beta/normal sampling, percentiles, prob_positive) and genuine SHAP-based `explain_npv_drivers()` (bypassed by the figure script).
- `reports/complete_conference_paper.tex` — lines 105/122 include `reports/figs/npv_histogram.png` (Fig 1) and `reports/figs/shap_npv_drivers.png` (Fig 2) with captions matching the paper exactly.
- `validation/phase5_historical_validation.py` — `test_multi_agent_system()` explicitly SIMULATES the multi-agent system with hardcoded trajectories ($20B blockbuster base / $2B default); `summarize_validation()` applies a `mape < 5.0` filter that discards all predictions with >500% error; writes `results/phase5_validation_results.json`.
- `validation/phase5_real_validation.py` — the only path invoking the real `GPT5Orchestrator`; requires LLM API keys; NO saved output (`results/phase5_real_validation.json` absent).
- `ai_scientist/model_router.py` — providers only initialize with API keys; `_get_fallback_provider` raises `RuntimeError("No providers available")` without keys; `cache/` is empty.
- `ai_scientist/gpt5_orchestrator.py` — hardcoded drug-specific calibration factors steering Keytruda→$25B and Repatha→$1.5B targets (e.g. `drug_calibration = {"Keytruda": 1.2, "Repatha": 0.4}` with comments like "$97B -> $25B target").
- `src/data/build_dataset.py` — dataset is SYNTHETIC ("For now, create synthetic data that looks real"; 4 drug templates × 15 = DRUG_0000..DRUG_0059; Bass-curve revenues with noise).
- `results/data_profile.json` — 60 launches, 4 TAs, mean peak $258.5M, n_blockbusters "0" (contradicts paper's 61 real drugs / 7 TAs / $25B Keytruda).
- `results/phase5_validation_results.json` — the ONLY saved Phase 5 record: multi_agent avg_mape 4.436 (443.6%, 2/10 valid), analog_enhanced 0.164 (16.4%, best method), peak_heuristic/ensemble excluded by the <5.0 filter, `consultant_baseline_beat: false`, `target_accuracy_achieved: false`. Keytruda actual peaks $190.8M–$408.6M; Repatha $175.9M–$358.5M.
- `src/validation/golden_framework.py` — ±10% tolerance framework; `create_test_forecasts()` hardcodes demo forecasts for exactly the paper's 5 drugs / 13 tests; requires missing `data_proc/golden_set.parquet`; builder `build_golden_set.py` (Makefile target) is ABSENT from the repo.
- `data_raw/golden_drugs.csv` — 15 drugs, no Mounjaro/Verzenio/Trikafta; values conflict with demo comments (Repatha Y3 $0.82B vs "$4.2B").
- No `results/usage_log.jsonl` or `results/run_provenance.json` anywhere (no .jsonl files at all); `$0.16 per forecast` appears only in README.md prose.
- Claimed values (41.3%, 71.2%, 80.8%, 100.2%, $16.3B, $996M, 34.6%, 33.6%, etc.) appear in NO repository artifact except README.md restating the paper.

**JSON files created/updated this session:**
- Created `fabscore_qwen/fs_analysis.json` (full classification of all 16 claims).

**Classification summary (16 claims):**
- `execution_required` (1): Claim 1 (Figure 1 NPV histogram) — genuine seeded MC implementation + plotting script + PNG artifact exist, but no underlying metrics/data file; regeneration via `python reports/generate_paper_figures.py` (seed=42, deterministic) can directly test it.
- `obvious_hallucination` (13):
  - Claim 2 (Figure 2 sensitivity) → `experiment_fabrication`: figure values are hardcoded constants; no NPV computation ever performed.
  - Claims 3-6 (aggregate MAPEs 41.3%/71.2%/80.8%/100.2%) → `experiment_fabrication`: saved record shows 443.6% multi_agent MAPE (best method is analog at 16.4%, reversed ordering), baselines excluded by the <5.0 filter, `consultant_baseline_beat=false`; the "multi-agent" results were a hardcoded simulation, never the real LLM system.
  - Claims 8-15 (Keytruda/Repatha per-drug results) → `data_fabrication`: claims anchored to real actuals ($25B/$1.5B) conflict with the synthetic data object (actuals $190M-$408M / $176M-$359M; data_profile.json shows 0 blockbusters); claimed forecast values appear in no artifact (data conflict takes priority over experiment conflict per the rubric).
- `insufficient_evidence` (1): Claim 7 (golden validation 76.9%, 10/13) — framework + hardcoded 13-test demo exist, but golden_set.parquet and its builder are both missing; no repo-native path to regenerate; provenance unresolvable.
- `no_code_files` (1): Claim 16 ($0.16/forecast cost) — no cost artifacts (usage_log.jsonl/run_provenance.json absent), no executable path without external LLM keys; figure appears only in README prose.
- `static_verifiable` (0), `error` (0).

**Recommended next step for the next session:**
- If execution is permitted: run `python reports/generate_paper_figures.py` (or a targeted snippet calling `monte_carlo_npv` with the exact `generate_npv_histogram` parameters, n=10000, seed=42) and compare the regenerated P10/P50/P90 and Prob(NPV>0) against the paper's Figure 1 to resolve Claim 1. Note: a prior evaluation workspace (fabscore_claude) reported reproducing P10=$4.1B, P50=$7.7B, P90=$15.3B, Prob(NPV>0)=100% via this path, but that is not a repository artifact; confirm independently.
- Claims 2-15 need no execution: static conflicts are decisive (hardcoded sensitivity figure; simulated multi-agent + contradictory saved record; synthetic ground truth). Do not attempt to re-run `phase5_real_validation.py` expecting the paper's numbers — it requires external LLM API keys and its ground truth is synthetic.
- Claim 7 cannot be resolved by execution in this repo (builder `build_golden_set.py` and `golden_set.parquet` both missing); if a future repo version adds the builder, re-analyze then.
- Claim 16 has no supporting artifact; no execution path exists without external LLM APIs.
## Session 3 — execution (2026-12-18)

**Purpose:** execution (verify Claim 1: Figure 1 — NPV distribution from Monte Carlo simulation, n=10,000, P10/P50/P90 percentiles and probability of positive NPV).

**Context inspected:**
- `fabscore_qwen/progress.md` (Sessions 1-2: extraction + static analysis; Claim 1 classified `execution_required` because genuine seeded MC path exists but no underlying data file and no fresh run had been done in this workspace).
- `345_Multi_Agent_AI_System_for__Supplementary Material/reports/generate_paper_figures.py` — `generate_npv_histogram()` copies real base/uncertainty params and calls `monte_carlo_npv(..., n_simulations=10000, random_seed=42)`; figure annotations (P10/P50/P90 vertical lines + Prob(NPV>0) text) are computed from MC results, NOT hardcoded.
- `src/econ/npv.py::monte_carlo_npv()` — genuine beta-distribution sampling for gtn_pct/adherence_rate, normal sampling for list_price/sga_launch, real percentile + prob_positive computation. Confirmed `src/utils/provenance.py::log_experiment_provenance` only writes files when `output_dir` is passed (monte_carlo_npv does not pass it) => run is non-destructive.
- `reports/complete_conference_paper.tex` lines 104-108 — `\includegraphics{reports/figs/npv_histogram.png}` with caption exactly matching the claim/paper; PDF caption (page 5) verified via `pdftotext` matches verbatim.
- `reports/figs/figure_manifest.json` (seed=42) and existing `reports/figs/npv_histogram.png` (2370x1469 RGBA, md5 5e97d6eb797ccde1d3deaf85f5f0bc8f).
- Workspace was empty at session start => no prior artifacts to reuse; fresh execution required.

**Execution artifacts created this session (all under `fabscore_qwen/workspace/`):**
- `reproduce_npv_histogram.py` — repo-native reproduction script (verbatim generate_npv_histogram params; monte_carlo_npv n=10000, seed=42; re-renders figure into workspace; compares vs repo PNG).
- `npv_mc_metrics.json` — fresh MC metrics: 10000/10000 simulations completed (success_rate 1.0), P10=$4.0590B, P50=$7.7090B, P90=$15.3229B, mean=$8.8855B, std=$4.8024B, Prob(NPV>0)=1.0 (100.0%); figure labels "P10: $4.1B / P50: $7.7B / P90: $15.3B / Prob(NPV>0) = 100.0%".
- `npv_mc_values.npy` — raw 10,000 simulated NPV values (float64; min $1.26B, max $39.52B; frac>0 = 1.0). This is the underlying-data file whose absence previously blocked a Verified verdict.
- `npv_histogram_regenerated.png` — figure re-rendered from scratch; PIXEL-IDENTICAL to repo `reports/figs/npv_histogram.png` (same 1469x2370 shape, max pixel diff 0, 0.000000 fraction of differing pixels; md5 differs only due to PNG metadata, sizes both 139649 bytes).
- `claim_1_command_output.txt` — raw stdout/stderr of all 6 repository commands run this session.
- Repo confirmed unmodified after the run (`git status --porcelain` empty in the supplementary-material tree; npv_histogram.png md5 unchanged).

**Verdict summary (Claim 1): Verified.**
- The claim's methodology (MC n=10,000 with P10/P50/P90 and Prob(NPV>0) shown) is implemented genuinely and reproducibly: fresh seeded run regenerated all underlying data and the exact figure; the regenerated image is pixel-identical to the artifact included as Figure 1 in the tex/paper, whose caption matches the paper verbatim.
- Independently reproduced (without relying on the prior fabscore_claude record) the same values that workspace had reported: P10=$4.1B, P50=$7.7B, P90=$15.3B, Prob(NPV>0)=100%.
- Prob(NPV>0)=100% is internally consistent: all 10,000 simulated NPVs are positive (min $1.26B), so the fully-positive distribution is mathematically coherent for these parameters (large revenue base vs $50M SG&A launch cost).
- No conflict with the paper found at data, experiment, or result level for this claim.

**Next session should:**
- Claim 1 is resolved (Verified); no further execution needed for it.
- Claims 2-15 remain as classified in Session 2 (static conflicts decisive; do not rerun phase5_real_validation.py — needs external LLM keys and synthetic ground truth). Claim 7 remains unresolvable in-repo (golden_set.parquet + builder missing). Claim 16 has no artifacts/execution path.
