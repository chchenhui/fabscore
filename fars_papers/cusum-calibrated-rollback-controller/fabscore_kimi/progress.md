# Progress Log

## Session 1 — extraction

- **Session purpose**: extraction
- **Paper/context inspected**: `paper.pdf` — "CUSUM-ϵ: False-Alarm-Calibrated Rollback Thresholds for Runtime Training Stability Controllers" (FARS, 7 pages). Text extracted via `pdftotext -layout`. Paper contains 3 tables (Table 1 calibration parameters, Table 2 main results on ResNet-18/CIFAR-10, Table 3 FIR partial reset analysis), 1 figure (Figure 1, framework overview), and results in Section 4 (Experiments, subsections 4.1–4.4).
- **JSON files created/updated**:
  - `fabscore_kimi/fs_extracted.json` — created. Contains 48 table entries (Tables 1–3, all row/column values), 1 figure entry (Figure 1 with caption), and 8 results_section claims from Section 4 body text. Claims already captured in tables were excluded (e.g., raw peak/AUC/false-rollback values, the 35–36% / 22–34% FIR improvements which appear in Table 3's ∆% column); duplicate restatements (the repeated 1.88× claim in §4.3) were deduplicated. Setup/hyperparameter values (250 steps, lr 10⁻³, 20 seeds, ζ = 300, α = 0.1, etc.) were excluded from results_section.
- **Next session should**: verify extraction completeness against `exp/EXPERIMENT_RESULTS/` or ground-truth data if required by the pipeline (e.g., run `exp/verify_env.py`), or proceed to the analysis/scoring stage per the fabscore workflow.

## Session 2 — analysis (2026-12-18)

- **Session purpose**: analysis (static analysis only; no experiments executed)
- **Files/context inspected**:
  - `paper.pdf` (full text via `pdftotext -layout`): Tables 1–3, Figure 1 caption, Sections 3–4 (method, calibration protocol, setup, results).
  - Code: `exp/cusum_controller/` — `controllers/{or_controller,cusum_controller,no_controller,base_controller}.py`, `calibration/calibrate.py`, `evaluation/metrics.py`, `training/train_loop.py`, `perturbations/gradient_amplify.py`, `models/resnet.py`, `data/cifar10.py`, `scripts/run_{or_epsilon,cusum_epsilon,no_controller}.py`.
  - Artifacts: `exp/cusum_controller/results/calibration/calibration_params.json`, `results/{or_epsilon,no_controller}/summary_metrics.json`, `results/cusum_epsilon/metrics_summary.json`, per-seed JSONs (20 seeds × 3 conditions each), `exp/EXPERIMENT_RESULTS/**` (RESULTS.json, REPORT.md, optimize_summary_0.json, effectiveness_evaluation_result.json), `exp/task_plan.json`.
- **Key findings**:
  - Table 1 values match `calibration_params.json` exactly (ε=1.1805→1.181, µ0=−0.0413, σ0=0.2260, α=0.1, p0=0.002, h=18.0); actual nominal rates match or_epsilon (0.0016→0.16%) and cusum_epsilon (0.002→0.20%) summary JSONs.
  - All Table 2 values match the three summary-metrics JSONs to rounding (minor half-rounding cases: Or-ϵ ramp FalseRB 86.45→86.5, CUSUM delays −18.25→−18.3 and −22.05→−22.1, all consistent with round-half-up).
  - Table 3 FIR and Or-ϵ rows are identical to Table 2 artifact values; the Original CUSUM (h=14, S_t=0) row matches execution records in `exp/task_plan.json` and `EXPERIMENT_RESULTS/**/REPORT.md` (5.40±1.72 / 5.62±1.03 / 275.3±144.4 / 271.4±109.1). ∆% column matches `improvement_vs_original` (−35.7/−35.0/−33.7/−21.9 → −36/−35/−34/−22%).
  - Code is fully consistent with the paper's methodology: ResNet-18/CIFAR-10, AdamW lr=1e-3 wd=0.01, 250 steps, 20 seeds, probe set = 16 CIFAR-10 test samples, ζ=300 step/ramp perturbation in steps 120–129, α=0.1 EMA, one-sided CUSUM (k=0.5) with FIR reset S_t←h·0.5. No hardcoded metrics, no data/setup conflicts, no if/elif-vs-if+if probability issues (no stochastic augmentation in the pipeline).
  - Figure 1 is a conceptual schematic; all described mechanisms confirmed in code.
  - Results-section ratio claims verified arithmetically from artifact means (1.88×, 1.47×, 1.77×, 1.85×, 58%, >80% reduction, 2–3 step CUSUM delay, ~3-step blind spot, 1–2 step FIR re-trigger).
- **JSON files created/updated**:
  - `fabscore_kimi/fs_analysis.json` — created. All 57 claims classified `static_verifiable` (validated: indices 1–57 appear exactly once).
- **Classifications summary**: static_verifiable=57; no_code_files=0; obvious_hallucination=0; insufficient_evidence=0; execution_required=0; error=0.
- **Next session should**: proceed to scoring/aggregation per the fabscore workflow. If execution-stage verification is ever required, entrypoints are `exp/cusum_controller/scripts/run_{or_epsilon,cusum_epsilon,no_controller}.py` (full mode, 20 seeds × 3 conditions, needs GPU + CIFAR-10 download) and `python -m cusum_controller.calibration.calibrate` (requires `results/no_controller/nominal_probe_traces/seed*.npy`, currently absent — would need regeneration via the no-controller nominal runs). The original-CUSUM Table 3 variant can be regenerated with `CUSUMController(h=14, reset_fraction=0.0)`.
