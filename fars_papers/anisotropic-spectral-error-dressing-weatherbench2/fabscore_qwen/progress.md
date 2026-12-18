# Progress Log

## Session 1 — extraction (2026-12-18)

- **Purpose:** extraction
- **Paper/context inspected:** `paper.pdf` (8 pages, fully read) — "Anisotropic Spectral Error Dressing for Calibrated Ensemble Weather Forecasts" (ASED, Analemma/fars). Training-free post-processing method that models within-degree anisotropy (µ = |m|/l binning) of GraphCast Z500 forecast errors on WeatherBench2 at 5-day lead time. Appendix is empty; no additional content beyond pages 1–8.
- **JSON files created/updated this session:**
  - Created `fabscore_qwen/fs_extracted.json` with:
    - `tables`: 18 entries from Table 1 (CRPS Global/Extra-tropics and SSR Global/Extra-tropics for Deterministic, Isotropic GP, SED, ASED (Ours), IFS-ENS†). The "–" SSR cells for Deterministic were skipped (no numeric value).
    - `figures`: 3 entries (Figure 1 pipeline overview, Figure 2 scale-dependent anisotropy, Figure 3 CRPS improvement by latitude band) with verbatim captions.
    - `results_section`: 10 claims from Section 4 (Experiments) body text: Acal = −0.276 ± 0.005; 4.26× zonal/meridional power ratio; band-wise ratios 5.99 (synoptic), 4.12 (planetary), 1.82 (small scales); 2.92% global CRPS improvement over SED; 0.75% extra-tropics improvement; 82.4% of gridpoints improved with mean CRPS improvement 3.17; tropics ∆CRPS = 7.05; NH 0.94 / SH 1.53 extra-tropical gains.
  - Deduplication applied: text values already in Table 1 (139.60, 143.80, 182.90, 181.54, 143.47, 117.34, SSR values) were excluded from `results_section`; only derived/non-tabulated numbers (2.92%, 0.75%, anisotropy indices/ratios, spatial-analysis stats) were kept. Setup/hyperparameter values (354 evaluation forecasts, M = 50 members, 5 seeds, 1200 km length scale, 1% significance threshold) were excluded. The 0.75% figure in Section 4.5 was deduplicated against its earlier occurrence in Section 4.3.
  - Created `fabscore_qwen/progress.md` (this file).
- **Next session should:** verify/analyze the extracted claims in `fs_extracted.json` against the paper (cross-check each claim against Table 1, figures, and body text; assess support/verdicts) and produce the downstream analysis artifacts (e.g., `fs_analysis.json`, `fs_summary.json`, analysis/execution logs) per the pipeline.

## Session 2 — static analysis (2026-12-18)

- **Purpose:** analysis (STATIC ONLY — no experiments run)
- **Files/context inspected:**
  - `paper.pdf` — full read (8 pages): Table 1, Figures 1–3, Sections 3.3–3.4 (method), 4.1–4.5 (experiments).
  - Repository code `exp/ased/`: `perturbations/ased.py` (ASEDSampler: 3 µ-bins via `_make_mu_edges`, 4 degree bands via `_make_degree_bands`, per-degree variance-conserving g_lm, Gaussian sampling via pyshtools MakeGridDH), `perturbations/sed.py`, `perturbations/isotropic_gp.py`, `spectral/sht_utils.py`, `evaluation/metrics.py` (WB2 CRPS/CRPSSkill/CRPSpread wrappers, CRPS = skill − 0.5·spread), `data/wb2_loader.py` (WB2 GCS zarr loaders: GraphCast 2020, ERA5, IFS-ENS; odd/even-month split; bias correction), `analysis/anisotropy_diagnostic.py` (A_cal per paper Eq. 4–5), and all 8 scripts under `scripts/` (run_deterministic_baseline, run_isotropic_gp, run_sed, run_ased, run_ased_optimized, run_ifs_ens_reference, run_crps_spatial_diff, plot_crps_spatial_diff).
  - Result artifacts `exp/EXPERIMENT_RESULTS/`: per-task `RESULTS.json` + `REPORT.md` for deterministic_baseline, isotropic_gp_baseline, sed_baseline, ased_main, ifs_ens_reference, anisotropy_diagnostic, crps_spatial_analysis; `optimize_trace/iteration_0/RESULTS.json` (full-precision ASED run), `optimize_summary_0.json`, `effectiveness_evaluation_result.json`/`report.md`, and `exp/task_plan.json`.
- **Key findings:**
  - Every Table 1 value in the paper matches the saved run artifacts exactly (e.g., Deterministic 160.9298553466797 → 160.93 / 239.9557342529297 → 239.96; ASED 139.6012±0.5157 → 139.60±0.52; 181.5351±0.4619 → 181.54±0.46; SSR 1.1231/1.00996). Per-seed values recompute to the reported mean/std (verified numerically).
  - The paper reports the OPTIMIZED ASED (3 µ-bins × 4 bands); the repo contains both the original 2-bin run (141.03, task_plan item 5) and the optimized run (139.60, optimize_trace) — consistent progression, no mis-mapping.
  - Anisotropy numbers verified: A_cal = −0.2762±0.0053 (paper −0.276±0.005); w-ratio 4.2575 (4.26×); band ratios 4.1242/5.9945/4.0342/1.8221 (paper 4.12/5.99/—/1.82); improvements 2.9199% (2.92%) and 0.7463% (0.75%).
  - Figure claims: Fig. 1 schematic matches the code pipeline step-by-step; Fig. 2 and Fig. 3 underlying data JSONs (`optimize_trace/iteration_0/RESULTS.json` anisotropy_bands; `crps_spatial_analysis/RESULTS.json` zonal_band_delta_crps) match all claimed values. Rendered figure files (.pdf/.png) and raw .npy arrays were NOT committed to the repo, but summary data + intact regeneration scripts (run_ased_optimized.py, run_crps_spatial_diff.py, plot_crps_spatial_diff.py) support them.
  - Code audit found no hardcoding of reported metrics, no synthetic data generation, no eval traps; WB2 public datasets (GraphCast/ERA5/IFS-ENS zarr on GCS) match paper description. Note: `wb2_loader.py` CACHE_DIR points to an original cluster path (`/mnt/bmcpfs-.../`), so a fresh run would re-download from public GCS; this did not affect static conclusions.
- **JSON files created/updated this session:**
  - Created `fabscore_qwen/fs_analysis.json` — all 31 claims classified as `static_verifiable` (0 in every other bucket). Validated: 31 unique indices, schema complete.
- **Classification summary:** 31/31 static_verifiable; 0 no_code_files; 0 obvious_hallucination (0 data/experiment/result fabrication); 0 insufficient_evidence; 0 execution_required; 0 error.
- **Recommended next step:** proceed to the summary/verdict stage (e.g., `fs_summary.json` and downstream logs) using `fs_analysis.json`; no execution session is needed since all claims are statically supported. If a stricter audit is ever desired, the only optional check would be re-running `exp/ased/scripts/run_ased_optimized.py` (requires re-downloading WB2 data from GCS) to confirm 139.60±0.52, but static evidence is already decisive.