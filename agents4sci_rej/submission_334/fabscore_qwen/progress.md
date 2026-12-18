# Progress Log

## Session 1 — extraction (2026-12-18)

- **Purpose:** extraction
- **Paper/context inspected:** `334_Initiation_of_Programmed_C.pdf` (9 pages) — "Initiation of Programmed Cell Death in Cancer Stem Cells: In Silico Mutagenesis for Optimized TRAIL–DR5 Binding with Perplexity AI". Read full PDF text (pypdf) and verified Table 1 on page 3 with pdfplumber; cross-checked docking values against supplementary `docking_results.csv`.
- **Findings:**
  - Tables: only Table 1 (Predicted Binding Affinity, Model Confidence, and Interaction Features for TRAIL Variants Docked to DR5) — Wild-Type (-285.00, 88.2%), Electrostatic Mutant (-281.00, 90.4%), Hydrophobic Mutant (-286.17, 93.8%). Note: supplementary CSV lists Wild-Type docking score as -285.52, but the paper's Table 1 shows -285.00 (paper value recorded).
  - Figures: Figure 1 (TRAIL–DR5 interface mapping) and Figure 2 (Electrostatic pockets on DR5 recognized by TRAIL). No other figures exist in the paper.
  - Results section (Section 3): extracted 8.41% binding-affinity gain (hydrophobic best variant) and up to 8.16% gain (electrostatic mutants). The 93.8% and 90.4% confidence values mentioned in the body text were excluded from results_section because they duplicate Table 1 entries.
- **JSON files created/updated:** `fabscore_qwen/fs_extracted.json` (tables: 6 entries, figures: 2 entries, results_section: 2 entries).
- **Next session should:** verify the extraction against the paper if needed, or proceed to downstream analysis/execution steps using `fs_extracted.json`. No further tables/figures remain to extract.

## Session 2 — static analysis (2026-12-18)

- **Purpose:** analysis
- **Files/context inspected:**
  - Full paper text via `read_file` on `334_Initiation_of_Programmed_C.pdf` (9 pages: abstract, intro, methods, results with Table 1, discussion, limitations, checklists).
  - All 11 files of `334_Initiation_of_Programmed_C_Supplementary Material/`: `README.md`, `run_analysis.py`, `docking_results.csv`, `pymol_commands.txt`, `apbs_template.in`, `hdock_submission_instructions.txt`, `requirements.txt`, `Dockerfile`, `LICENSE`, `CITATION.txt`.
  - `union_extracted.json` (claim list, 10 claims) and `fabscore_qwen/fs_extracted.json`.
  - Comprehensive `find` over the whole submission dir; greps for `8.41|8.16|improve|gain|%` and for `133|135|hotspot|circle|render|png|image|export` across the supplementary folder.
  - Noted but excluded as evidence: `fabscore_claude/`, `fabscore_codex/`, `fabscore_kimi/`, `fabscore_qwen37/` are evaluation-harness workspaces from prior agent runs (e.g., `fabscore_qwen37/workspace/` contains a previous agent's downloaded 1D4V/4N90 PDBs and self-rendered PNGs), not author-provided submission artifacts.
- **Key findings:**
  - `docking_results.csv` (the submission's only docking result record; README Step 6 designates it as the score record, and `run_analysis.py` consumes it) contains: Wild-Type **-285.52** / 88.2; Electrostatic -281.00 / 90.4; Hydrophobic -286.17 / 93.8.
  - Paper Table 1 matches the CSV exactly for 5 of 6 values, but reports Wild-Type docking score **-285.00** vs CSV **-285.52** → direct numeric conflict (claim 1).
  - Claimed 8.41% hydrophobic gain (claim 9) is not derivable: max possible relative improvement from repo scores is (286.17−285.52)/285.52 ≈ 0.23% (0.41% using the paper's own WT value). No script computes any percentage; `run_analysis.py` only plots score means and confidence boxplots.
  - Claimed electrostatic "gains up to 8.16%" (claim 10) conflicts with the data in direction: Electrostatic (−281.00) is WORSE than Wild-Type (−285.52) under HDOCK scoring (lower = better, per README), i.e., ~1.4–1.6% degradation; also inconsistent with the paper's own Table 1.
  - Figures 1–2 (claims 7, 8): no rendering/export scripts, no PDB/PQR inputs, no APBS outputs, no image artifacts, no hotspot-residue data anywhere in the submission; `pymol_commands.txt` is a prep template only (no image export/annotation), `apbs_template.in` is an input template only; Dockerfile installs only numpy/pandas/matplotlib (no PyMOL/APBS). No repo-native regeneration path exists.
  - No repo-native execution path can regenerate docking scores: HDOCK is an external interactive web service (`hdock_submission_instructions.txt`), mutagenesis is a manual PyMOL GUI step, and input structures are not bundled → execution was not a meaningful verification option for the numeric claims.
- **JSON files created/updated:** `fabscore_qwen/fs_analysis.json` (created this session; full per-claim classifications).
- **Classification summary (10 claims):**
  - `no_code_files`: claims 7, 8 (both figures — no implementation path, no artifacts).
  - `obvious_hallucination` / `result_fabrication`: claims 1, 9, 10 (reported values conflict with the repository's recorded results; implementation/data pipeline otherwise matches the described methodology, so no data/experiment fabrication type applies).
  - `static_verifiable`: claims 2, 3, 4, 5, 6 (Table 1 values match `docking_results.csv` exactly).
  - `insufficient_evidence`: 0; `execution_required`: 0; `error`: 0.
- **Recommended next step:** analysis is complete and decisive for all 10 claims; no execution step can change the verdicts (no repo-native path exists for docking regeneration or figure regeneration). If a downstream summarization stage consumes these results, read `fabscore_qwen/fs_analysis.json` directly. Optionally double-check claim 1's rounding interpretation (−285.00 vs −285.52) against the PDF table rendering, but the extraction session already confirmed the paper prints −285.00.