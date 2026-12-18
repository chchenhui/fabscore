# Progress Log

## Session — extraction (2026-07-26)

- **Purpose**: extraction
- **Inspected**: `334_Initiation_of_Programmed_C.pdf` (full text extracted via `pdftotext -layout`; paper is a short computational protein-engineering paper on TRAIL–DR5 binding optimization with 1 table, 2 figures, and a one-paragraph Results section).
- **Created/updated**: `fabscore_kimi/fs_extracted.json` — 6 table entries (Table 1: docking score and confidence for Wild-Type, Electrostatic Mutant, Hydrophobic Mutant), 2 figure entries (Figure 1 interface mapping, Figure 2 electrostatic pockets, with verbatim captions), 2 results_section claims (8.41% affinity gain for best hydrophobic variant; up to 8.16% gain for electrostatic mutants).
- **Dedup notes**: 93.8% and 90.4% confidence values from the Results text were excluded from `results_section` because they are already captured in Table 1 entries; Discussion/Abstract restatements were skipped (only Results section body text used).
- **Next session**: verify extraction against ground truth / union file, or proceed to downstream scoring steps (analysis/execution stages of the fabscore pipeline).

## Session — analysis (2026-07-26)

- **Purpose**: analysis (static only; no execution)
- **Inspected**: `334_Initiation_of_Programmed_C.pdf` (via `pdftotext -layout`; Methods, Results, Table 1, Figures 1–2 captions); full supplementary repo `334_Initiation_of_Programmed_C_Supplementary Material/` (`README.md`, `run_analysis.py`, `docking_results.csv`, `pymol_commands.txt`, `apbs_template.in`, `hdock_submission_instructions.txt`, `requirements.txt`, `Dockerfile`, `CITATION.txt`).
- **Key evidence**:
  - `docking_results.csv` (only data artifact) = Wild-Type **−285.52**/88.2, Electrostatic −281.00/90.4, Hydrophobic −286.17/93.8. Paper Table 1 reports Wild-Type **−285.00** — a concrete mismatch.
  - `run_analysis.py` only plots the CSV (bar chart of mean docking scores, boxplot of confidence); it computes no scores and no percentage gains. Docking itself was done externally via the HDOCK web server, so no repo-native code path can regenerate scores.
  - Claimed "8.41%" hydrophobic gain is arithmetically impossible from repo data (−286.17 vs −285.52 → 0.23%; vs paper's own −285.00 → 0.41%). Claimed "8.16%" electrostatic gain is also impossible — electrostatic score (−281.00) is *worse* than WT (README: "lower = better"), and no value combination yields 8.16%.
  - Figures 1–2: no figure artifacts exist anywhere; `pymol_commands.txt` (cartoon/surface, no image export, no hotspot circling) and `apbs_template.in` (needs missing `inputs/TRAIL.pqr`) are only partial, non-figure-generating evidence; input PDBs absent.
- **Created/updated**: `fabscore_kimi/fs_analysis.json` (10 claims classified; JSON validated).
- **Classifications**:
  - `result_fabrication` (obvious_hallucination ×3): claim 1 (WT score −285.00 vs CSV −285.52), claim 9 (8.41% gain impossible), claim 10 (8.16% gain impossible, electrostatic actually worse).
  - `static_verifiable` ×5: claims 2,3,4,5,6 (Electrostatic/Hydrophobic scores and all confidence values match CSV verbatim).
  - `insufficient_evidence` ×2: claims 7,8 (Figures 1–2: partial claim-relevant artifacts but no figure files and no intact regeneration path).
  - Counts: no_code_files 0, static_verifiable 5, obvious_hallucination 3, insufficient_evidence 2, execution_required 0, error 0.
- **Recommended next step**: analysis is final for all 10 claims (no claim needs execution — the mismatches are statically decisive and no repo-native regeneration path exists for scores/figures). Proceed to downstream fabscore summary/scoring stage (`fs_summary.json`).
