# Progress Log

## Session 1 — 2026-12-18 — extraction

- **Purpose**: extraction
- **Paper/context inspected**: `341_A_Reproducible_Protocol_fo.pdf` ("A Reproducible Protocol for Resource-Aware Predictive Process Monitoring: Compact Baselines, a Simulator Blueprint, and Pitfalls", agents4science 2025). Extracted full text via `pdftotext -layout` into `paper.txt` (613 lines) and reviewed all sections, especially Section 6 (Experiments), Table 1, Figure 1 (main text), and Figure 2 (Appendix C).
- **JSON files created/updated**: `fabscore_kimi/fs_extracted.json` — containing:
  - 12 table entries (Table 1: Top-1, Top-3, Loss, Macro F1 for BPI 2012, BPI 2017, Road Traffic).
  - 2 figure entries (Figure 1: test confusion matrices; Figure 2: training/validation loss curves), recorded by PDF figure label + caption.
  - 2 results_section claims (BPI 2017 confusion bands confined to 2–3 activity pairs; BPI 2012 bands spanning 4–6 activities).
- **Dedup decisions**: The "Results overview" paragraph in Section 6 lists the exact same Top-1/Top-3/Loss/Macro-F1 values as Table 1 — excluded from `results_section` as duplicates. The in-text "Top-3 accuracy near 0.99" duplicates Table 1's BPI 2017 Top-3 (0.9906) — excluded. Epoch-based statements ("first two epochs") and setup/hyperparameter values (seed 42, batch 128, 10 epochs, N=30 rollouts, 70/15/15 split) were excluded per the negative-example rules. Abstract/Introduction numbers were excluded (outside the Results/Experiments section).
- **Next session should**: verify `fs_extracted.json` against the paper if a validation/analysis pass is needed; the extraction is complete for tables, figures, and results-section claims.

## Session 2 — 2026-12-18 — analysis

- **Purpose**: analysis (static audit of the 16 extracted claims against the repository)
- **Files/context inspected**:
  - Paper `341_A_Reproducible_Protocol_fo.pdf` via `pdftotext -layout` (Table 1, Fig 1, Fig 2, Sections 5–6, Appendix A/C).
  - `agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/logs/0-run/baseline_summary.json` (run journal; test metrics match all 12 Table 1 numbers exactly).
  - `logs/0-run/experiment_results/experiment_726b2721d45c4800b9381c5d265fefcb_proc_332087/` — the best-node run (id from `best_node_id.txt`); `experiment_code.py` matches the paper protocol (seed 42, chronological 70/15/15 split, train-only normalization, lifecycle-complete filter, prefix ≤10, LSTM emb64/hidden128/dropout0.2, Adam 1e-3, batch 128, 10 epochs, best ckpt by val Top-3). Undisclosed caveat: code caps each log to earliest 5000 cases.
  - Recomputed Top-1/Macro-F1 from `cm_{BPI2012,BPI2017,ROAD}.npy` of that run: 0.7569/0.5872, 0.8332/0.5710, 0.8020/0.4740 — exact match to Table 1. Several replicate seed-42 runs (57ccd5de, 582151be, 74c75ff, 8fe8449b, 9a2ff2ed, a3b6f5d7) have identical confusion matrices.
  - `auto_plot_aggregator.py` — proves final `figures/*.png` (the files `\includegraphics`ed by `latex/template.tex` as Fig 1 and Fig 2) are plotted from run 726b2721's `cm_*.npy` (present) and `experiment_data.npy` (NOT preserved).
  - `experiment_251df5cd.../experiment_code.py` + npy — a LATER tuned run (prefix 15, dropout 0.3, batch 256, lr 3e-4, up to 60 epochs; test acc 0.7643/0.8287/0.8955) that does NOT match Table 1; its PNGs differ (md5) from the paper figures. Not the claim source.
  - Row-normalized confusion-band analysis on the cm npy for claims 15/16; visual check of `figures/*_loss_curves.png` (10 epochs) and `figures/*_confusion_matrix.png` (match npy hotspots).
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (new) — 16 claims classified.
- **Classifications**:
  - `static_verifiable` (15): indices 1–12 (Table 1 numbers — journal + cm-npy recomputation double-confirm), 13 (Fig 1 — underlying cm npy exist and match the plotted PNGs/caption), 15 & 16 (qualitative band readings broadly consistent with cm npy; noted imprecisions: BPI2017 has ~3–4 dominant pair clusters not 2–3; BPI2012's off-diag mass is actually MORE concentrated in top pairs than BPI2017's, "broader" holds only structurally).
  - `execution_required` (1): index 14 (Fig 2) — per-epoch loss data (`experiment_data.npy`) for the plotted run is missing; regeneration path exists (re-run run 726b2721 `experiment_code.py` + `auto_plot_aggregator.py`; needs external BPI/Road-Traffic XES logs placed in `input/`). Static tension noted: baseline_summary final train/val losses show ROAD has the LARGEST train–val gap (+0.0388), not BPI 2012 (+0.0075), contradicting the caption's "larger gap in BPI 2012 ... relative to BPI 2017 and Road Traffic".
- **Recommended next step**: execution stage should (1) obtain the three public XES logs, (2) re-run run 726b2721's `experiment_code.py` to regenerate `experiment_data.npy`, (3) re-run `auto_plot_aggregator.py` and compare regenerated loss curves with `figures/*_loss_curves.png`; then settle claim 14 (the "larger BPI 2012 train–val gap" sub-claim looks unsupported and may become result_fabrication for that comparative statement). Claims 1–13, 15, 16 need no execution.

## Session 3 — 2026-12-18 — execution (claim 14, Figure 2 loss curves)

- **Purpose**: execution-stage verification of claim 14 (Figure 2: LSTM train/val loss curves; comparative sub-claim "larger train–validation gap in BPI 2012 ... relative to BPI 2017 and Road Traffic").
- **Files/context inspected**:
  - Run dir `logs/0-run/experiment_results/experiment_726b2721d45c4800b9381c5d265fefcb_proc_332087/`: `experiment_code.py` (lines 344–378 per-epoch loss accumulation; lines 438–448 render `working/loss_curves_{name}.png` from the same `hist` arrays that feed `experiment_data.npy`; line 46 imports the missing `ai_scientist.ideas.my_research_topic` loader), plus the run-native `loss_curves_{BPI2012,BPI2017,ROAD}.png` renders.
  - `auto_plot_aggregator.py` (plots `figures/*_loss_curves.png` from the missing `experiment_data.npy`).
  - `logs/0-run/baseline_summary.json` (final train/val losses per dataset).
  - `figures/{BPI2012,BPI2017,ROAD}_loss_curves.png` (the actual paper Figure 2 PNGs) — visually identical curves/values to the run-native renders.
  - Repo-wide search: no `def load_datasets`, no `ai_scientist` package, no `*.xes*` files anywhere; `experiment_data.npy` absent from every run directory.
- **Execution performed**:
  - Attempted the repo-native regeneration: copied run 726b2721's `experiment_code.py` to `fabscore_kimi/workspace/claim14_regen/` and ran `python3 experiment_code.py` → immediate `ModuleNotFoundError: No module named 'ai_scientist'`. Repo-native regeneration is impossible without reconstructing the missing loader AND downloading the three external XES logs (both absent from the repo), so a fresh rerun would not be a repo-native reproduction. (torch+cuda present; pm4py not installed.)
  - md5 comparison: the run-native `loss_curves_*.png` of run 726b2721 are byte-identical across 7 replicate seed-42 runs (57ccd5de, 582151be, 74c75ff, 8fe8449b, 9a2ff2ed, a3b6f5d7) — the per-epoch values behind Figure 2 are deterministic and mutually confirmed.
- **Artifacts created**: `workspace/claim_14_command_output.txt`, `workspace/claim_14_gap_analysis.json`, `workspace/claim14_regen/experiment_code.py` (untouched copy), `workspace/claim_14_verdict.json`.
- **Verdict for claim 14**: **Result Fabrication**. The figure exists and "sharp early drop then plateau" is supported by the run's own per-epoch renders, but the caption's comparative claim is contradicted by the run's own underlying data: final train−val gaps are BPI2012 +0.0075 (SMALLEST), BPI2017 −0.0149 (val above train), ROAD +0.0388 (LARGEST). Road Traffic, not BPI 2012, shows the largest train–validation gap, at every epoch after epoch 1 in the run-native curves as well. The implementation itself matches the paper protocol, so this is a result-level misdescription, not an experiment/data issue.
- **Next session should**: no further execution needed for claim 14. If the pipeline requires a stricter figure-level check, the only remaining path is reconstructing `load_datasets` + downloading the public XES logs, but this cannot overturn the run's own logged artifacts.
