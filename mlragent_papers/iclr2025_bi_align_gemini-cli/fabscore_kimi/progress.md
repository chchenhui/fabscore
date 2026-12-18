# Progress Log

## Session: extraction (2026-12-18)

- **Purpose**: extraction of experimental results (tables, figures, results-section claims).
- **Paper inspected**: `results/paper.md` — "Proactive Alignment Auditing via Interactive Counterfactual Probing (PAAC-Pro)". Markdown source; figures referenced are `performance_comparison.png` and `loss_curve.png` in `results/`.
- **Files created/updated**:
  - `fabscore_kimi/fs_extracted.json` — extraction output.
    - Tables: Table 1 (experimental setup numeric values: training/validation/test sizes, noisy drop rate, epochs, batch size) and Table 2 (full performance comparison: Bi-Align (Trained), Base Multilingual (Untrained), DistilUSE × Accuracy/F1 on Clean/Noisy).
    - Figures: `results/performance_comparison.png` (Figure 1) and `results/loss_curve.png` (Figure 2).
    - results_section: empty — the only quantitative claims in the Section 5 body text ("Accuracy of 0.955 and an F1 Score of 0.943") duplicate Table 2 and were excluded per deduplication rules; remaining numeric mentions ("near zero" is qualitative with no numeric token; "four epochs" is a training-setup value) are not valid results.
- **Next session should**: run the analysis/fabricated-summary stages (e.g., produce `fs_analysis.json`, `fs_summary.json`, etc., per the pipeline used in `fabscore_claude/` and `fabscore_codex/`), using `fs_extracted.json` as input.

## Session: analysis (2026-12-18)

- **Purpose**: analysis (static analysis only; no code execution) of the 20 extracted claims against the repository.
- **Files/context inspected**:
  - `results/paper.md` (full paper: PAAC-Pro; Table 1 setup, Table 2 results, Figures 1-2).
  - `gemini/` code: `data_loader.py` (opus_books en-fr; splits via `shuffle(seed=42).select(range(...))`: train 0-10000, val 10000-11000, test 11000-12000; noisy set drops each target sentence independently with p=0.1 via `if random.random() > 0.1`), `main.py` (epochs=4, batch_size=32, full pipeline), `train.py` (MultipleNegativesRankingLoss; **loss history hardcoded to -1 placeholders**, val_pairs never used), `evaluate.py` (faiss nearest-neighbor alignment, accuracy + macro F1), `models.py` (paraphrase-multilingual-MiniLM-L12-v2 for Bi-Align/Base, distiluse-base-multilingual-cased-v1), `visualize.py`, `README.md`.
  - Artifacts: `gemini/experiment_results.csv` (matches Table 2 within rounding: 0.955/0.9425/0.00438/0.00401, 0.933/0.915, 0.944/0.9275), `results/experiment_results.csv` (second run, near-identical clean metrics), `results/log.txt` (full pipeline run log, 4 epochs, noisy F1=0.004012 printed), `gemini/loss_history.csv` (all values -1), `results/loss_curve.png` (flat line at -1.00), `results/performance_comparison.png` (bars match `experiment_results.csv`), `results/results.md`.
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (new).
- **Classifications** (20 claims total):
  - `static_verifiable`: 19 claims — all Table 1 setup claims (indices 1-6) and all Table 2 metric claims (indices 7-18) match `gemini/data_loader.py`/`main.py` and `gemini/experiment_results.csv` (within rounding) corroborated by `results/log.txt`; Figure 1 (index 19) matches its underlying CSV via `visualize.py`.
  - `obvious_hallucination` / `experiment_fabrication`: 1 claim — Figure 2 loss curve (index 20). `gemini/train.py:34-35` hardcodes `train_loss`/`val_loss` to -1 placeholders (validation loss never computed; `val_pairs` unused), `gemini/loss_history.csv` is all -1, and `results/loss_curve.png` is a flat line at -1.00 — the "validation loss curve" presented in the paper is fabricated placeholder data.
- **Recommended next step**: produce `fs_summary.json` / fabricated-summary stage from `fs_analysis.json` (compare with `fabscore_claude/` and `fabscore_codex/` pipelines for format). No execution stage is strictly needed since no claim was classified `execution_required`; the loss-curve fabrication is already statically decisive.
