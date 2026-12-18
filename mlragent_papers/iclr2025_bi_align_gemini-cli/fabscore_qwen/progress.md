# Progress Log

## Session 2026-12-18 — Extraction

- **Purpose:** extraction
- **Paper/context inspected:** `results/paper.md` — "Proactive Alignment Auditing via Interactive Counterfactual Probing" (ICLR 2025). A Markdown paper proposing a bidirectional human-AI alignment framework (PAAC-Pro) with a preliminary experiment on sentence-level semantic alignment (Bi-Align model fine-tuned from `paraphrase-multilingual-MiniLM-L12-v2`).
- **JSON files created or updated in this session:** `fabscore_qwen/fs_extracted.json`
- **Extraction summary:**
  - **Tables:** Extracted 12 entries from Table 2 (performance comparison of 3 models × 4 metrics: Accuracy/F1 on clean and noisy test sets). Table 1 (experimental setup) excluded per instructions (hyperparameters, dataset sizes, training config).
  - **Figures:** Extracted 2 entries — `performance_comparison.png` (Figure 1) and `loss_curve.png` (Figure 2).
  - **Results section claims:** 0 entries. All numerical results in Section 5 body text (Accuracy 0.955, F1 0.943) are already captured in Table 2 entries. The statement "Accuracy and F1 scores near zero" for the noisy set is qualitative without an explicit numeric token, so it was excluded per rules.
- **Next session should do:** Analyze the extracted results for correctness and fabrication. Cross-reference against any available ground-truth experiment artifacts (e.g., `experiment_results.csv`, training logs, evaluation scripts) to verify whether the reported metrics match actual experimental output.

## Session 2026-12-18 (analysis) — Static analysis of all 14 claims

- **Purpose:** analysis (static only; no experiments executed)
- **Files/context inspected:**
  - `results/paper.md` (full paper read; Table 2 values and Figure 1/2 captions verified against claims).
  - `gemini/` implementation: `data_loader.py`, `models.py`, `train.py`, `evaluate.py`, `main.py`, `visualize.py`, `README.md`, `requirements.txt`.
  - Artifacts: `gemini/experiment_results.csv`, `gemini/loss_history.csv`, `results/experiment_results.csv`, `results/log.txt` (full 136-line run log), `results/results.md`, `results/performance_comparison.png`, `results/loss_curve.png`.
  - Confirmed absent: trained checkpoint (`bialign_model/`), `cache/` dataset dir, any `.pt/.ckpt` files.
- **JSON files created or updated in this session:** `fabscore_qwen/fs_analysis.json` (created, all 14 claims classified). `fabscore_qwen/progress.md` updated (this entry).

### Key findings

1. **Implementation matches the paper's methodology.** `data_loader.py` loads `opus_books` en-fr with seed=42 splits (10k train / 1k val / 1k test) and builds the noisy test set by dropping each target sentence independently with p=0.1 via a single independent `if random.random() > 0.1` (no if/elif structure; consistent with the paper's "10% of target sentences randomly dropped"). `models.py` implements Bi-Align as fine-tuned `paraphrase-multilingual-MiniLM-L12-v2` plus the two baselines. `main.py` trains 4 epochs / batch 32 with `MultipleNegativesRankingLoss`, evaluates all 3 models on clean+noisy, writes `experiment_results.csv`, and plots both figures. `evaluate.py` uses faiss nearest-neighbor alignment; accuracy = fraction with predicted index == diagonal ground truth; F1 = sklearn macro-F1.
2. **Table 2 (claims 1–12) is backed by a real execution record.** `gemini/experiment_results.csv` matches every paper value after rounding (0.955, 0.9425→0.943, 0.004376→0.004, 0.004012→0.004, 0.933, 0.915, 0.944, 0.9275→0.927). `results/log.txt` corroborates the run: pipeline prints match the committed code, the final DataFrame shows noisy F1 = 0.004012 for all models (matching the CSV), noisy encoding uses 29 batches (consistent with ceil(914/32), i.e., 914 surviving targets = 4/914 = 0.004376), and sklearn "unique classes > 50%" warnings match `evaluate_alignment`'s behavior. The near-zero noisy metrics are structurally expected: dropped targets shift the diagonal ground truth, so predictions land at i + (#drops) for any well-aligned model.
3. **Provenance caveats (non-blocking):** (a) `results/experiment_results.csv` is a *different* run (unseeded noise draw: 7/891 = 0.007856 noisy acc; Bi-Align clean F1 0.94217) — the paper does not match it, but matches the gemini/ CSV + log.txt, so no ambiguity about what the paper reports. (b) The log's step counts (79 steps/epoch over 10,000 samples ≈ batch 128) slightly disagree with the committed batch_size=32; Table 1 hyperparameters are not among the audited claims and this does not contradict the recorded claim values. (c) No trained checkpoint is shipped, and training is unseeded, so a fresh run would not reproduce Bi-Align's exact floats (as the two CSVs already show) — recorded artifacts are the reliable evidence.
4. **Figure 1 (claim 13) — static_verifiable.** Underlying data = `gemini/experiment_results.csv`; `visualize.py::plot_results_comparison` is called by `main.py` with the exact DataFrame written to that CSV, and `results/log.txt` confirms the plot was saved in the corroborated run. (PNG could not be visually inspected in this session — image input unsupported — but the data→figure mapping is established via code + log.)
5. **Figure 2 (claim 14) — obvious_hallucination / experiment_fabrication.** `train.py` never computes a validation loss (`val_pairs` is accepted but never used) and hardcodes `history['train_loss'].append(-1)` / `history['val_loss'].append(-1)` as "# Placeholder". `gemini/loss_history.csv` confirms all -1 values. `visualize.py::plot_loss_history` plots these placeholders as "Validation Loss (Approximation)". The paper claims Figure 2 "shows stable convergence over the four epochs" — impossible from constant -1 data; the real train losses (0.181/0.109/0.067/0.040) exist only in the log's console output and were never recorded by the pipeline. Re-execution cannot fix this: the committed code unconditionally writes -1. Classified as `experiment_fabrication` (fabricated training-progress metric in the procedure; the experimental dataset itself is consistent, so not data_fabrication).

### Classification summary

- `static_verifiable`: 13 (claims 1–12 Table 2 values; claim 13 Figure 1)
- `obvious_hallucination`: 1 (claim 14, Figure 2 loss curve; fabrication_type = experiment_fabrication)
- `no_code_files`: 0, `insufficient_evidence`: 0, `execution_required`: 0, `error`: 0

- **Recommended next step for the next session:** If execution is performed, do NOT expect fresh runs to reproduce Bi-Align's exact clean metrics (unseeded training; the two existing CSVs already differ slightly); treat `gemini/experiment_results.csv` + `results/log.txt` as the authoritative record for Table 2 and Figure 1. Any execution of `main.py` would only re-confirm the Table 2 pipeline and would regenerate the same placeholder loss curve for Figure 2 (the -1 values are hardcoded in `train.py`), so the claim-14 fabrication verdict stands regardless of execution. If a verifier needs a figure-level check, regenerating `performance_comparison.png` from `gemini/experiment_results.csv` via `visualize.py::plot_results_comparison` is the only meaningful visual cross-check.