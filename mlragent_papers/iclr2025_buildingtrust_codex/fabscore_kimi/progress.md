# Progress Log

## Session: extraction (2026-07-26)

- **Session purpose**: extraction
- **Paper/context inspected**: `results/paper.md` — "Influence-Driven Selective Unlearning for Trusted Large Language Models" (Markdown paper; figure images `results/loss_curves.png` and `results/canary_prob.png` referenced from the Markdown). Focused on Section 5 (Experiment Results), including Table 1 and Figures 1–2, and Section 6 (Analysis) for numerical claims in the results text.
- **JSON files created/updated**: `fabscore_kimi/fs_extracted.json`
  - tables: 4 entries from Table 1 (baseline/projection × Test Accuracy / Canary Class Probability).
  - figures: 2 entries (`loss_curves.png`, `canary_prob.png`) with their captions.
  - results_section: 2 claims — the ~15.4% relative canary-probability reduction (the 15.4% value itself is not in Table 1; the raw 0.2569/0.3038 values were excluded as table duplicates) and the <25% of full-retraining-time efficiency claim. The "0% SST2 accuracy" claim was dropped as a duplicate of Table 1 (0.00). Setup/hyperparameters (m=100, k=10, α, r=1000, λ, 8×A100, one epoch) were excluded.
- **Next session should do**: Run the analysis/execution stage (compare extracted results against reproduced experiment outputs, e.g., `results/results.csv` and the figure PNGs) and produce `fs_analysis.json` / `fs_execution.json` / `fs_summary.json` as needed.

## Session: analysis (2026-07-26)

- **Session purpose**: analysis (static analysis only; no code executed)
- **Files/context inspected**: `results/paper.md` (full paper), `codex/run_experiment.py` (only experiment script), `codex/README.md`, `codex/requirements.txt`, `results/results.csv`, `results/log.txt`, `results/results.md`, `results/loss_curves.png` and `results/canary_prob.png` (viewed images), plus `fabscore_codex/fs_analysis.json` for cross-session calibration. Repo-wide search confirmed no other code, checkpoints, `.npy`, or profiling artifacts exist.
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (8 claims classified).
- **Key findings**:
  - Paper claims GPT-2 medium (345M) on 8xA100, beam-search canary measurement, influence-function (LiSSA/CG) top-m=100 ranking, QR projection, replay set r=1000, lambda=1.0, and a baseline that is "full retraining with the canary removed". The code implements none of these: it trains `distilbert-base-uncased` on one device, keeps the canary inside the baseline training set, measures canary probability as classifier softmax, and the "projection" method just removes the component of each batch gradient along a single pre-computed canary gradient vector.
  - `results/results.csv` and `results/log.txt` match all four Table 1 numbers exactly (0.00/0.3038, 0.00/0.2569), but they are outputs of the mismatched experiment.
  - `canary_prob.png` bar heights match `results.csv` values (static_verifiable at figure level).
  - `loss_curves.png` exists but its underlying loss arrays are never persisted; with `epochs = 1` each series is a single point and the saved PNG shows empty axes — needs repo-native regeneration to resolve.
  - No profiling/timing code or artifact exists anywhere for the "<25% of full retraining time" claim.
- **Classifications**: experiment_fabrication x5 (claims 1-4 table values, claim 7 derived ~15.4% reduction — all inherit the DistilBERT-vs-GPT-2-medium and procedure mismatches); no_code_files x1 (claim 8 efficiency claim, no profiling code or artifact); static_verifiable x1 (claim 6 canary_prob.png backed by results.csv); execution_required x1 (claim 5 loss_curves.png — regenerate via `cd codex && python run_experiment.py` and persist loss arrays before verdict).
- **Next session should do**: Execution stage for claim 5: run `cd codex && python run_experiment.py` (repo-native path), capture the per-epoch train/val loss values, and compare the regenerated `loss_curves.png` against the paper figure claim. Claims 1-4, 6, 7, 8 are statically resolved; no execution needed for them.

## Session: execution (2026-07-26) — claim 5 (loss_curves.png)

- **Session purpose**: execution
- **Files/context inspected**: `fabscore_kimi/progress.md` (prior extraction/analysis entries), `results/paper.md` (Figure 1 caption, line 72), `codex/run_experiment.py` (plotting path lines 178-188, `epochs = 1` at line 55), existing `results/loss_curves.png` (empty axes with legend only), `fabscore_kimi/fs_analysis.json` conclusions.
- **Commands run** (raw output in `fabscore_kimi/workspace/claim_5_command_output.txt`):
  1. Repo-native regeneration: `cd fabscore_kimi/workspace/claim5_run && python <repo>/codex/run_experiment.py` — completed successfully (exit 0) on CUDA in ~20s; produced `loss_curves.png`, `canary_prob.png`, `results.csv`, `log.txt`, model checkpoints.
  2. Loss persistence wrapper: `python fabscore_kimi/workspace/claim5_persist_losses.py` — imports `prepare_datasets`/`train_model` from `codex/run_experiment.py` unchanged, saves `claim5_losses.json` and `claim5_loss_curves_regen.png` (repo source files untouched).
- **Execution artifacts created** (all under `fabscore_kimi/workspace/`): `claim5_run/` (regenerated repo-native outputs), `claim5_persist_losses.py`, `claim5_losses.json`, `claim5_loss_curves_regen.png`, `claim5_output/{baseline,projection}/model_*.pth`, `claim_5_command_output.txt`, `claim_5_verdict.json`.
- **Findings**:
  - Regenerated `loss_curves.png` is structurally identical to the committed `results/loss_curves.png`: same title, axis labels, and legend entries (baseline train/val, projection train/val) in matplotlib default colors C0-C3 = blue/orange/green/red, matching the paper caption exactly.
  - Persisted loss values: baseline train=[0.5455] val=[0.4420]; projection train=[0.4963] val=[0.4307] — one value per series because `epochs = 1` (which the paper itself states). Single-point series with no markers render as empty axes; this is a degenerate rendering of real computed values, consistent with the paper's stated one-epoch setup, not a fabrication of the figure content.
  - Figure rule satisfied via path (b): figure regenerated from scratch and underlying loss values persisted; values correspond to what is plotted.
- **Verdict summary for claim 5**: `Verified` — the figure is regenerable via the repo-native path, legend/series/colors match the caption, and the underlying loss values were persisted and correspond to the plotted data. Caveat: with one epoch each "curve" is a single invisible point (empty-looking axes).
- **Next session should do**: Nothing further for claim 5. Remaining execution-required work: none (claims 1-4, 6, 7, 8 resolved statically in the analysis session).
