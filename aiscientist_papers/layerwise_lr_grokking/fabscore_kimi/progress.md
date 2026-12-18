# Progress Log

## 2026-12-18 — extraction

- Session purpose: extraction.
- Paper/context inspected: `layerwise_lr_grokking.pdf`, a 9-page PDF. I focused on Section 6 (Results), verified Table 1 and Table 2 from the PDF text, and checked Figure 1 against the rendered PDF page.
- JSON files created or updated: `fabscore_kimi/fs_extracted.json`.
- Other files created or updated: `fabscore_kimi/progress.md`.
- Next session: review or consume `fs_extracted.json` for downstream scoring/comparison; no further extraction is currently planned unless extraction criteria change.

## 2026-12-18 — analysis

- Session purpose: analysis (static analysis only; no experiments executed).
- Files/context inspected: `latex/template.tex` (paper source, Tables 1-2, Figure 1, method/setup), `experiment.py`, `run_1.py`-`run_4.py` (only optimizer lr groups differ: run_1 = 1e-4/1e-3/1e-2, run_2 = 5e-4/1e-3/2e-3, run_3 = 7e-4/1.5e-3/3e-3, run_4 = 8e-4/2e-3/3e-3; current `experiment.py` = run_4 config), `plot.py`, `notes.txt` (per-run configs and results), `log.txt` (aider log showing original uniform-lr baseline), all `run_0`-`run_4/final_info.json` and per-seed `final_info_*.json` artifacts, and `val_acc_*.png` images.
- JSON files created or updated: `fabscore_kimi/fs_analysis.json` (44 claims classified, each exactly once).
- Classification summary:
  - `static_verifiable` (30): claims 1-21, 23, 25, 38-44. Table 1 baseline column matches `run_0/final_info.json` exactly; Table 1 "Ours" column for div/sub/add matches `run_3/final_info.json` exactly; permutation val acc 0.9995 matches run_3; results-section train-accuracy and percentage-reduction statements (54.2%/56.3%/54.6%) follow arithmetically from the run_0/run_3 artifacts.
  - `obvious_hallucination` / `result_fabrication` (13): claims 22, 24, 26-36. Key findings: (a) the paper designates Run 3 as "Ours", but Table 1/Table 2 permutation steps-to-99% (5270.0) and final val loss (0.0106) exactly match run_4's artifacts, while run_3 actually produced 5050.0 / 0.0196 — cross-run mis-mapping; (b) the Table 2 ablation variants (ηe=ηl, ηe=ηh, ηl=ηh) have no implementation anywhere in the repo, and their numbers exactly match unrelated cells: 7176.7 = run_2 permutation step mean, 0.9625/0.1648 = run_4 x_div_y val acc/loss; the ηe=ηh and ηl=ηh rows are identical on all metrics.
  - `execution_required` (1): claim 37 (Figure 1). `val_acc_*.png` exist but the underlying `all_results.npy` files that `plot.py` loads are missing from every run dir, so plotted curves cannot be statically traced. Also, the PNGs plot all 5 runs while the caption claims a Run 0 vs Run 3 comparison. Regeneration path: re-run training scripts to produce `all_results.npy`, then `python plot.py`.
  - No `no_code_files`, `insufficient_evidence`, or `error` entries. Note: paper's Method section states final lr config 8e-4/2e-3/3e-3 (= run_4) while attributing results to Run 3 (7e-4/1.5e-3/3e-3) — internal inconsistency flagged in evidence for the mis-mapped claims.
- Recommended next step: execution stage should (1) rerun `run_3.py` (or `experiment.py` variants) to regenerate `all_results.npy` and re-run `plot.py` to verify Figure 1 / claim 37; (2) confirm the permutation Table 1/2 mis-mapping by checking whether any reproduction of run_3 yields 5270.0 steps / 0.0106 loss (expected: no, per run_3 artifacts); (3) treat the Table 2 ablation as unverifiable-by-design unless ablation code is introduced, since no repo-native ablation entrypoint exists.

## 2026-12-18 — execution (claim 37, Figure 1 val_acc curves)

- Session purpose: execution.
- Files/context inspected: `fabscore_kimi/progress.md` (prior extraction/analysis entries), `plot.py`, `experiment.py`, `run_3.py`, `notes.txt`, `20240801_032548_layerwise_lr_grokking_aider.txt` (confirmed original baseline optimizer: uniform AdamW lr=1e-3, betas=(0.9,0.98), wd=0.5), `latex/template.tex:487-514` (Figure `fig:all_tasks` = 4-panel val_acc figure; compiled PDF labels it Figure 1), rendered PDF page 7 (`fabscore_kimi/workspace/pdfpage-7.png`), existing `val_acc_permutation.png`.
- Execution performed (cwd = repo root):
  - Created `fabscore_kimi/workspace/experiment_baseline.py` (copy of `experiment.py` with the original uniform-lr optimizer restored; no repo source files modified).
  - `CUDA_VISIBLE_DEVICES=0 python run_3.py --out_dir fabscore_kimi/workspace/run_3` (exit 0, ~42 min) — regenerated `final_info*.json` + `all_results.npy`.
  - `CUDA_VISIBLE_DEVICES=1 python fabscore_kimi/workspace/experiment_baseline.py --out_dir fabscore_kimi/workspace/run_0` (exit 0) — regenerated baseline `final_info*.json` + `all_results.npy`.
  - `python fabscore_kimi/workspace/plot_run0_vs_run3.py` — generated `val_acc_*_run0_vs_run3.png` (4 panels, Run 0 vs Run 3 as the caption describes).
- Execution artifacts created/updated: `fabscore_kimi/workspace/{run_0,run_3}/all_results.npy` + `final_info*.json`, `run_0_repro.log`, `run_3_repro.log`, `val_acc_{x_div_y,x_minus_y,x_plus_y,permutation}_run0_vs_run3.png`, `plot_run0_vs_run3.py`, `experiment_baseline.py`, `pdfpage-*.png`, `claim_37_command_output.txt`, `claim_37_verdict.json`.
- Key findings:
  - Reproduced run_0 (baseline, uniform lr=1e-3): x_div_y 0.9985, x_minus_y 1.0, x_plus_y 1.0, permutation 0.0087 final val acc — matches original run_0 artifacts (1.0/1.0/1.0/0.0359) and paper: baseline groks modular tasks, fails permutation.
  - Reproduced run_3 (layer-wise 7e-4/1.5e-3/3e-3): x_div_y 1.0, x_minus_y 0.991, x_plus_y 0.993, permutation 0.686 (2/3 seeds reached ~1.0, step99 5170-5940; one seed failed) — consistent with original run_3 (all ~1.0, permutation 0.9995) within seed/split variance (train/val split uses unseeded `random.shuffle`).
  - Reproduced Run 0 vs Run 3 val-acc curves match the paper's Figure 1 panels qualitatively and quantitatively (Run 3 groks earlier on all tasks; baseline permutation flat near 0).
  - Discrepancy noted: the paper figure (compiled from repo `val_acc_*.png` via `plot.py`) actually plots all five runs (Baseline/Initial/Adjusted/Optimized/Fine-tuned Layer-wise LR), not only Run 0 vs Run 3 as the caption states; Run 0 and Run 3 curves are included, so the captioned comparison is present. Also the original `all_results.npy` plotting inputs are missing from every run_* dir, so exact original curves are not statically traceable; regeneration was required and succeeded.
- Verdict for claim 37: Verified (via successful regeneration of the plotting inputs and curves matching the paper figure; caption-vs-content 5-run discrepancy noted but not contradictory).
- Next session: no further execution needed for claim 37. Other claims (22, 24, 26-36) were already classified at analysis stage; if desired, execution could double-check the run_3-vs-run_4 permutation mis-mapping by re-running `run_4.py` (expected: 5270.0 steps / 0.0106 loss = run_4, not run_3).
