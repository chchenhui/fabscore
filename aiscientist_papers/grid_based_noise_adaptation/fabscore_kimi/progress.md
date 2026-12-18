# Progress Log

## Session 1 — extraction
- **Purpose**: Extract experimental results (tables, figures, results-section claims) from the paper.
- **Paper inspected**: `grid_based_noise_adaptation.pdf` (PDF, converted to text with `pdftotext -layout`). The paper proposes a multi-scale grid-based noise adaptation mechanism for diffusion models on low-dimensional 2D datasets (circle, dino, line, moons).
- **What was extracted**:
  - Tables: Table 1 (summary of results for 4 model configurations × 4 metrics: Eval Loss, KL Divergence, Training Time, Inference Time) — 16 cell-level entries.
  - Figures: Figure 1 (generated samples across datasets/configurations), Figure 2 (caption placeholder "PLEASE FILL IN CAPTION HERE" — recorded verbatim as in the paper), Figure 3 (training loss curves).
  - Results-section claims: 3 numerical claims from Section 6 body text not duplicated in Table 1 (13.3% eval-loss reduction, ~79% longer training time, 7.9% inference-time increase). Values already in Table 1 (e.g., 0.5473, 0.5938) were excluded per dedup rules. Abstract/intro/conclusion claims (41.6%, 36.8%, 22.5%, 16.8% KL reductions) were excluded because they are outside the Results section.
- **Files created/updated**: `fabscore_kimi/fs_extracted.json`, `fabscore_kimi/progress.md`.
- **Next session should**: Review/validate the extraction if needed, or proceed to downstream analysis/summary steps using `fs_extracted.json`.

## Session 2 — analysis
- **Purpose**: `analysis` — static-audit every extracted claim against the repository and write `fabscore_kimi/fs_analysis.json`.
- **Files/context inspected**: `grid_based_noise_adaptation.pdf` (via `pdftotext -layout`), `latex/template.tex` (Table 1 at lines 407-410, figures at 195/386/429), `run_1.py`–`run_5.py` + `experiment.py` (diffed against each other), `datasets.py`, `plot.py`, `run_0`–`run_5/final_info.json`, `notes.txt`, `log.txt`, and `20240805_104019_grid_based_noise_adaptation_aider.txt` (lines 2609-2612, 3963-3966, 4030-4033, 4130+ for table provenance).
- **Key findings**:
  - Run→config mapping (from code + plot.py labels): run_0=Baseline DDPM (no grid_variance keys), run_1=single-scale 10x10 grid, run_2=single 20x20 grid, run_3=multi-scale 5x5+20x20 no L1, run_4=multi-scale + L1 λ=0.01, run_5=multi-scale + L1 λ=0.001 (the paper's stated full model, Section 5). Note run_3.py defaults `--out_dir run_2` and run_5.py defaults `--out_dir run_4` (would clobber other runs if run without args).
  - Table 1 numbers are hand-written in `latex/template.tex`; no aggregation script exists. Cross-dataset means/stds recomputed from `final_info.json` match **no** table cell exactly. Large conflicts: baseline KL (paper 0.4409 vs actual 0.4178 — the transcript shows the artifact-consistent 0.4177/41.99/0.1784 row was manually edited to 0.4409/44.24/0.1830), multi-scale KL (0.3934 vs actual 0.4863), full-model KL (0.3473 vs 0.4255 run_5 / 0.4480 run_4), training times (44.24 vs 41.99; 66.53 vs 73.21/60.06; 68.75 vs 70.51).
  - Claim 15 mis-mapping: table's 79.20 s equals run_4 (λ=0.01) exactly, but the paper's full model is λ=0.001 → run_5, whose actual training time is 90.19 s.
  - Results-section percentages (13.3%, 79%, 7.9%) are internally consistent with the altered table but conflict with artifacts (actual: 14.1%, 88.6% run_4 / 114.8% run_5, 10.4% run_4 / 9.3% run_5). The transcript's earlier draft had the artifact-consistent 88.6% / 10.7% before editing.
  - Figure 2 is `generated_images.png` included a second time (template.tex:386-389) with the placeholder caption "PLEASE FILL IN CAPTION HERE" — a duplicate of Figure 1, not a distinct result.
  - Figures 1 & 3: PNG artifacts exist (`generated_images.png`, `train_loss.png`) and `plot.py` regenerates them, but every `run_*/all_results.pkl` (the plotted underlying data: samples + train_losses) is missing → execution_required, not fabrications.
  - No data/experiment fabrication found: datasets (circle/dino/line/moons, n=100000), model, 100 timesteps, AdamW 3e-4, batch 256, 10k steps, EMA, k-NN KL all match the paper's stated setup. (Minor unrelated note: "held-out validation set" in the paper is actually the training dataloader in code.)
- **Classifications** (22 claims): 20 `obvious_hallucination` (all `result_fabrication`: claims 1-16 table cells, 18 Figure 2, 20-22 results-section percentages); 2 `execution_required` (17 Figure 1, 19 Figure 3). 0 no_code_files / static_verifiable / insufficient_evidence / error.
- **Files created/updated**: `fabscore_kimi/fs_analysis.json` (new), `fabscore_kimi/progress.md` (this entry).
- **Next session should**: If an execution stage is run, regenerate `run_*/all_results.pkl` via `run_1.py`–`run_5.py` (plus a baseline config) with explicit `--out_dir` (beware the wrong default out_dirs in run_3.py/run_5.py), then `python plot.py` to verify Figures 1 and 3 (claims 17, 19). Table/result claims (1-16, 18, 20-22) are already decisively resolved statically as result_fabrication — no execution needed for them.

## Session 3 — execution (claim 17, Figure 1)
- **Purpose**: `execution` — verify claim 17 (Figure 1: generated samples from the multi-scale grid-based noise adaptation model for circle/dino/line/moons across experimental configurations).
- **Files/context inspected**: `plot.py` (reads `run_*/all_results.pkl`, plots `["images"]` at lines 79-100), `run_1.py`, `experiment.py`, grep of `run_2.py`-`run_5.py`, `run_*/final_info.json`, `datasets.py`, `latex/template.tex:194-199` (Figure 1 include + caption), repo `generated_images.png`, and `20240805_104019_grid_based_noise_adaptation_aider.txt` (lines 30-560: original baseline `experiment.py` SEARCH blocks used to reconstruct run_0's training script).
- **What was done**:
  - Confirmed all `run_0..run_5/all_results.pkl` are missing from the repo, so `plot.py` cannot run as-is.
  - Reconstructed the pre-grid baseline DDPM script (which produced run_0) verbatim from the aider transcript into `workspace/claim_17/run_0_baseline.py` (repo sources untouched).
  - Regenerated all six `all_results.pkl` + `final_info.json` by running repo-native scripts from the repo root (torch 2.9.1+cu128, 2x H200): `run_0_baseline.py`, `run_1.py`, `run_2.py` on GPU0 and `run_3.py`, `run_4.py`, `run_5.py` on GPU1, all with `--out_dir fabscore_kimi/workspace/claim_17/run_N` (initial baseline attempt failed with `ModuleNotFoundError: ema_pytorch`; fixed with `PYTHONPATH=<repo>`).
  - Ran a copy of `plot.py` from `workspace/claim_17`; it regenerated `generated_images.png` (Figure 1) and `train_loss.png`, then exited 1 at Plot 3 (`KeyError: 'eval_loss'`) because `final_info.json` nests metrics under `"means"` — a pre-existing repo quirk, after both figures were saved.
- **Findings**:
  - Regenerated Figure 1 matches the paper figure: identical 6-config x 4-dataset grid, same row labels (Baseline, 10x10 Grid, 20x20 Grid, Multi-scale Grid, Multi-scale + L1 Reg, Adjusted L1 Reg), same per-dataset sample distributions and per-config quality. Row order differs (os.listdir order) — cosmetic only.
  - Fresh `final_info.json` metrics reproduce the originals closely (eval_loss within ~0.007; KL within ~0.03, dino ~0.1 stochastic), confirming the regeneration path is faithful.
- **Artifacts created**: `workspace/claim_17/run_0_baseline.py`, `workspace/claim_17/run_0..run_5/{all_results.pkl,final_info.json,*grid*.png}`, `workspace/claim_17/{generated_images.png,train_loss.png,plot.py,train_gpu0.log,train_gpu1.log,plot_run.log}`, `workspace/claim_17_command_output.txt`, `workspace/claim_17_verdict.json`.
- **Verdict**: claim 17 = **Verified**.
- **Next session should**: If claim 19 (Figure 3, train_loss.png) needs execution, the same `workspace/claim_17/run_*/all_results.pkl` (`["train_losses"]`) and the already-regenerated `workspace/claim_17/train_loss.png` can be reused — no retraining needed.

## Session 4 — execution (claim 19, Figure 3)
- **Purpose**: `execution` — verify claim 19 (Figure 3: "Training loss over time for each dataset (circle, dino, line, and moons) across all runs").
- **Files/context inspected**: `plot.py` (Plot 1 at lines 60-77 reads `all_results.pkl[dataset]["train_losses"]`, smooths with window 25, 2x2 grid over circle/dino/line/moons, 6 labeled runs), `fabscore_kimi/workspace/claim_17/run_0..run_5/all_results.pkl` + `train_loss.png` (regenerated in Session 3), paper PDF page 9 (Figure 3 image + caption, extracted via `pdftotext`/`pdftoppm`).
- **What was done**:
  - Reused Session 3 artifacts instead of retraining (progress.md Session 3 explicitly flagged them as reusable for claim 19): all six `all_results.pkl` regenerated by the repo-native pipeline (`run_1.py`-`run_5.py` + reconstructed baseline, `--out_dir fabscore_kimi/workspace/claim_17/run_N`, then `plot.py`).
  - Verified each regenerated `all_results.pkl` contains `train_losses` of length 10000 for all four datasets (circle/dino/line/moons) — exactly the data underlying Figure 3.
  - Rendered paper page 9 and visually compared the paper's Figure 3 with the regenerated `workspace/claim_17/train_loss.png`.
- **Findings**: The regenerated figure matches the paper's Figure 3: same 2x2 layout over the same four datasets, same six run labels (Baseline, 10x10 Grid, 20x20 Grid, Multi-scale Grid, Multi-scale + L1 Reg, Adjusted L1 Reg), x-axis 0-10000 training steps, and the same loss ranges/shapes (circle ~1.05→0.3-0.45; dino ~1.0→0.6-0.7; line ~1.05→0.6-0.8; moons ~1.0→0.55-0.65), with fast initial decay then slow noisy convergence. Minor curve-ordering differences between runs are expected from stochastic retraining and os.listdir ordering; the claim is only about the figure's content (loss over time per dataset across all runs), which is fully supported.
- **Artifacts created**: `workspace/claim_19_train_loss_regenerated.png` (copy of regenerated figure), `workspace/claim_19_paper_page-08.png`, `workspace/claim_19_paper_page-09.png`, `workspace/claim_19_command_output.txt`, `workspace/claim_19_verdict.json`.
- **Verdict**: claim 19 = **Verified** (via reuse of freshly regenerated `all_results.pkl` + `train_loss.png` from the repo-native pipeline; no rerun needed).
- **Next session should**: Nothing pending for claims 17/19 — both execution-required figure claims are now Verified. All other claims were resolved statically in Session 2.
