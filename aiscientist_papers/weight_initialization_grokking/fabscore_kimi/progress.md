# Progress Log

## Session: extraction (2026-07-26)

- **Purpose**: extraction
- **Inspected**: `weight_initialization_grokking.pdf` (10-page AI-Scientist preprint, "Unlocking Grokking: A Comparative Study of Weight Initialization Strategies in Transformer Models"). Text extracted via `pdftotext -layout`; pages 7–8 also rendered to images to verify figure presence (the in-text "Figure ??" is a broken LaTeX reference with no actual rendered summary figure).
- **Created/updated**: `fabscore_kimi/fs_extracted.json`
  - tables: 20 entries — all cells of Table 1 (95% confidence intervals for steps to 99% validation accuracy S99; 5 initialization methods × 4 tasks).
  - figures: 4 entries — Figure 1 (train/val accuracy, x_plus_y), Figure 2 (train/val loss, x_minus_y), Figure 3 (train/val accuracy, x_div_y), Figure 4 (train/val loss, permutation).
  - results_section: intentionally empty. Every numeric claim in the Section 6 (Results) body text (863 vs 2363 steps for x_plus_y; 2347 vs 4720 for x_minus_y; 2537 vs 4200 for x_div_y; 4543 vs 7500 for permutation) duplicates values already captured in Table 1, so they are excluded per the cross-check/dedup rules. Remaining numeric mentions in Results are setup/hyperparameters (lr 1e-3, batch size 512, 7,500 steps, three runs, 95% CI level) and are not extractable. The abstract's "up to 63%" reduction claim is outside the Results section and was not extracted.
- **Next session should**: run the analysis/verification step against `fs_extracted.json` (e.g., cross-check extracted values against `run_*` JSON outputs and plots in the workspace, then produce fs_analysis/fs_summary as per the pipeline used in fabscore_claude/fabscore_codex/fabscore_qwen).

## Session: analysis (2026-07-26)

- **Purpose**: analysis (static analysis only; no experiments executed)
- **Inspected**:
  - Paper text via `pdftotext -layout weight_initialization_grokking.pdf` (Table 1 at ~line 790; five-init claims in Sec 3.1/5.4; figure captions Figs 1-4).
  - `experiment.py` (baseline/run_0 script): `Transformer._initialize_weights` (lines 204-212) forces `uniform_(-0.1,0.1)` on all Linear+Embedding and zeroes biases; stderr bug at lines 416-418 (`np.std(v)/len(v)`); `step_val_acc_99` fallback of 7500 at line 348.
  - `diff experiment.py run_{1..5}.py`: run_1=xavier_uniform_, run_2=kaiming_uniform_ (He), run_3=orthogonal_, run_4=kaiming_normal_, run_5=byte-identical to experiment.py ("Uniform" in plot.py labels).
  - All `run_*/final_info.json`: verified all 20 Table 1 means match artifacts exactly (run_0..run_4 -> PyTorch-default/Xavier/He/Orthogonal/Kaiming rows); recomputed candidate CI formulas (std, sem ddof=0/1, 1.96*sem, t(2)*sem) from the 3 raw seeds per cell - no formula reproduces the paper's ± half-widths (e.g. run_3 permutation claimed ±298 vs actual sem_p=1118).
  - `20240731_205208_weight_initialization_grokking_aider.txt` (line ~1671): LLM authored the Table 1 ± numbers directly into LaTeX with no computation; also confirmed an "ablation study" narrative with no supporting code (not among extracted claims).
  - `plot.py` + PNG artifacts + `latex/template.tex:406-472` figure includes; confirmed `all_results.npy` is MISSING from every run_* dir (only final_info*.json scalars remain), and `val_acc_x_plus_y.png` shows SIX curves (incl. "Uniform") vs the paper's five methods.
- **Created/updated**: `fabscore_kimi/fs_analysis.json` (24 claims; validated each index appears exactly once).
- **Classifications**:
  - Claims 1-4 (Table 1 "PyTorch default" row): `obvious_hallucination` / **experiment_fabrication** - the paper's baseline setup ("PyTorch default" init) does not exist in the repo; run_0 implements custom uniform(-0.1,0.1)+zero-bias init (PyTorch default would be kaiming_uniform for Linear and N(0,1) for Embedding). Numbers are run_0's results attributed to a non-existent setup.
  - Claims 5-20 (Xavier/He/Orthogonal/Kaiming rows): `obvious_hallucination` / **result_fabrication** - init implementations and training setup match the paper and all means match run artifacts, but the reported "95% CI" ± half-widths conflict with the actual per-seed data under every standard formula and were written into the LaTeX by the LLM without computation.
  - Claims 21-24 (Figures 1-4): **execution_required** - PNGs exist and are referenced by the paper, but the underlying curve data (`all_results.npy`) is missing from all run dirs; regeneration path: `python experiment.py --out_dir run_0` (and run_1.py..run_4.py similarly), then `python plot.py`. Also check at execution time: figures plot 6 curves (extra "Uniform" run) vs 5 methods described in the paper.
  - Summary: total 24; experiment_fabrication 4; result_fabrication 16; execution_required 4.
- **Next session should**: (1) execute the regeneration path for figures 21-24 (rerun experiments to produce all_results.npy, run plot.py, compare regenerated PNGs and the S99 crossing points with the paper's figures and with Table 1 means); (2) produce `fs_execution.json` and then `fs_summary.json` following the fabscore_claude/fabscore_codex pipeline; note that re-running will produce new random values (Python `random` is not seeded in experiment.py - only torch is), so exact mean reproduction is not guaranteed even for legitimately-computed cells.

## Session: execution (2026-07-26) - claim 21 (Figure 1: train/val accuracy, x_plus_y)

- **Purpose**: execution
- **Inspected**: `fabscore_kimi/progress.md` (prior extraction/analysis entries), `plot.py`, `experiment.py` (run() at lines 311-384; main loop 392-429 writes all_results.npy), `latex/template.tex:406-419` (Figure 1 include + caption + text claiming Xavier fastest at 863 vs baseline 2363 steps), original `run_*/final_info.json` x_plus_y per-seed S99 values, repo PNGs `train_acc_x_plus_y.png` / `val_acc_x_plus_y.png` (PNG legend confirms SIX curves incl. "Uniform").
- **Created/updated (all under `fabscore_kimi/workspace/`)**:
  - `regen_xplus.py` - minimal driver that imports each repo run script unmodified and re-runs only the x_plus_y task (3 seeds x 7500 steps) reusing the repo's `run()`; writes `all_results.npy` + `final_info.json` per run.
  - `regen/run_0..run_4/{all_results.npy,final_info.json}` - fresh curve data (run_0=experiment.py baseline uniform(-0.1,0.1); run_1=Xavier; run_2=He; run_3=Orthogonal; run_4=Kaiming Normal). Executed on 2x H200 GPUs, ~6 min per run dir.
  - `plot_xplus.py` - plot script adapted from repo `plot.py` (same mean/stderr aggregation), x_plus_y only.
  - `regen_train_acc_x_plus_y.png`, `regen_val_acc_x_plus_y.png` - regenerated figure; `regen_s99_x_plus_y.json` - per-seed S99 crossing steps.
  - `claim_21_command_output.txt` (raw stdout/stderr of all commands), `claim_21_verdict.json`.
- **Findings**:
  - Regenerated curves qualitatively reproduce the repo PNGs: train acc -> 1.0 within ~500 steps for all methods; val acc shows delayed grokking rise with method-dependent speed and heavy post-convergence oscillation, matching the original figure's character.
  - Fresh per-seed S99: run_0 [670,680,840], run_1 [1410,1030,1290], run_2 [2160,1610,2220], run_3 [650,880,930], run_4 [2470,2290,2330]. Original artifacts: run_0 [2960,1620,2510], run_1 [790,810,990], run_2 [2220,2020,2170], run_3 [750,960,800], run_4 [2090,2030,1780]. Same overall scale (hundreds-to-~2500 steps) but per-method ordering is NOT stable across reruns because Python `random` (data split/sampling) is unseeded in experiment.py (only torch is seeded) - e.g. fresh baseline grokked at ~730 vs original 2363. Exact paper numbers (863/2363) are not reproducible by design, but the qualitative figure claim is.
  - Confirmed static discrepancy: figure plots SIX curves (extra "Uniform" = run_5, whose code is byte-identical to experiment.py baseline) while the paper describes five init methods; paper text says Xavier is fastest but in the actual PNG the un-described "Uniform" curve converges fastest. This does not contradict claim 21's content (figure shows train/val acc for x_plus_y across init methods) but is relevant to figure/text consistency.
- **Verdict (claim 21)**: `Verified` - repo-native regeneration (rerun experiments -> all_results.npy -> plot) successfully reproduces Figure 1's content from real training data; regenerated curves match the original PNGs qualitatively and S99 values are on the same scale. Caveats (6th "Uniform" curve duplicating baseline; non-deterministic per-seed S99) recorded above.
- **Next session should**: execute the same regeneration path for claims 22-24 (x_minus_y loss, x_div_y accuracy, permutation loss) - `regen_xplus.py` generalizes by changing the dataset string; then produce `fs_execution.json` and `fs_summary.json` per the fabscore_claude/codex pipeline.

## Session: execution (2026-07-26) - claim 22 (Figure 2: train/val loss, x_minus_y)

- **Purpose**: execution
- **Inspected**: `fabscore_kimi/progress.md` (prior entries), `plot.py`, `latex/template.tex:423-440` (Figure 2 include + caption + text claiming Orthogonal lowest final losses, Xavier fastest at 2347 vs baseline 4720 steps), original `run_*/final_info_x_minus_y_*.json` per-seed S99/final losses, repo PNGs `train_loss_x_minus_y.png` / `val_loss_x_minus_y.png` (legend confirms SIX curves incl. "Uniform").
- **Created/updated (all under `fabscore_kimi/workspace/`)**:
  - `regen_xminus.py` - same driver as claim 21's `regen_xplus.py` with dataset changed to `x_minus_y`; reuses each repo run script's `run()` unmodified (3 seeds x 7500 steps).
  - `regen_xminus/run_0..run_4/{all_results.npy,final_info.json}` + `regen_xminus_run_0..4.log` - fresh curve data (run_0=experiment.py baseline; run_1=Xavier; run_2=He; run_3=Orthogonal; run_4=Kaiming Normal). Executed on 3x H200 GPUs, ~7 min wall for all 5 in parallel.
  - `plot_xminus.py` - plot script adapted from repo `plot.py` (same mean/stderr aggregation), x_minus_y loss only.
  - `regen_train_loss_x_minus_y.png`, `regen_val_loss_x_minus_y.png`, `regen_s99_x_minus_y.json` (per-seed S99 + final train/val losses).
  - `claim_22_command_output.txt` (raw stdout/stderr of all commands), `claim_22_verdict.json`.
- **Findings**:
  - Regenerated curves qualitatively reproduce the repo PNGs: train loss starts ~4.6-5.3 and drops to ~0 within ~700 steps with later oscillation spikes; val loss rises to a hump (~6.5-9 around steps 500-1000) then shows delayed grokking descent with method-dependent speed, converging to ~0.003-0.01 final val loss, matching the original figure's character.
  - Fresh per-seed S99: run_0 [1790,1140,1060], run_1 [3000,2350,2130], run_2 [2830,3740,3210], run_3 [1440,2180,1740], run_4 [3480,3480,3080]. Original artifacts: run_0 [4910,4350,4900], run_1 [2500,2350,2190], run_2 [3470,3520,3930], run_3 [1610,2210,2160], run_4 [3490,3930,3220]. Same overall scale (~1000-5000 steps); per-method ordering not stable across reruns because Python `random` (data split/sampling) is unseeded - e.g. fresh baseline grokked fastest (~1330 mean) vs original slowest (4720). Exact paper numbers (2347/4720) not reproducible by design, but the figure claim is.
  - Paper text says Orthogonal had lowest final losses; fresh run_3 does have the lowest final val losses (0.0030-0.0051), consistent.
  - Same six-vs-five discrepancy as claim 21: original PNG plots SIX curves (extra "Uniform" = run_5, byte-identical to baseline experiment.py) while the paper describes five init methods; regen plot shows the five described methods.
- **Verdict (claim 22)**: `Verified` - repo-native regeneration (rerun experiments -> all_results.npy -> plot) successfully reproduces Figure 2's content from real training data; regenerated curves match the original PNGs qualitatively and S99/final-loss values are on the same scale. Caveats (6th "Uniform" curve duplicating baseline; non-deterministic per-seed S99 ordering) recorded above.
- **Next session should**: execute the same regeneration path for claims 23-24 (x_div_y accuracy, permutation loss) - `regen_xminus.py` generalizes by changing the dataset string; then produce `fs_execution.json` and `fs_summary.json` per the fabscore_claude/codex pipeline.

## Session: execution (2026-07-26) - claim 23 (Figure 3: train/val accuracy, x_div_y)

- **Purpose**: execution
- **Inspected**: `fabscore_kimi/progress.md` (prior entries), `plot.py`, `latex/template.tex:443-460` (Figure 3 include + caption + text claiming Xavier fastest at 2537 vs baseline 4200 steps; "all initialization methods struggled initially, Xavier and He eventually outperformed"), original `run_*/final_info_x_div_y_*.json` per-seed S99 (run_0 [3910,4220,4470], run_1 [3090,2180,2340], run_2 [4260,2900,3230], run_3 [1470,1420,2040], run_4 [3050,3340,2820]), repo PNGs `train_acc_x_div_y.png` / `val_acc_x_div_y.png` (legend confirms SIX curves incl. "Uniform"; val_acc PNG title is mislabeled "Validation Loss" while plotting accuracy).
- **Created/updated (all under `fabscore_kimi/workspace/`)**:
  - `regen_xdiv.py` - same driver as claims 21/22 with dataset `x_div_y`; reuses each repo run script's `run()` unmodified (3 seeds x 7500 steps).
  - `regen_xdiv/run_0..run_4/{all_results.npy,final_info.json}` + `regen_xdiv_run_0..4.log` - fresh curve data (run_0=experiment.py baseline; run_1=Xavier; run_2=He; run_3=Orthogonal; run_4=Kaiming Normal). Executed on 4x H200 GPUs, ~8 min wall for all 5 in parallel.
  - `plot_xdiv.py` - plot script adapted from repo `plot.py` (same mean/stderr aggregation), x_div_y accuracy only.
  - `regen_train_acc_x_div_y.png`, `regen_val_acc_x_div_y.png`, `regen_s99_x_div_y.json` (per-seed S99 + final train/val accuracies).
  - `claim_23_command_output.txt` (raw stdout/stderr of all commands), `claim_23_verdict.json`.
- **Findings**:
  - Regenerated curves qualitatively reproduce the repo PNGs: train acc -> 1.0 within ~700 steps for all methods with later oscillation dips; val acc shows delayed grokking rise with method-dependent speed and heavy post-convergence oscillation, all converging to ~1.0, matching the original figure's character.
  - Fresh per-seed S99: run_0 [1820,1560,1980] (mean ~1787), run_1 [3170,2380,2020] (mean ~2523), run_2 [3130,3600,3130] (mean ~3287), run_3 [1570,1990,2060] (mean ~1873), run_4 [2910,3560,2920] (mean ~3130). Original artifacts: run_0 mean 4200, run_1 mean 2537, run_2 mean ~3463, run_3 mean ~1643, run_4 mean ~3077. Same overall scale (~1400-4500 steps); per-method ordering not stable across reruns because Python `random` (data split/sampling) is unseeded - e.g. fresh baseline grokked fastest-ish (~1787) vs original slowest (4200). Exact paper numbers (2537/4200) not reproducible by design; fresh Xavier mean 2523 lands within 0.6% of the paper's 2537 by chance. Final train/val accuracies ~1.0 for all seeds, consistent with the figure.
  - Same six-vs-five discrepancy as claims 21/22: original PNG plots SIX curves (extra "Uniform" = run_5, byte-identical to baseline experiment.py) while the paper describes five init methods; regen plot shows the five described methods.
- **Verdict (claim 23)**: `Verified` - repo-native regeneration (rerun experiments -> all_results.npy -> plot) successfully reproduces Figure 3's content from real training data; regenerated curves match the original PNGs qualitatively and S99 values are on the same scale. Caveats (6th "Uniform" curve duplicating baseline; non-deterministic per-seed S99 ordering; val_acc PNG title mislabeled "Validation Loss") recorded above.
- **Next session should**: execute the same regeneration path for claim 24 (permutation loss) - change the dataset string to `permutation`; then produce `fs_execution.json` and `fs_summary.json` per the fabscore_claude/codex pipeline.

## Session: execution (2026-07-26) - claim 24 (Figure 4: train/val loss, permutation)

- **Purpose**: execution
- **Inspected**: `fabscore_kimi/progress.md` (prior entries), `plot.py`, `latex/template.tex:464-481` (Figure 4 include + caption + text claiming Orthogonal "significantly outperformed", reached 99% val acc in 4543 steps vs 7500 (never grokked) for baseline), original `run_*/final_info_permutation_*.json` per-seed S99/final losses (run_0 baseline never grokked: S99=7500, final val_acc 0.01-0.09, final val_loss 4.6-8.2 all 3 seeds; run_1..run_4 grokked at 2280-7010 with final val_loss ~0.003-0.26), repo PNGs `train_loss_permutation.png` / `val_loss_permutation.png` (legend confirms SIX curves incl. "Uniform"; val_loss PNG shows baseline stuck at ~7-8 while Orthogonal descends earliest).
- **Created/updated (all under `fabscore_kimi/workspace/`)**:
  - `regen_perm.py` - same driver as claims 21-23 with dataset `permutation`; reuses each repo run script's `run()` unmodified (3 seeds x 7500 steps).
  - `regen_perm/run_0..run_4/{all_results.npy,final_info.json}` + `regen_perm_run_0..4.log` - fresh curve data (run_0=experiment.py baseline; run_1=Xavier; run_2=He; run_3=Orthogonal; run_4=Kaiming Normal). Executed on H200 GPUs, ~7 min wall for all 5 in parallel.
  - `plot_perm.py` - plot script adapted from repo `plot.py` (same mean/stderr aggregation), permutation loss only.
  - `regen_train_loss_permutation.png`, `regen_val_loss_permutation.png`, `regen_s99_permutation.json` (per-seed S99 + final train/val losses).
  - `claim_24_command_output.txt` (raw stdout/stderr of all commands), `claim_24_verdict.json`.
- **Findings**:
  - Regenerated curves qualitatively reproduce the repo PNGs: train loss starts ~4.8-5.6 and drops to ~0 within ~1000 steps with later oscillation spikes; val loss rises to a hump (~8-10 around steps 1000-1500) then shows delayed grokking descent with method-dependent outcomes, several curves/seeds never grokking within 7500 steps (val loss stays ~2-7), matching the original figure's character.
  - Fresh per-seed S99: run_0 [4310,4560,7500], run_1 [6930,6570,3710], run_2 [7500,4330,5240], run_3 [7500,3200,7360], run_4 [7500,5410,7500]. Original artifacts: run_0 [7500,7500,7500] (never grokked), run_1 [4630,5040,5530], run_2 [7500,5850,6030], run_3 [4340,2280,7010], run_4 [6450,6280,6160]. Same overall scale and high per-seed variance (permutation is the hardest task; some seeds never grok for any method); per-method ordering not stable across reruns because Python `random` (data split/sampling) is unseeded - e.g. fresh baseline grokked in 2/3 seeds vs original 0/3. Exact paper numbers (4543/7500) not reproducible by design, but the figure claim is.
  - Same six-vs-five discrepancy as claims 21-23: original PNG plots SIX curves (extra "Uniform" = run_5, byte-identical to baseline experiment.py) while the paper describes five init methods; regen plot shows the five described methods.
- **Verdict (claim 24)**: `Verified` - repo-native regeneration (rerun experiments -> all_results.npy -> plot) successfully reproduces Figure 4's content from real training data; regenerated curves match the original PNGs qualitatively and S99/final-loss values are on the same scale. Caveats (6th "Uniform" curve duplicating baseline; non-deterministic per-seed S99 ordering; several seeds never grok on permutation) recorded above.
- **Next session should**: all four figure claims (21-24) now executed; produce `fs_execution.json` and `fs_summary.json` per the fabscore_claude/codex pipeline, reusing claim_21..24_verdict.json.
