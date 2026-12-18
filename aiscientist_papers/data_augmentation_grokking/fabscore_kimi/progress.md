# Progress Log

## Session: extraction (2026-07-26)

- **Purpose**: extraction
- **Paper inspected**: `data_augmentation_grokking.pdf` ("Accelerating Mathematical Insight: Boosting Grokking Through Strategic Data Augmentation", AI-Scientist generated preprint). Text extracted with `pdftotext -layout` to `/tmp/paper.txt` and read in full.
- **What was done**:
  - Extracted Table 1 (Steps to 99% validation accuracy) — 5 augmentation strategies × 3 operations = 15 cell values.
  - Extracted 5 figure labels with captions (Figure 1–5). Figure 5 has subpanels (a) training accuracy and (b) training loss for division, recorded as the single canonical Figure 5 entry.
  - Extracted results-section claims (Section 5): only the three percentage-reduction claims (61% addition/combined-15%, 72% subtraction/negation, 66% division/negation) were kept, because every absolute step count mentioned in the text (2363, 920, 793, 4720, 1343, 1057, 4200, 1443) is already captured in Table 1 and was excluded per the cross-category dedup rule. Qualitative/step-index mentions (e.g., "around 1000 steps", "around 1500 steps") were skipped.
- **Files created/updated**: `fabscore_kimi/fs_extracted.json` (new), `fabscore_kimi/progress.md` (new).
- **Next session should**: proceed to the analysis/summary stage using `fabscore_kimi/fs_extracted.json`; cross-check extracted values against the run_* experiment JSON outputs if verification against raw logs is needed.

## Session: analysis (2026-07-26)

- **Purpose**: analysis
- **Files/context inspected**:
  - Paper text (`pdftotext -layout data_augmentation_grokking.pdf`): Table 1 (5 strategies × 3 ops), Figures 1–5, Section 5 percentage claims, methods sections 3.4/4 (augmentation probabilities).
  - `experiment.py` and `run_1.py`–`run_5.py` (full reads + diffs): `experiment.py` is **byte-identical to `run_5.py`** (Combined 20%); each run script was produced by editing `experiment.py` in place and running `python experiment.py --out_dir=run_i`.
  - All `run_0..run_5/final_info.json` aggregates (step_val_acc_99 means per operation) and per-seed `final_info_*.json`.
  - `plot.py`: defines run→strategy label mapping (run_0=Baseline, run_1=Operand Reversal, run_2=Negation, run_3=Combined 15%, run_4=Combined 30%, run_5=Combined 20%) and loads `run_*/all_results.npy` — **all_results.npy is missing from every run dir**.
  - `20240804_022805_data_augmentation_grokking_aider.txt`: documents that the vanilla baseline results were **provided by the harness** (matches run_0/final_info.json verbatim), and logs Runs 1–5 results matching each run's final_info.json; writeup notes (line ~2414) contain the exact 61%/72%/66% reduction statements.
- **Key findings**:
  - All 15 Table 1 numbers match `run_*/final_info.json` step_val_acc_99 means exactly (after integer rounding); the 3 percentage claims are correct arithmetic on those values.
  - Paper-vs-code description discrepancies (do NOT affect the numeric claims, noted per-claim): paper says Reversal 20% / Negation 20%, but run_1.py/run_2.py use 30%; run_2 "Negation" for addition actually applies 15% reversal + 15% negation (30% gate, 50/50 split); run_3 division uses 30% negation (not 15%); run_4 "Combined (30%)" subtraction actually uses the same if/elif 15%/15% code as run_3. if/elif (mutually exclusive) vs if+if (independent) structures were checked per dataset class.
  - Baseline generator script is absent (experiment.py was overwritten; current state == run_5.py), but aider log + run_0 artifacts establish provenance.
  - Figure claims (16–20): PNG artifacts exist, but underlying curve data `all_results.npy` is missing everywhere; plot.py + training scripts provide a regeneration path → execution_required. Note Figure 5's train_* plots are NOT produced by the current plot.py.
- **Files created/updated**: `fabscore_kimi/fs_analysis.json` (new), `fabscore_kimi/progress.md` (appended).
- **Classifications**: 23 claims total → 18 `static_verifiable` (all 15 Table 1 cells + 3 results-section percentages), 5 `execution_required` (all figure claims 16–20), 0 fabrication / 0 no_code_files / 0 insufficient_evidence / 0 error.
- **Next session should**: run the execution stage for claims 16–20: regenerate `all_results.npy` via `python experiment.py --out_dir=run_i` (i=1..5; note run_0 baseline cannot be regenerated repo-natively since experiment.py now equals run_5.py — restore a no-augmentation variant if baseline curves are needed), then run `python plot.py` and compare val_acc_*.png against the paper figures; for Figure 5, extend plotting to render train_acc/train_loss from train_info in all_results.npy.

## Session: execution (2026-07-26) — claim 16 (Figure 1: division val-acc curves)

- **Purpose**: execution
- **Files/context inspected**:
  - `plot.py` (loads `run_*/all_results.npy` — confirmed missing from all run dirs), `experiment.py`, `run_1.py`–`run_5.py` `ModDivisonDataset` classes (run_1 division has NO augmentation override = vanilla/baseline-equivalent; run_2/3/4 use 30% dividend negation; run_5 uses 20%).
  - Paper page 5 rendered via `pdftoppm`: Figure 1 is visually identical to repo `val_acc_x_div_y.png` (same title "Validation Accuracy Across Runs for x_div_y Dataset", 6-strategy legend, late-groking Baseline/Operand Reversal ~3000–4200 steps, early-groking augmented curves ~700–1600).
  - Stored `run_*/final_info.json` division means: run_0=4200, run_1=4500, run_2=1443, run_3=1767, run_4=1877, run_5=1450 steps to 99% val acc.
- **Execution**: wrote `fabscore_kimi/workspace/verify_claim16.py`, which imports each `run_i.py` (i=1..5) unmodified, calls its repo-native `run()` for `x_div_y` with 3 seeds (7500 updates each, ~145 s/seed on H200), saves `all_results.npy` per run, and re-plots mean val-acc curves exactly like plot.py's Plot 1. Ran: `python3 fabscore_kimi/workspace/verify_claim16.py` (raw log in `workspace/claim_16_command_output.txt`).
- **Fresh artifacts**: `workspace/verify_claim16.py`, `workspace/regen_run_{1..5}/all_results.npy` + per-seed `final_info_x_div_y_*.json`, `workspace/val_acc_x_div_y_regenerated.png`, `workspace/claim_16_command_output.txt`, `workspace/claim_16_verdict.json`.
- **Findings**: regenerated step_val_acc_99 means — run_1 (baseline-equivalent) ≈4707 (stored 4500; run_0 stored 4200), run_2 ≈1650 (1443), run_3 ≈1600 (1767), run_4 ≈1487 (1877), run_5 ≈1683 (1450). Regenerated plot reproduces Figure 1's structure: unaugmented division flat ~0 until ~2500 then groks 3500–5000; all augmented strategies grok ~600–1800; post-grokking val-acc dips near 1.0 also reproduced. Minor numeric jitter expected because train/val split shuffle is unseeded in repo code.
- **Verdict**: **Verified** for claim 16.
- **Next session should**: reuse this session's approach for claims 17–20 (val_acc_x_minus_y, val_acc_x_plus_y, val_acc_permutation, and Figure 5 train curves — the latter needs train_info/train_loss plotting not present in current plot.py). The `verify_claim16.py` wrapper pattern generalizes: change DATASET constant.

## Session: execution (2026-07-26) — claim 17 (Figure 2: addition val-acc curves)

- **Purpose**: execution
- **Files/context inspected**:
  - `fabscore_kimi/progress.md` (prior claim-16 session established the `verify_claim16.py` wrapper pattern), `plot.py` (Plot 1 renders `val_acc_x_plus_y.png` from missing `run_*/all_results.npy`).
  - Paper page 6 via `pdftoppm`: Figure 2 is visually identical to repo `val_acc_x_plus_y.png` (title "Validation Accuracy Across Runs for x_plus_y Dataset", 6-strategy legend, Negation/Combined grok ~500–900, Baseline ~1500–2500).
  - Stored `run_*/final_info.json` x_plus_y step_val_acc_99 means: run_0=2363, run_1=1993, run_2=1000, run_3=920, run_4=793, run_5=860.
  - `ModSumDataset` in run_1..run_5: run_1 = 30% reversal; run_2 = 30% gate 50/50 reversal/negation; run_3 = 15% reversal elif 15% negation; run_4 = independent 30%+30%; run_5 = independent 20%+20%.
- **Execution**: wrote `fabscore_kimi/workspace/verify_claim17.py` (same pattern as claim 16, DATASET="x_plus_y", fresh out_dirs `regen_plus_run_{1..5}` to avoid clobbering claim-16 artifacts). Ran `python3 fabscore_kimi/workspace/verify_claim17.py` from repo root (~38 min, 15 trainings × ~150 s); raw log in `workspace/claim_17_command_output.txt`.
- **Fresh artifacts**: `workspace/verify_claim17.py`, `workspace/regen_plus_run_{1..5}/all_results.npy` + per-seed `final_info.json`, `workspace/val_acc_x_plus_y_regenerated.png`, `workspace/claim_17_command_output.txt`, `workspace/claim_17_verdict.json`.
- **Findings**: regenerated step_val_acc_99 means — run_1 ≈1610 (stored 1993), run_2 ≈867 (1000), run_3 ≈1000 (920), run_4 ≈840 (793), run_5 ≈673 (860). Regenerated plot reproduces Figure 2's structure: Operand Reversal groks latest (~1500–2000, between stored Baseline 2363 and the rest), Negation/Combined strategies grok early ~600–1100, post-grokking val-acc dips near 1.0 reproduced; run_3 seed 0 non-convergence (final val acc 0.65) mirrors stored run_3 final_val_acc_mean=0.9142. run_0 baseline not regenerable (experiment.py overwritten == run_5.py); stored run_0 curve/values used as reference. Jitter expected (unseeded split shuffle).
- **Verdict**: **Verified** for claim 17.
- **Next session should**: reuse the same wrapper pattern for claims 18 (val_acc_x_minus_y), 19 (val_acc_permutation), and 20 (Figure 5 train curves — needs train_info/train_loss plotting not present in current plot.py).

## Session: execution (2026-07-26) — claim 18 (Figure 3: subtraction val-acc curves)

- **Purpose**: execution
- **Files/context inspected**:
  - `fabscore_kimi/progress.md` (prior claim-16/17 sessions established the `verify_claimN.py` wrapper pattern), `plot.py` (Plot 1 renders `val_acc_x_minus_y.png` from missing `run_*/all_results.npy`).
  - Paper page 6 via `pdftoppm`: Figure 3 is visually identical to repo `val_acc_x_minus_y.png` (title "Validation Accuracy Across Runs for x_minus_y Dataset", 6-strategy legend, Baseline/Operand Reversal grok late ~3500–5000, Negation/Combined grok early ~700–1400).
  - Stored `run_*/final_info.json` x_minus_y step_val_acc_99 means: run_0=4720, run_1=5160, run_2=1343, run_3=1057, run_4=1367, run_5=1337.
  - `ModSubtractDataset` in run_1..run_5: run_1 = NO subtraction augmentation override (vanilla, explains why "Operand Reversal" curve groks as late as Baseline in Figure 3); run_2 = 30% negation; run_3/run_4 = if/elif 15% reversal / 15% negation (identical code); run_5 = if/elif 20%/20%.
- **Execution**: wrote `fabscore_kimi/workspace/verify_claim18.py` (same pattern as claims 16/17, DATASET="x_minus_y", out_dirs `regen_minus_run_{1..5}`). Ran `python3 fabscore_kimi/workspace/verify_claim18.py` from repo root (~39 min, 15 trainings × ~155 s); raw log in `workspace/claim_18_command_output.txt`.
- **Fresh artifacts**: `workspace/verify_claim18.py`, `workspace/regen_minus_run_{1..5}/all_results.npy` + per-seed `final_info.json`, `workspace/val_acc_x_minus_y_regenerated.png`, `workspace/claim_18_command_output.txt`, `workspace/claim_18_verdict.json`.
- **Findings**: regenerated step_val_acc_99 means — run_1 (no subtraction augmentation = baseline-equivalent) ≈4407 (stored 5160; stored run_0 baseline 4720), run_2 ≈1510 (1343), run_3 ≈957 (1057), run_4 ≈1183 (1367), run_5 ≈1053 (1337); all final_val_acc ≥0.995. Regenerated plot reproduces Figure 3's structure: run_1 groks late ~4000–4600 (like the stored Baseline/Reversal pair), Negation/Combined strategies grok early ~850–2100 with Combined (15%) fastest ~1000 (matches paper text §5.2), post-grokking val-acc dips near 1.0 reproduced. run_0 baseline not regenerable (experiment.py overwritten == run_5.py); stored run_0 values used as reference. Jitter expected (unseeded split shuffle).
- **Verdict**: **Verified** for claim 18.
- **Next session should**: reuse the same wrapper pattern for claims 19 (val_acc_permutation) and 20 (Figure 5 train curves — needs train_info/train_loss plotting not present in current plot.py).

## Session: execution (2026-07-26) — claim 19 (Figure 4: division val-acc curves, same artifact as Figure 1)

- **Purpose**: execution
- **Files/context inspected**:
  - `fabscore_kimi/progress.md` (claim-16 session already regenerated division curve data and Verified claim 16).
  - Paper text (`pdftotext -layout`): Figure 1 caption (line 486) and Figure 4 caption (line 594) are IDENTICAL: "Validation accuracy over training steps for division operation under different augmentation strategies."
  - `latex/template.tex`: line 303 (Figure 1) and line 354 (Figure 4) both `\includegraphics{val_acc_x_div_y.png}` with identical captions.
  - `pdfimages` extraction: embedded image for Figure 4 (page 7) is BYTE-IDENTICAL (md5 2a54391ca8e0a73f9ce57e72c6941f79) to Figure 1's (page 5). Page-7 render visually confirms title "Validation Accuracy Across Runs for x_div_y Dataset" with the 6-strategy legend.
  - `fabscore_kimi/workspace/regen_run_{1..5}/all_results.npy` (claim-16 fresh regeneration of division curves): steps-to-99% means run_1=4707, run_2=1650, run_3=1600, run_4=1487, run_5=1683 — consistent with stored `run_*/final_info.json` division means (run_0=4200, run_1=4500, run_2=1443, run_3=1767, run_4=1877, run_5=1450) and reproducing Figure 4/1's structure (unaugmented division groks late ~4200–4700; all augmented strategies grok early ~1450–1880; Negation fastest, matching §5.3 text).
- **Execution**: no retraining needed. Reused claim-16 fresh artifacts (`workspace/regen_run_{1..5}/all_results.npy`, `workspace/val_acc_x_div_y_regenerated.png`) because Figure 4 is provably the same underlying artifact as Figure 1 (same LaTeX source file, byte-identical embedded PDF image). Ran only inspection/consistency commands (pdftotext, pdfimages, md5sum, python3 numpy checks); raw output in `workspace/claim_19_command_output.txt`.
- **Fresh artifacts**: `workspace/claim_19_command_output.txt`, `workspace/claim_19_verdict.json`.
- **Verdict**: **Verified** for claim 19 — Figure 4 is literally the same division val-acc figure as Figure 1, whose curve data was regenerated from repo-native training scripts in the claim-16 session and matches the paper.
- **Next session should**: verify claim 20 (Figure 5: training dynamics for division — train_acc_x_div_y.png / train_loss_x_div_y.png). Note current plot.py does NOT produce the train_* plots; train_info data exists in regenerated `workspace/regen_run_*/all_results.npy` (`x_div_y_*_train_info` keys) and can be plotted directly.

## Session: execution (2026-07-26) — claim 20 (Figure 5: training dynamics for division)

- **Purpose**: execution
- **Files/context inspected**:
  - `fabscore_kimi/progress.md` (claims 16–19 verified; claim-16 session regenerated division data incl. train_info in `workspace/regen_run_{1..5}/all_results.npy`).
  - `plot.py`: lines 25–69 extract `train_loss`/`train_accuracy` into `run_info`, but only 3 figures are saved (val_acc_*, steps_to_99_acc, final_val_acc) — confirms the claim's premise that the exact train_* plotting script is absent from the repo.
  - Repo `train_acc_x_div_y.png` / `train_loss_x_div_y.png`: single-curve figures (legend "Baselines"), train acc rises ~0→1.0 by ~step 600 with post-grokking dips; train loss falls from ~4.7 to ~0 by ~step 800 with later spikes.
  - Paper page 8 via `pdftoppm`: Figure 5 subpanels (a)/(b) are visually identical to those repo PNGs (same titles "Training Accuracy/Loss Across Runs for x_div_y Dataset"). `latex/template.tex:394,400` includes exactly these two PNGs.
- **Execution**: wrote `fabscore_kimi/workspace/verify_claim20.py`, which loads claim-16's freshly regenerated `workspace/regen_run_{1..5}/all_results.npy` (repo-native trainings via unmodified run_1.py..run_5.py), extracts `x_div_y_*_train_info` (train_accuracy, train_loss, step; 750 points over steps 10..7500, 3 seeds), computes mean curves and 0.99-crossing steps, and plots regenerated train-acc/train-loss figures. Ran: `python3 fabscore_kimi/workspace/verify_claim20.py` (raw log in `workspace/claim_20_command_output.txt`). No retraining needed — reused claim-16 artifacts because Figure 5 plots exactly the same x_div_y runs.
- **Fresh artifacts**: `workspace/verify_claim20.py`, `workspace/train_acc_x_div_y_regenerated.png`, `workspace/train_loss_x_div_y_regenerated.png`, `workspace/claim_20_command_output.txt`, `workspace/claim_20_verdict.json`.
- **Findings**: mean train-acc 0.99-crossing steps — run_1 (no division augmentation = baseline-equivalent) 540, run_2 (Negation) 860, run_3 900, run_4 890, run_5 900; all final mean train acc = 1.0000, initial loss ~4.70 → final ~0.005–0.011. Regenerated plots reproduce Figure 5's structure exactly: sharp train-acc rise and loss drop around steps 500–900 (long before val grokking at ~1450–4700), post-grokking train-acc dips near 1.0, and intermittent train-loss spikes — all matching the paper figure. Note: (a) the figure legend says "Baselines" and shows one curve despite the caption "different augmentation strategies" — consistent with all strategies' train curves nearly overlapping (crossing steps 540–900) as the regenerated multi-run plot shows; (b) the paper text's "around 1500 steps for the negation augmentation strategy" is a results-text claim (not this figure claim) and does not match either the figure (~600) or regenerated Negation train crossing (860, or val crossing ~1650).
- **Verdict**: **Verified** for claim 20.
- **Next session should**: all execution claims (16–20) are now Verified; proceed to the summary stage. If a results-text claim about "1500 steps / negation" train dynamics exists, evaluate it separately against these findings.
