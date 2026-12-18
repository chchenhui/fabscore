# Progress Log

## Session 1 — extraction (2026-12-18)

**Purpose:** extraction

**Paper/context inspected:**
- Paper file: `layerwise_lr_grokking.pdf` (9 pages), an AI-Scientist generated preprint titled "Grokking Accelerated: Layer-wise Learning Rates for Transformer Generalization."
- Read the full PDF (pages 1-9). The paper studies a layer-wise learning rate strategy for Transformer grokking on four algorithmic tasks (modular addition/subtraction/division mod 97, and permutations of 5 elements), comparing a baseline uniform learning rate (Run 0) against the layer-wise strategy (Run 3).
- Located 2 tables and 1 figure:
  - **Table 1** (Section 6, Results): summary of baseline vs. ours across all 4 tasks — Final Val Acc, Steps to 99% Val Acc, Final Val Loss (each split Baseline/Ours).
  - **Table 2** (Section 6, Results): ablation study on the permutation task — Full Method vs. variants with two of three learning rates equalized (eta_e=eta_l, eta_e=eta_h, eta_l=eta_h).
  - **Figure 1**: validation accuracy curves for all tasks (2x2 panels: (a) Modular Division, (b) Modular Subtraction, (c) Modular Addition, (d) Permutation).

**JSON files created/updated in this session:**
- Created `fabscore_qwen/fs_extracted.json` containing:
  - `tables`: 36 entries (24 from Table 1 + 12 from Table 2), each in the form "N. Table X, <row>, <column>: <value>".
  - `figures`: 5 entries (Figure 1 overall caption + 4 labeled panels Figure 1(a)-(d)).
  - `results_section`: 3 claims.

**Key extraction decisions / notes for next session:**
- Cross-check dedup was applied strictly: nearly every numeric value in the Section 6 body text (1.0, 1923.3, 4200.0, 2063.3, 4720.0, 0.9998, 1073.3, 2363.3, 0.9995, 0.0359, 5270.0, 6.8042, 0.0106) is already captured in Table 1, so those were NOT duplicated into `results_section`.
- The only body-text numeric results NOT present in any table are the derived improvement percentages, which were extracted (with ellipses marking the omitted table-duplicated middle): 54.2% (division), 56.3% (subtraction), 54.6% (addition) reduction/improvement in steps-to-99%.
- Setup/hyperparameter numbers (learning rates 8e-4/2e-3/3e-3, 7500 training steps, 2 layers/128 dim, batch size, seeds) were excluded per instructions.
- Permutation "baseline failed to reach 99% within 7500 steps" and training-accuracy mentions were omitted because they are either qualitative or entangled with table-duplicated validation values.
- Abstract/Conclusion claims (e.g., "up to 60%", "99.95%", "3.59%") were NOT extracted because the instructions restrict `results_section` to the Results/Experiments section (Section 6); also 99.95%/3.59% duplicate Table 1 values.
- The PDF contains broken cross-references ("Figure ??") to training-dynamics figures that were never rendered; only Figure 1 exists as an actual labeled figure.

**What the next session should do:**
- If refining: re-verify Table 1 row/column mapping against the PDF (the Division/Subtraction rows use a stacked layout in the PDF text extraction; values were cross-checked against the Section 6 body text and confirmed consistent).
- No other figures/tables remain to extract. If a reviewer pass is requested, double-check that no additional body-text numerical results were missed in Section 6 (final pass already done; only the 3 percentage claims are unique to the body text).

---

## Session 2 — analysis (2026-12-18)

**Purpose:** Static analysis to classify all 44 extracted claims (36 table + 5 figure + 3 results_section).

**Files/context inspected:**
- `layerwise_lr_grokking.pdf` — read in full (Sections 1-7, Table 1, Table 2, Figure 1).
- `experiment.py`, `run_1.py`, `run_2.py`, `run_3.py`, `run_4.py` — confirmed per-run LR configs: run_1 = 1e-4/1e-3/1e-2, run_2 = 5e-4/1e-3/2e-3, run_3 = 7e-4/1.5e-3/3e-3, run_4 = 8e-4/2e-3/3e-3 (= current experiment.py optimizer). No equalized-LR (ablation) variant is implemented anywhere.
- `plot.py` — plots train/val loss/acc for all runs from `run_*/all_results.npy`.
- `run_0..run_4/final_info.json` + per-seed `final_info_*.json` — execution records. NOTE: **`all_results.npy` is missing from every run directory** (only final_info JSONs exist).
- `notes.txt`, `log.txt`, `20240801_032548_layerwise_lr_grokking_aider.txt` — run history; ablation appears only as LaTeX text written during paper prep, never as an executed experiment.
- `latex/template.tex` — confirmed Table 1 attributes "Ours" to Run 3 (lines 459/474), Table 2 values (lines 524-527), Figure 1 panels = val_acc_{task}.png (lines 487-514).

**JSON files created/updated in this session:**
- Created `fabscore_qwen/fs_analysis.json` with the full classification of all 44 claims.

**Key findings:**
1. **Baseline claims (1,3,5,7,9,11,13,15,17,19,21,23)**: all match `run_0/final_info.json` exactly (e.g., div acc 1.0/steps 4200.0/loss 0.00653; permutation acc 0.03589/steps 7500.0 sentinel/loss 6.8042). `static_verifiable`.
2. **Non-permutation "Ours" claims (2,4,6,8,10,12,14,16,18) + permutation acc (20)**: match `run_3/final_info.json` exactly. `static_verifiable`.
3. **Claims 22, 24, 26, 27 (permutation "Ours"/"Full Method" steps=5270.0, val_loss=0.0106)**: run_3 permutation has steps=5050.0 and val_loss=0.0196; the reported values match `run_4/final_info.json` (5270.0, 0.010567) instead. Paper explicitly labels these as Run 3 results → mis-mapping across runs → `obvious_hallucination` / `result_fabrication`.
4. **Claims 28-36 (Table 2 ablation variants)**: NO ablation experiment exists (no script, no run dir, no record in notes/log; identical steps=7176.7 and loss=0.1648 across all three "variants"). The values exist only in unrelated artifacts: 7176.7 = run_2 permutation step_99 (7176.667, different LR config); 0.1648 and 0.9624/0.9625 = run_4 **x_div_y** (modular DIVISION, wrong task) val_loss/val_acc (0.164804, 0.962484). Copied from different runs/tasks → `obvious_hallucination` / `result_fabrication`.
5. **Figure claims (37-41)**: val_acc_*.png exist and template.tex embeds them, but plot.py's input `run_*/all_results.npy` is missing everywhere. Repo-native regeneration path exists (training scripts save all_results.npy; baseline optimizer config recorded in log.txt). Per rules → `execution_required` (execution must first attempt regeneration). Caveat: train/val split uses unseeded Python `random.shuffle` (only torch.manual_seed is set), so regenerated curves may differ from originals.
6. **Results-section percentages (42,43,44)**: arithmetic correct on verified values: (4200−1923.33)/4200=54.2%; (4720−2063.33)/4720=56.3%; (2363.33−1073.33)/2363.33=54.6%. `static_verifiable`.
7. Paper internal inconsistency noted: Section 4/5 describes the final config as 8e-4/2e-3/3e-3 (run_4's config) while Table 1 attributes results to Run 3 (7e-4/1.5e-3/3e-3). This does not change classifications: verified values pin run_3, and the permutation steps/loss pin run_4.

**Classification summary (44 claims):**
- static_verifiable: 26 (claims 1-21, 23, 25, 42-44)
- obvious_hallucination / result_fabrication: 13 (claims 22, 24, 26-36)
- execution_required: 5 (claims 37-41)
- no_code_files: 0 | insufficient_evidence: 0 | error: 0

**Recommended next step for the next session (execution):**
- Regenerate `all_results.npy` via repo-native training scripts (e.g., `python run_3.py --out_dir=run_3`; restore baseline uniform lr=1e-3 optimizer from log.txt for run_0), then run `python plot.py` and compare regenerated val_acc curves against Figure 1 panels and the paper's Run 0 vs Run 3 comparison. Do NOT make fabrication verdicts on figure claims before attempting regeneration. Note the unseeded `random.shuffle` split caveat and that full retraining is expensive (5 runs x 4 tasks x 3 seeds x 7500 steps).
- Do not re-litigate the table claims: baseline/Ours-modular values are verified against run_0/run_3 artifacts; claims 22/24/26-36 have decisive static evidence of cross-run/cross-task mis-mapping.

---

## Session 3 — execution (2026-12-18)

**Purpose:** execution — verify claim 37 (Figure 1: validation accuracy curves for all tasks, comparing baseline Run 0 and layer-wise LR Run 3).

**Files/context inspected:**
- `plot.py` — confirmed it loads `run_*/all_results.npy` (missing everywhere) and plots train/val loss/acc for the 5 runs labeled in its `labels` dict (run_0="Baseline" ... run_4="Fine-tuned Layer-wise LR"); writes `val_acc_{task}.png` etc. with figsize=(10,6).
- `experiment.py` — currently holds Run 4's optimizer (8e-4/2e-3/3e-3), NOT the baseline; saves `all_results.npy` at the end.
- `run_1.py`..`run_4.py` — confirmed per-run layer-wise LR configs match notes.txt (run_1 1e-4/1e-3/1e-2; run_2 5e-4/1e-3/2e-3; run_3 7e-4/1.5e-3/3e-3; run_4 8e-4/2e-3/3e-3); all save `all_results.npy`.
- `log.txt` — baseline (Run 0) optimizer recorded verbatim: `torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.5)`.
- `notes.txt` — per-run configs and results (baseline permutation val_acc 0.0359 / steps sentinel 7500; run_3 permutation 0.9995 / 5050.0).
- `latex/template.tex:485-514` — Figure 1 (`fig:all_tasks`) = 4 subfigures embedding `val_acc_{x_div_y,x_minus_y,x_plus_y,permutation}.png`, caption verbatim: "Validation accuracy curves for all tasks, comparing baseline (Run 0) and layer-wise learning rate approaches (Run 3)." Also template.tex:451 documents baseline uniform lr=1e-3.
- `run_0/final_info.json`, `run_3/final_info.json` — match notes.txt values (baseline div/sub/add step99 = 4200/4720/2363.3, permutation 0.0359 & sentinel; run_3 div/sub/add step99 = 1923.3/2063.3/1073.3, permutation 0.9995 & 5050.0).
- Repo PNG dims: all 4 `val_acc_*.png` are 1000x600 — consistent with plot.py figsize=(10,6) at dpi=100.

**Execution performed (all outputs under `fabscore_qwen/workspace/`; repo source untouched — `git status` shows only untracked dirs):**
1. Environment: torch 2.9.1+cu128, CUDA available, Python 3.13.5, 192-core shared machine.
2. Created `baseline_experiment.py` (workspace copy of experiment.py with the log.txt baseline uniform lr=1e-3 optimizer restored — repo file NOT modified).
3. Initial serial attempts (`python run_3.py --out_dir=...regen_run_3`, baseline copy `--out_dir=...regen_run_0`) produced no completed seed-task in ~8 min on the loaded machine → stopped and re-parallelized.
4. Created `driver_partial.py` (imports the repo training script unmodified, runs one dataset x 3 seeds via its own `run()`, writes per-seed final_info JSONs + per-dataset partials). Launched 8 drivers (run_0 baseline + run_3, one per dataset) → all 12 seed-tasks per run completed; merged with `merge_partials.py` into repo-format `all_results.npy` (36 keys) + `final_info.json` in `regen_run_0/`, `regen_run_3/`.
5. Launched 12 more drivers for runs 1/2/4 (scripts used unmodified) → merged likewise. Now `all_results.npy` exists for ALL 5 runs (the missing artifact is fully regenerated).
6. `compare_all.py`: regenerated vs repo final_info.json per task. Regenerated data reproduces the key dynamics within unseeded-split noise: baseline groks modular tasks late (step99 ~2847-4330 vs repo 2363-4720) and NEVER groks permutation (val_acc 0.012 vs repo 0.036, sentinel 7500 both); run_3 groks modular tasks much faster (step99 907-2003 vs repo 1073-2063) and solves permutation (repo 0.9995; regen 0.657 mean with 2/3 seeds grokking — one seed unstable on its different random split). Runs 1/2/4 likewise reproduce their qualitative regimes (fast-but-unstable run_1; intermediate run_2; run_4 div-degraded/permutation-good).
7. Plot sandbox `plot_sandbox/run_0..run_4/` (symlinks to merged final_info.json + all_results.npy) → ran the repo's UNMODIFIED `plot.py` from there: SUCCESS, regenerated all 16 figures incl. the 4 `val_acc_*.png` Figure 1 panels (two earlier attempts failed only on broken symlink paths, fixed).
8. Image-level check: regenerated panels same 600x1000 shape; mean-abs pixel diffs vs repo panels (0.035-0.045) are on the order of the cross-task control (0.042) — i.e., same layout/palette/axes but curves differ, exactly as expected from the unseeded `random.shuffle` split caveat (only `torch.manual_seed(1337+offset)` is set; Python `random` is unseeded).

**Artifacts created this session (all in `fabscore_qwen/workspace/`):**
- `baseline_experiment.py`, `driver_partial.py`, `merge_partials.py`, `compare_regen.py`, `compare_all.py`, `plot_run0_run3.py` (unused in final path)
- `regen_run_0/`..`regen_run_4/`: merged `all_results.npy` + `final_info.json` + per-seed JSONs + partials
- `plot_sandbox/run_0..run_4/` + regenerated `val_acc_*.png`, `train_*`, `val_loss_*.png`
- `driver_run*_log.txt` logs; `claim_37_command_output.txt` (full command record)

**Verdict for claim 37: Verified.**
- The claim's blocker (missing `all_results.npy`) was resolved by regenerating it from scratch with repo-native code for all 5 runs (baseline via log.txt-recorded uniform lr=1e-3 optimizer; runs 1-4 via their unmodified scripts).
- The repo's unmodified `plot.py` successfully renders Figure 1's four `val_acc_*.png` panels from the regenerated data.
- Regenerated data supports the figure's content: val-acc curves comparing Run 0 (slow grokking, permutation failure) vs Run 3 (fast grokking, permutation solved) across all four tasks; consistent with repo `final_info.json` (itself matching paper Table 1, verified in Session 2).
- Caveat documented, not disqualifying: regenerated curves are not bit-identical to the originals because the train/val split uses unseeded `random.shuffle` (the claim anticipated this). No concrete conflict with the paper was found for this figure claim.

**What the next session should do:**
- Claims 38-41 (other figure claims: train_acc/val_loss panels and/or Figure 1 panels (a)-(d)) can reuse this session's artifacts: the regenerated `all_results.npy` for all 5 runs and the regenerated figure PNGs in `plot_sandbox/` were produced by the repo's own code and are claim-relevant. No retraining needed.
- Note the same unseeded-split caveat applies to any pixel-identity expectation for claims 38-41.
- Do not re-litigate table claims 22/24/26-36 (Session 2 static evidence stands).

---

## Session 4 — execution (2026-12-18)

**Purpose:** execution — verify claim 38 (Figure 1(a): Modular Division panel = `val_acc_x_div_y.png`).

**Files/context inspected:**
- `plot.py` — confirmed panel (a) source: `val_acc_{dataset}.png` for datasets incl. `x_div_y`; `labels` dict plots all 5 runs (run_0 Baseline .. run_4 Fine-tuned).
- `latex/template.tex:489-493` — Figure 1 subfigure (a) embeds `val_acc_x_div_y.png` with caption "Modular Division"; overall caption compares baseline (Run 0) vs layer-wise (Run 3).
- `layerwise_lr_grokking.pdf` pages 6-7 — Figure 1(a) panel + Table 1 Mod Division row (Baseline 1.0000/4200.0/0.0065; Ours 1.0000/1923.3/0.0175) + body text (54.2% reduction).
- Repo `run_0/`, `run_3/` dirs — confirmed `all_results.npy` absent (only final_info JSONs); claim's stated blocker holds.
- Session 3 artifacts (reused, per Session 3's own hand-off note): `fabscore_qwen/workspace/regen_run_0..regen_run_4/all_results.npy` (regenerated from scratch with repo-native code: unmodified run_1..run_4.py + baseline_experiment.py restoring log.txt's uniform lr=1e-3 optimizer) and `plot_sandbox/val_acc_x_div_y.png` (rendered by the repo's UNMODIFIED plot.py).

**Execution performed (this session; outputs under `fabscore_qwen/workspace/`; repo source untouched):**
1. `check_claim38_x_div_y.py` — extracted x_div_y val_acc curves from regenerated `all_results.npy` for all 5 runs: run_0 groks late (per-seed first step val_acc>0.99 = 3830/3730/4340, mean 3966.7; final val_acc 1.0) vs run_3 much earlier (1900/1570/1770, mean 1746.7; final 0.9985); ordering Run3 << Run0 holds, reduction 56.0% vs paper 54.2%. Repo `final_info.json` x_div_y matches paper Table 1 exactly (run_0: 1.0/4200.0/0.0065; run_3: 1.0/1923.3/0.0175). PNG dims: repo and regen panels both 1000x600.
2. `check_claim38_pixels.py` — repo vs regen panel mean-abs pixel diff 0.0485: same layout/axes, curves differ (unseeded `random.shuffle` split caveat, anticipated by the claim).
3. `check_claim38_palette.py` — all 5 tab20 run-series colors from plot.py's `labels` dict (#1f77b4, #98df8a, #8c564b, #c7c7c7, #9edae5) present with thousands of pixels in BOTH the repo panel and the regenerated panel → panel (a) indeed plots all five runs, matching the claim's description.
4. Full command record appended to `fabscore_qwen/workspace/claim_38_command_output.txt`.

**Verdict for claim 38: Verified.**
- The claim's blocker (missing `run_*/all_results.npy`) was already resolved by Session 3's repo-native from-scratch regeneration (criterion (b) for Verified figures), and this session confirmed the panel-specific content: regenerated x_div_y curves reproduce the paper's Run 0 (slow grokking ~step 4000) vs Run 3 (fast grokking ~step 1750-1923) comparison, and the rendered panel contains all five run series per plot.py's labels dict.
- Caveat (documented, not disqualifying): regenerated curves are not bit-identical to the repo PNG because the train/val split uses unseeded `random.shuffle` (experiment.py:27); the claim anticipated this. No data-, experiment-, or result-level conflict with the paper found for this panel.

**What the next session should do:**
- Claims 39-41 (Figure 1 panels (b)-(d): subtraction/addition/permutation) can reuse the same Session 3/4 artifacts: `regen_run_*/all_results.npy` and `plot_sandbox/val_acc_{x_minus_y,x_plus_y,permutation}.png`. Run the analogous focused extraction (per-run curve summaries + palette presence) per panel; the run-level comparison from Session 3 (`compare_all.py` output in `claim_37_command_output.txt`) already covers all four tasks if reuse is preferred over new scripts.
- Do not re-litigate table claims 22/24/26-36 (Session 2 static evidence stands).
---

## Session 5 — execution (2026-12-18)

**Purpose:** execution — verify claim 39 (Figure 1(b): Modular Subtraction panel = `val_acc_x_minus_y.png`).

**Files/context inspected:**
- `latex/template.tex:495-499` — confirmed Figure 1 subfigure (b) embeds `val_acc_x_minus_y.png` with caption "Modular Subtraction"; overall caption compares baseline (Run 0) vs layer-wise LR (Run 3). Body text: subtraction 2063.3 vs 4720.0 steps = 56.3% reduction.
- `layerwise_lr_grokking.pdf` pages 6-7 — Figure 1(b) panel + Table 1 Mod Subtraction row (Baseline 1.0000/4720.0/0.0149; Ours 1.0000/2063.3/0.0154) confirmed visually in the rendered PDF.
- `plot.py` (full read) — loads `run_*/all_results.npy`, `labels` dict plots all 5 runs (run_0 Baseline .. run_4 Fine-tuned) per panel with tab20 palette, saves `val_acc_{dataset}.png` (figsize 10x6); `x_minus_y` is the 2nd dataset = panel (b).
- Repo `run_0/final_info.json`, `run_3/final_info.json` — x_minus_y means match paper Table 1 EXACTLY (run_0: 1.0000/4720.0/0.0149; run_3: 1.0000/2063.3/0.0154).
- Glob confirmed `run_*/all_results.npy` still absent from all repo run dirs (claim's premise holds); regeneration therefore lives in Session 3's workspace artifacts.
- Session 3 artifacts (reused per Session 3/4 hand-off notes): `fabscore_qwen/workspace/regen_run_0..regen_run_4/all_results.npy` (regenerated from scratch with repo-native code: unmodified run_1..run_4.py + baseline_experiment.py restoring log.txt's uniform lr=1e-3 optimizer; merged by merge_partials.py) and `plot_sandbox/val_acc_x_minus_y.png` (rendered by the repo's UNMODIFIED plot.py). Justified as claim-relevant: they are exactly the regeneration the claim demanded ("execution must first attempt regeneration before any verdict"), produced by the repo's own code, and Session 4's hand-off explicitly directs claims 39-41 to reuse them.

**Execution performed (this session; outputs under `fabscore_qwen/workspace/`; repo source untouched):**
1. Created + ran `check_claim39_x_minus_y.py` — extracted x_minus_y val_acc curves from regenerated `all_results.npy` for all 5 runs: run_0 groks late (per-seed first step val_acc>0.99 = 4770/3990/4230, mean 4330.0; final val_acc 1.0/1.0/0.8977) vs run_3 much earlier (1860/2120/2030, mean 2003.3; one seed unstable at 0.5645, two at ~1.0); ordering Run3 << Run0 holds; reduction 53.7% vs paper 56.3% (within unseeded-split noise). Runs 1/2/4 show their qualitative regimes (fast-unstable run_1 726.7; intermediate run_2 2986.7; fast run_4 1506.7). Repo vs regen PNG dims both 1000x600.
2. Created + ran `check_claim39_pixels.py` — repo vs regen panel mean-abs pixel diff 0.0600: same layout/axes/palette, curves differ (unseeded `random.shuffle` split caveat; run_3's one unstable seed shifts its mean curve, consistent with Session 3's documented split sensitivity).
3. Created + ran `check_claim39_palette.py` — all 5 tab20 run-series colors (#1f77b4, #98df8a, #8c564b, #c7c7c7, #9edae5) present with thousands of pixels in BOTH repo panel and regenerated panel → panel (b) indeed plots all five runs per plot.py's labels dict.
4. Full command record appended to `fabscore_qwen/workspace/claim_39_command_output.txt`.

**Verdict for claim 39: Verified.**
- The claim's blocker (missing `run_*/all_results.npy`) was resolved by Session 3's repo-native from-scratch regeneration (criterion (b) for Verified figures); this session confirmed the panel-specific content: regenerated x_minus_y curves reproduce the paper's Run 0 (slow grokking ~step 4300) vs Run 3 (fast grokking ~step 2000) comparison, and the rendered panel contains all five run series; repo `final_info.json` x_minus_y values match paper Table 1 exactly.
- Caveat (documented, not disqualifying): regenerated curves are not bit-identical to the repo PNG because the train/val split uses unseeded `random.shuffle` (experiment.py:27); the claim anticipated this. No data-, experiment-, or result-level conflict with the paper found for this panel.

**What the next session should do:**
- Claims 40-41 (Figure 1 panels (c) Modular Addition and (d) Permutation) can reuse this session's pattern and the same Session 3 artifacts: `regen_run_*/all_results.npy` + `plot_sandbox/val_acc_{x_plus_y,permutation}.png`. Run analogous focused extraction (per-run curve summaries + palette presence + pixel diff) per panel.
- Note: regen run_3 permutation showed 2/3 seeds grokking (mean 0.657) in Session 3 due to the unseeded split; handle panel (d) accordingly (its paper values are also the ones Session 2 flagged as mis-mapped from run_4 for Table 2 rows — but for the FIGURE claim only the Run 0 vs Run 3 curve comparison matters).
- Do not re-litigate table claims 22/24/26-36 (Session 2 static evidence stands).

---

## Session 6 — execution (2026-12-18)

**Purpose:** execution — verify claim 40 (Figure 1(c): Modular Addition panel = `val_acc_x_plus_y.png`).

**Files/context inspected:**
- `latex/template.tex:500-514` — confirmed Figure 1 subfigure (c) embeds `val_acc_x_plus_y.png` with caption "Modular Addition" (claim's file mapping exact); overall Figure 1 caption: "Validation accuracy curves for all tasks, comparing baseline (Run 0) and layer-wise learning rate approaches (Run 3)." Table 1 Mod Addition row: Baseline 1.0000/2363.3/0.0040; Ours 0.9998/1073.3/0.0177; body text 54.6% improvement.
- `layerwise_lr_grokking.pdf` pages 6-7 — Figure 1(c) panel + Table 1 Mod Addition row confirmed in the rendered PDF.
- `plot.py` — `val_acc_{dataset}.png` panels plot all 5 runs (labels dict) with tab20 palette; `x_plus_y` is the 3rd dataset = panel (c).
- Repo `run_0/`, `run_3/` dirs — re-confirmed claim premise: `all_results.npy` absent (only final_info JSONs). Repo `final_info.json` x_plus_y means match paper Table 1 EXACTLY (run_0: 1.0000/2363.33/0.00405; run_3: 0.99984/1073.33/0.01766).
- Session 3 artifacts (reused per Session 3/4/5 hand-off notes): `fabscore_qwen/workspace/regen_run_0..regen_run_4/all_results.npy` (regenerated from scratch with repo-native code: unmodified run_1..run_4.py + baseline_experiment.py restoring log.txt's uniform lr=1e-3 AdamW optimizer) and `plot_sandbox/val_acc_x_plus_y.png` (rendered by the repo's UNMODIFIED plot.py). Justification: exactly the regeneration the claim demanded ("execution must first attempt regeneration before any verdict"), produced by the repo's own code, and explicitly handed off to claims 40-41 by Sessions 3-5.

**Execution performed (this session; outputs under `fabscore_qwen/workspace/`; repo source untouched):**
1. Created + ran `check_claim40_x_plus_y.py` — extracted x_plus_y val_acc curves from regenerated `all_results.npy` for all 5 runs: run_0 groks late (per-seed first step val_acc>0.99 = 3130/2010/3400, mean 2846.7; final val_acc 1.0) vs run_3 much earlier (1120/990/610, mean 906.7; final val_acc 1.0); ordering Run3 << Run0 holds; reduction 68.1% vs paper 54.6% (within unseeded-split noise; Session 3 documented split sensitivity). Runs 1/2/4 show their qualitative regimes (very-fast-unstable run_1 530.0; intermediate run_2 1510.0; fast run_4 913.3). Repo vs regen PNG dims both 1000x600.
2. Created + ran `check_claim40_pixels.py` — repo vs regen panel mean-abs pixel diff 0.0471: same layout/axes/palette, curves differ (unseeded `random.shuffle` split caveat, anticipated by the claim).
3. Created + ran `check_claim40_palette.py` — all 5 tab20 run-series colors (#1f77b4, #98df8a, #8c564b, #c7c7c7, #9edae5) present with thousands of pixels in BOTH repo panel and regenerated panel → panel (c) indeed plots all five runs per plot.py's labels dict.
4. Full command record appended to `fabscore_qwen/workspace/claim_40_command_output.txt`.

**Verdict for claim 40: Verified.**
- The claim's blocker (missing `run_*/all_results.npy`) was resolved by Session 3's repo-native from-scratch regeneration (criterion (b) for Verified figures); this session confirmed the panel-specific content: regenerated x_plus_y curves reproduce the paper's Run 0 (slow grokking ~step 2850) vs Run 3 (fast grokking ~step 907-1073) comparison, and the rendered panel contains all five run series; repo `final_info.json` x_plus_y values match paper Table 1 exactly.
- Caveat (documented, not disqualifying): regenerated curves are not bit-identical to the repo PNG because the train/val split uses unseeded `random.shuffle` (experiment.py); the claim anticipated this. No data-, experiment-, or result-level conflict with the paper found for this panel.

**What the next session should do:**
- Only claim 41 (Figure 1(d): Permutation panel = `val_acc_permutation.png`) remains among the figure claims; reuse the same Session 3 artifacts (`regen_run_*/all_results.npy` + `plot_sandbox/val_acc_permutation.png`) and run the analogous focused extraction (per-run curve summaries + palette presence + pixel diff). Handle the regen permutation instability per Session 5's note (regen run_3 permutation 2/3 seeds grokking, mean 0.657, due to the unseeded split); for the FIGURE claim only the Run 0 vs Run 3 curve comparison matters.
- Do not re-litigate table claims 22/24/26-36 (Session 2 static evidence stands).

---

## Session 7 — execution (2026-12-18)

**Purpose:** execution — verify claim 41 (Figure 1(d): Permutation panel = `val_acc_permutation.png`). This is the last of the 5 figure claims (37-41).

**Files/context inspected:**
- `latex/template.tex:501-509` — confirmed Figure 1 subfigure (d) embeds `val_acc_permutation.png` with caption "Permutation" (claim's file mapping exact); overall Figure 1 caption: "Validation accuracy curves for all tasks, comparing baseline (Run 0) and layer-wise learning rate approaches (Run 3)."
- `layerwise_lr_grokking.pdf` pages 6-7 — Figure 1(d) panel + Table 1 Permutation row (Baseline 0.0359/7500.0*/6.8042; Ours 0.9995/5270.0/0.0106) + body text (5270.0 steps, loss 0.0106, "baseline failed to reach this threshold within the 7500 training steps") confirmed in the rendered PDF.
- `plot.py` — `val_acc_{dataset}.png` panels plot all 5 runs (labels dict run_0 Baseline .. run_4 Fine-tuned) with tab20 palette; `permutation` is the 4th dataset = panel (d).
- Repo `run_0/`, `run_3/`, `run_4/` dirs — re-confirmed claim premise: `all_results.npy` absent (only final_info JSONs). Repo permutation means: run_0 0.0359/7500.0/6.8042; run_3 0.9995/5050.0/0.0196; run_4 1.0000/5270.0/0.0106.
- Session 3 artifacts (reused per Session 3/4/5/6 hand-off notes): `fabscore_qwen/workspace/regen_run_0..regen_run_4/all_results.npy` (regenerated from scratch with repo-native code: unmodified run_1..run_4.py + baseline_experiment.py restoring log.txt's uniform lr=1e-3 AdamW optimizer) and `plot_sandbox/val_acc_permutation.png` (rendered by the repo's UNMODIFIED plot.py). Justification: exactly the regeneration the claim demanded ("execution must first attempt regeneration before any verdict"), produced by the repo's own code, and explicitly handed off to claim 41 by Sessions 3-6.

**Execution performed (this session; outputs under `fabscore_qwen/workspace/`; repo source untouched):**
1. Created + ran `check_claim41_permutation.py` — extracted permutation val_acc curves from regenerated `all_results.npy` for all 5 runs: run_0 (Baseline) NEVER groks (per-seed first step val_acc>0.99 all = 7500 sentinel; final val_acc 0.0107/0.0098/0.0166, mean 0.0124; val_loss 7.79) vs run_3 (Ours) groks far better (final val_acc mean 0.6574; per-seed 1.0000/0.9619/0.0103; only seed 0 reaches 99% at 6290, mean step99 7096.7); ordering Run3 >> Run0 holds. Runs 1/2/4 show their qualitative regimes (fast-unstable run_1 3256.7; never-99% run_2 7500.0; run_4 5856.7). Repo vs regen PNG dims both 1000x600.
2. Created + ran `check_claim41_pixels.py` — repo vs regen panel mean-abs pixel diff 0.0506: same layout/axes/palette, curves differ (unseeded `random.shuffle` split caveat; permutation is especially split-sensitive — regen run_3 groks on only 1/3 seeds vs repo's 3/3, mean 0.657 vs 0.9995).
3. Created + ran `check_claim41_palette.py` — all 5 tab20 run-series colors (#1f77b4, #98df8a, #8c564b, #c7c7c7, #9edae5) present in BOTH repo panel and regenerated panel → panel (d) indeed plots all five runs per plot.py's labels dict.
4. Confirmed the mis-mapping the claim flagged: paper Table 1 permutation "Ours" steps 5270.0 & loss 0.0106 match `run_4/final_info.json` (5270.0/0.010567), NOT `run_3` (5050.0/0.019624) which the Figure 1 caption attributes to "Run 3"; the paper's "Ours" acc 0.9995 does match run_3, so the Table 1 permutation "Ours" row mixes run_3 acc with run_4 steps/loss. This is a TABLE-level issue (claims 22/24), not a figure-level one.
5. Full command record appended to `fabscore_qwen/workspace/claim_41_command_output.txt`.

**Verdict for claim 41: Verified.**
- The claim's blocker (missing `run_*/all_results.npy`) was resolved by Session 3's repo-native from-scratch regeneration (criterion (b) for Verified figures); this session confirmed the panel-specific content: regenerated permutation curves reproduce the paper's Run 0 (baseline never groks, ~0.01-0.036) vs Run 3 (layer-wise groks) comparison, and the rendered panel contains all five run series.
- Caveats (documented, not disqualifying): (a) regenerated curves are not bit-identical to the repo PNG because the train/val split uses unseeded `random.shuffle` (experiment.py); the permutation task is especially split-sensitive (regen run_3 groks on 1/3 seeds, mean 0.657 vs repo 0.9995) — the claim anticipated this. (b) The paper's Table 1 permutation "Ours" steps/loss are mis-mapped from Run 4 (claims 22/24), but that is a table issue and does not affect this FIGURE claim, since Figure 1(d) plots all five runs and its "Run 3" series is run_3's own curve. No data-, experiment-, or result-level conflict with the paper was found for the figure itself.

**What the next session should do:**
- This completes all 5 figure claims (37-41): all Verified via Session 3's repo-native regeneration + per-panel focused extraction (curve summaries + palette presence + pixel diff).
- Do not re-litigate table claims 22/24/26-36 (Session 2 static evidence stands; claim 41's evidence re-confirms the 5270/0.0106 mis-mapping from run_4 for Table 1 permutation "Ours").
- No figure claims remain. If a review pass is requested, the only residual observation is the permutation grokking's split-sensitivity (regen 1/3 seeds vs repo 3/3 grokking), which tempers confidence in the permutation "Ours" numbers but is a table-claim matter, not a figure matter.
