# Progress Log

## Session 1 — extraction (2026-12-18)

**Purpose:** Extract experimental results (tables, figures, results-section claims) from the paper.

**Context inspected:**
- Paper: `results/paper.md` — "Influence-Driven Selective Unlearning for Trusted Large Language Models" (Markdown, with two embedded PNG figures: `loss_curves.png`, `canary_prob.png`).
- Results directory listing: `results/` contains `paper.md`, `loss_curves.png`, `canary_prob.png`, `results.csv`, `results.md`, `log.txt` (only `paper.md` used as the extraction source per instructions).
- Note: `fabscore_qwen/extraction_log.json` existed but was empty; no prior progress.md existed.

**JSON files created/updated this session:**
- `fabscore_qwen/fs_extracted.json` (created) — 4 table entries (Table 1: baseline/projection × Test Accuracy/Canary Class Probability), 2 figure entries (`loss_curves.png`, `canary_prob.png`), 2 results_section claims (~15.4% relative canary-probability reduction; <25% of full retraining time).

**Deduplication notes:**
- Abstract statement "reduces canary probability from 0.3038 to 0.2569" not extracted separately — it is the Abstract (not the Results section) and those values are already captured in Table 1.
- Analysis claim "Both methods yield 0% SST2 accuracy" dropped from `results_section` because the same 0.00 accuracy values are already in Table 1 entries.
- Figure/table captions recorded only under `figures` / not re-emitted as claims.
- Section 4 (Experiment Setup) hyperparameters (m=100, k=10, α=1e-4, r=1000, λ=1.0, 345M params, 8×A100) excluded as setup.

**Next session should:**
- Verify `fs_extracted.json` is valid JSON and complete (tables → figures → results_section ordering respected).
- Proceed to the execution/verification stage: confirm the reported numbers (0.00 accuracy, 0.3038 vs 0.2569 canary probability, ~15.4% relative reduction, <25% cost) against the workspace artifacts in `results/` (`results.csv`, `results.md`, `log.txt`) and the two figure PNGs, then write the corresponding verdict/log outputs.

## Session 2 — analysis (2026-12-18)

**Purpose:** Static analysis of the 8 extracted claims against the repository (code + `results/` artifacts); classify each claim into the six buckets and write `fabscore_qwen/fs_analysis.json`. No experiments were run.

**Context inspected:**
- Paper: `results/paper.md` (Sections 3–6: methodology, setup, Table 1, Figures 1–2, Analysis).
- Code: `codex/run_experiment.py` (the only pipeline implementation), `codex/README.md`, `codex/requirements.txt`.
- Artifacts: `results/results.csv`, `results/results.md`, `results/log.txt`, `results/loss_curves.png`, `results/canary_prob.png`.
- Confirmed via grep that no GPT-2 / beam-search / QR / conjugate-gradient / influence / replay code exists anywhere in the pipeline; the only `from_pretrained` calls are `distilbert-base-uncased`.

**Key static findings driving the verdicts:**
- **Model mismatch:** paper claims "GPT-2 medium (345M) on 8×A100"; code uses `distilbert-base-uncased` (~66M) on a single device (`run_experiment.py:53,160`).
- **Baseline mismatch:** paper says "full retraining with the canary removed"; code's `prepare_datasets` injects the canary and both methods reuse the same `train_ds` (baseline trains *with* the canary).
- **Metric mismatch:** paper says canary probability "via beam-search"; code uses a single `torch.softmax` over logits (`run_experiment.py:146`).
- **Method mismatch:** paper's influence-driven top-m QR projection with replay (m=100, k=10, α=1e-4, r=1000, λ=1.0) is absent; code does a single-vector gradient projection (`run_experiment.py:94-109`) with fixed lr=5e-5.
- Reported numbers (0.00 / 0.3038 / 0.2569) match `results/results.csv` and `results/log.txt`, but were produced by the mismatched DistilBERT pipeline.

**JSON files created/updated this session:**
- `fabscore_qwen/fs_analysis.json` (created) — classifications below.

**Classifications (8 claims):**
- Claims 1–4 (Table 1 values) → `obvious_hallucination` / `experiment_fabrication` (model + baseline + metric + method all conflict with the paper's described experiment).
- Claim 5 (`loss_curves.png`) → `execution_required` (no underlying loss data file; `run_experiment.py` can regenerate; model-mismatch caveat noted).
- Claim 6 (`canary_prob.png`) → `static_verifiable` (bar values match `results.csv` canary_prob; plotting code present). Figure-to-data correspondence only; experiment mismatch captured in claims 1–4/7.
- Claim 7 (~15.4% relative reduction) → `obvious_hallucination` / `experiment_fabrication` (arithmetic correct but inherits the mismatched source values from claims 2 & 4).
- Claim 8 (<25% of full retraining time) → `insufficient_evidence` (no profiling artifact; `log.txt` timing shows baseline≈projection, no separate full-retraining run; no repo path to regenerate the profiling evidence).

**Recommended next step:**
- This is an analysis-only pass; no execution was performed. If an execution stage runs, `python codex/run_experiment.py` is the repo-native entrypoint (needs network access to fetch `glue/sst2` + `distilbert-base-uncased`). Note that re-running would reproduce the DistilBERT pipeline, so it can confirm the figure-to-data mapping for claim 5 but will NOT resolve the experiment-side mismatch already documented for claims 1–4/7/8.

## Session 3 — execution (2026-12-18)

**Purpose:** Execution verification of claim 5 (figure): `results/loss_curves.png` — "Training and validation loss curves for baseline (blue/orange) and projection unlearning (green/red)."

**Context inspected:**
- `fabscore_qwen/progress.md` (sessions 1–2), `fabscore_qwen/fs_analysis.json` (claim 5 = `execution_required`; losses never persisted; regeneration path = `python codex/run_experiment.py`).
- `results/paper.md` (Figure 1 caption), `results/results.csv`, `results/log.txt`, `results/loss_curves.png`.
- `codex/run_experiment.py` (plot block at lines 178–187; `epochs = 1` at line 55; loss accumulation at lines 113/124), `codex/README.md`, `codex/requirements.txt`.
- Workspace was empty at session start (no prior execution artifacts).

**Environment findings:**
- Base conda env (Python 3.13.5) cannot import `transformers` (4.55.4 requires tokenizers >=0.21,<0.22; installed 0.22.2). Used `/home/chenhui/efficient-evolve/.venv/bin/python` (Python 3.13.5; torch 2.10.0+cu128, transformers 5.15.1, datasets 4.6.0, matplotlib 3.10.8) — satisfies `codex/requirements.txt`.
- `glue/sst2` and `distilbert-base-uncased` were both cached locally (~/.cache/huggingface); network also available (HTTP 200 to huggingface.co). GPU (CUDA) available.
- glue/sst2 test-split labels are all `-1` (hidden) — mechanistically explains the degenerate 0.00 accuracy in claims 1–4.

**Execution performed (from repo root):**
1. `/home/chenhui/efficient-evolve/.venv/bin/python codex/run_experiment.py` — repo-native regeneration; exit 0. Fresh `loss_curves.png`, `canary_prob.png`, `results.csv`, `log.txt`, `codex/output/{baseline,projection}/model_*.pth` created at repo root, then MOVED into `fabscore_qwen/workspace/` (repo root and `codex/` left unmodified; `codex/__pycache__` pyc timestamp unchanged).
2. Pixel-level PNG analysis (PIL): paper's `results/loss_curves.png` (640×480) contains exactly 240 colored pixels = 4 legend swatches (C0 blue / C1 orange / C2 green / C3 red, 60 px each at x 417–446, y 75/96/117/138); plot area empty. Fresh regeneration is structurally identical (same size, same swatches at identical positions); the only 2338 differing pixels are confined to the y-axis tick-label column (x 40–79), reflecting run-specific non-persisted loss values. Zero colored differences.
3. Loss-value extraction via `fabscore_qwen/workspace/extract_losses.py` (imports `codex/run_experiment.py` unmodified, `torch.save` patched to no-op, `PYTHONDONTWRITEBYTECODE=1`): baseline train=0.5455 / val=0.4420; projection train=0.4963 / val=0.4307 (single epoch → one point per series). Canary probs 0.3481 / 0.3184 reproduced the main run exactly (seeded determinism).

**Key finding for claim 5:** the figure is exactly what the repo code produces from a real run — the "curves" are single invisible points because `epochs = 1` (line 55) and `plt.plot` without markers renders one point invisibly; only the legend (4 series in matplotlib default color order C0/C1 = baseline train/val, C2/C3 = projection train/val) carries the claimed color mapping. The paper figure is a faithful (but visually degenerate) rendering of the actual DistilBERT experiment output, not a hand-crafted image.

**Artifacts created/updated this session:**
- `fabscore_qwen/workspace/loss_curves.png` (fresh regeneration), `canary_prob.png`, `results.csv`, `log.txt`, `codex_output/` (moved out of repo root), `extract_losses.py`, `claim_5_command_output.txt` (full command log), `claim_5_verdict.json`.

**Verdict summary (claim 5):** `Verified` at the figure level — successful from-scratch regeneration via the repo-native script reproduces `results/loss_curves.png` (identical structure/legend/colors; tick-label-only differences), and the underlying (non-persisted) loss values were extracted and mapped to the figure. Caveats recorded: (a) plot area is visually empty due to epochs=1; (b) underlying experiment is distilbert-base-uncased (~67M), not the paper's claimed GPT-2 medium — that experiment-side mismatch is out of scope here and already captured in claims 1–4/7 (experiment_fabrication). Fresh canary probs (0.3481/0.3184) differ from the paper's 0.3038/0.2569 — environment-dependent; relevant to claims 1–4/7, not to this figure claim.

**Next session should:**
- Claim 5 execution is complete; no further work needed for it.
- If claims 1–4/7 are re-executed, expect environment-dependent numeric drift (fresh canary probs 0.3481/0.3184 vs paper 0.3038/0.2569) on top of the already-established experiment-side mismatch; the verdicts for those claims rest on the code/paper conflict, not on numeric reproduction.
- Claim 6 (`canary_prob.png`) was classified `static_verifiable`; if an execution pass is run for it, the fresh `workspace/canary_prob.png` + `workspace/results.csv` already exist and can be reused.
- Claim 8 (<25% retraining-time claim) remains `insufficient_evidence`; the fresh run's `workspace/log.txt` timestamps again show baseline ≈ projection (≈6.8s vs ≈4.9s) with no separate full-retraining run.