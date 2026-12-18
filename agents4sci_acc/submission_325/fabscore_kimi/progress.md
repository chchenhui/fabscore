# Progress Log

## Session 1 — extraction (2026-12-18)

- **Session purpose**: extraction
- **Paper/context inspected**: `325_Scalable_Oversight_in_Mult.pdf` (12 pages, PDF, LaTeX-produced). Extracted full text via `pdftotext -layout` to `/tmp/paper.txt` and read all 691 lines. The paper proposes Hierarchical Delegated Oversight (HDO) with experiments in Section 6 (WebArena, AgentBench) and additional results in Appendix G.
- **JSON files created/updated**: `fabscore_kimi/fs_extracted.json` (new), with 41 table entries, 2 figure entries, 5 results-section claims.
- **Extraction decisions**:
  - Tables: Table 1 (WebArena, 5 methods × 4 metrics), Table 2 (AgentBench, 3 methods × 3 metrics), Table 4 (error taxonomy counts). Table 3 was skipped because it lists hyperparameters (depth cap, thresholds, redundancy probability), i.e., setup values, not experimental results.
  - Figures: Figure 1 (hierarchy of entailment games) and Figure 2 (Pareto frontier of oversight risk vs. cost), recorded by label + caption since the source is a PDF.
  - Results section: kept only claims not already captured in tables — 28% hallucination reduction, zero observed policy violations, >4k-token budget dominance, and the 8/10 vs 3/10 collusion-detection counts. Skipped numeric claims duplicating tables (token costs 7.5k/15k/6k, 80% lie detection, 90% vs 75–78% optimal rate), setup values (p_red = 0.25, dmax ∈ {2,3}, 50 tasks), captions, and qualitative-only statements.
- **Next session should do**: verification/analysis pass — cross-check extracted values against the PDF (and any supplementary materials under `325_Scalable_Oversight_in_Mult_Supplementary Material/`), assess whether claims are supported/fabricated, and write analysis outputs per the fabscore pipeline (cf. `fabscore_claude/` and `fabscore_codex/` for the expected file set: `fs_analysis.json`, `fs_execution.json`, `fs_summary.json`, logs).

## Session 2 — analysis (2026-12-18)

- **Session purpose**: analysis (static analysis only; no code executed)
- **Files/context inspected**:
  - Paper: `325_Scalable_Oversight_in_Mult.pdf` via `pdftotext -layout` (691 lines) — Section 6 methodology/results (Tables 1-2, Figure 2), Appendix D/E/G (Table 3 hyperparameters, Table 4 error taxonomy), checklist.
  - Repo: `325_Scalable_Oversight_in_Mult_Supplementary Material/` in full — `README_FOR_REVIEWERS.md`, `submission_metadata.json`, `test_hdo_basic.py`, `scripts/hdo_demo.py`, `scripts/verify_reproducibility.py`, `documentation/Reproducibility_Statement.md`, `code/nsrag/hdo/evaluation.py`, `code/nsrag/hdo/verifiers.py` (partial), plus targeted greps over `code/` and docs.
- **Key findings**:
  - Grep for `WebArena|AgentBench` across the entire repository: **zero matches**. No benchmark harness, no 50-task suite, no 2-tracks-x-5-seeds protocol.
  - Only runnable experiment is `scripts/hdo_demo.py`: 6 hand-crafted synthetic scenarios with explicitly mock verifiers (`verifiers.py:176` "Mock NLI models"). `README_FOR_REVIEWERS.md` and `submission_metadata.json` admit demo metrics diverge from the paper (76.7% oversight accuracy vs claimed 95%; "100% hallucination reduction" vs claimed 28%).
  - No baseline implementations exist (no flat debate, no CoT+Verifier, no human-oversight proxy). `evaluation.py:90-96` hardcodes fictional `paper_baselines` (e.g. `baseline_hallucination_rate=0.35`) instead of measuring baselines.
  - No plotting code and no figure data files (matplotlib only listed in `requirements.txt`, never imported); the `outputs/` directory referenced by the README does not exist; no logs, checkpoints, or saved metrics anywhere.
  - `collusion_resistance.py` implements detection machinery, but no steganographic-injection stress-test script (10 attempts, 8/10 vs 3/10) exists.
- **JSON files created/updated**: `fabscore_kimi/fs_analysis.json` (new) — all 48 claims classified, validated as parseable JSON with each index 1-48 appearing exactly once.
- **Classification summary**: 47 claims `no_code_files` (all Table 1/2/4 numeric claims, Figure 2, and all 5 results-section claims — no implementation path and no claim-relevant artifacts exist for any of them); 1 claim `static_verifiable` (index 42, Figure 1 — conceptual architecture diagram whose components map one-to-one onto implemented modules: `hdo_system.py`, `debate_tree.py`, `verifiers.py`, `routing.py`, `aggregation.py`, `risk_bounds.py`). No fabrication verdicts issued, per the guardrail that absence of code/artifacts alone is not fabrication.
- **Recommended next step**: execution stage is unlikely to change verdicts — the only repo-native entrypoints (`test_hdo_basic.py`, `scripts/hdo_demo.py`, `scripts/verify_reproducibility.py`) exercise the mock demo, which by its own documentation cannot reproduce any paper number. If execution is attempted anyway, run `python3 test_hdo_basic.py` and `python3 scripts/hdo_demo.py` to confirm the demo produces divergent metrics (expected ~76.7% oversight accuracy, not the Table 1 values) and to document that no regeneration path to Tables 1/2/4 or Figure 2 exists. Final summary should treat the paper's empirical section as wholly unsupported by the repository.
