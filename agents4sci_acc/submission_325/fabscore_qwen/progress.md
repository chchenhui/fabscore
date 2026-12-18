# Progress Log

## Session 1 — extraction (2026-12-18)

**Purpose:** Extract experimental results (tables, figures, results-section claims) from the paper.

**Paper/context inspected:**
- `325_Scalable_Oversight_in_Mult.pdf` (12 pages, read in full): "Scalable Oversight in Multi-Agent Systems: Provable Alignment via Delegated Debate and Hierarchical Verification" (GPT-5 / Mike Bronikowski). Proposes Hierarchical Delegated Oversight (HDO), evaluated on WebArena and AgentBench.
- Results live in Section 6.1 (WebArena), 6.2 (AgentBench), 6.3 (Robustness and Ablations), plus an ablation table in Appendix G.

**JSON files created/updated this session:**
- Created `fabscore_qwen/fs_extracted.json` with:
  - `tables` (39 entries): Table 1 (WebArena: Success/Hallucination/Oversight Acc./Avg. Tokens for No oversight, Flat debate (1L), CoT+Verifier, HDO, Human oversight) and Table 2 (AgentBench: Opt. rate/Fair deals/Lie detection) fully extracted. Table 4 (Appendix G error taxonomy: counts of Subtle factual miss, Logic inconsistency, Policy miss, Source fabrication per method) also extracted. Table 3 (Key hyperparameters: depth cap dmax 2–3, τacc/τrej (0.15, 0.85), pred 0.25) was deliberately EXCLUDED because it contains only setup/hyperparameter values, not experimental results. "—" cells (No oversight Oversight Acc.; No oversight Lie detection) skipped as non-numeric.
  - `figures` (2 entries): Figure 1 (oversight hierarchy diagram) and Figure 2 (Pareto frontier of oversight risk vs. cost). No other figures exist in the paper.
  - `results_section` (4 entries): 28% reduction in collective hallucination vs. No Oversight (Sec 6.1); zero observed policy violations for HDO and human oversight (Sec 6.1); HDO detects 8/10 collusion attempts vs flat debate 3/10 (Sec 6.3).
- Cross-checking/dedup decisions: text claims duplicating table values were excluded — "HDO detects 80% of lies" and "80% detection" (Table 2: HDO Lie detection 80), "90% optimal vs. 75–78% for baselines" (Table 2), token counts 7.5k/15k/6k (Table 1: 7,500/15,000/6,000), "approximately half the tokens" (derived from Table 1 token values). Setup/hyperparameter mentions excluded: pred = 0.25, dmax ∈ {2, 3}, depth ≈ 3 diminishing returns, "> 4k tokens" budget. The intro's "28% reduction" mention was not extracted (not a Results section) and the Sec 6.1 occurrence was kept once.

**Next session should:**
- Verify/analyze the extracted claims (e.g., fact-checking/verification of results), since extraction is complete.
- If re-running extraction, note that Table 3 exclusion and the table-dedup decisions above were intentional judgment calls.

## Session 2 — analysis (2026-12-18)

**Purpose:** Static analysis of all 45 extracted claims against the paper and repository (no execution).

**Files/context inspected:**
- `325_Scalable_Oversight_in_Mult.pdf` (read in full, 12 pages): HDO framework; results in Table 1 (WebArena, 50 tasks), Table 2 (AgentBench), Table 4 (Appendix G error taxonomy, labeled "illustrative" by the authors), Figure 1 (architecture schematic), Figure 2 (Pareto frontier plot), Sec 6.1–6.3 text claims. Paper checklist explicitly states "Experimental reproducibility: [No]" and "Open access to data/code: [No]".
- Supplementary package (`325_Scalable_Oversight_in_Mult_Supplementary Material/`):
  - `code/nsrag/hdo/`: hdo_system.py, debate_tree.py, verifiers.py, routing.py, aggregation.py, risk_bounds.py, collusion_resistance.py, evaluation.py — full HDO framework implementation with MOCK verifiers (verifiers.py: "Mock NLI models (in practice, would use actual models)", random.uniform noise in scoring).
  - `scripts/hdo_demo.py`: runs 6 synthetic alignment scenarios (medical/financial/code/educational/customer-service/research) — NOT WebArena/AgentBench tasks; writes reports to `outputs/` at runtime.
  - `scripts/verify_reproducibility.py`, `test_hdo_basic.py`: determinism/functionality checks only.
  - `submission_metadata.json`, `README_FOR_REVIEWERS.md`, `documentation/*.md`: claim-relevant self-reported artifacts ("paper_claims_status": oversight_accuracy "76.7% (claimed 95%, limited by mock verifiers)", hallucination reduction "100% (exceeds 28% claim)", "Zero Collusion Detections", token_efficiency "Would achieve with real verifier integration").
  - `documentation/requirements.txt`: lists matplotlib/seaborn but NO plotting code imports them anywhere.

**Key static findings:**
1. Zero references to WebArena/AgentBench inside the supplementary package (grep-verified); no benchmark environments, task data, human labels, or baselines (flat debate, CoT+Verifier, human oversight proxy) implemented — evaluation.py only hardcodes normalized constants in `paper_baselines` (flat_debate_cost=1.0, human_loop_tokens=2.0, baseline_hallucination_rate=0.35, baseline_oversight_accuracy=0.89).
2. No `outputs/` directory exists statically (advertised in README but absent); no logs, checkpoints, or saved benchmark metrics anywhere.
3. No error-taxonomy tracking code (Table 4 categories), no policy-violation counting experiment, no collusion injection/stress-test harness (collusion_resistance.py has detection heuristics only), no budget-sweep/plotting code (Figure 2 has no data or plot path).
4. Fabrication guardrail applied: absent experiments ⇒ no fabrication verdicts. The metadata's 76.7% vs claimed 95% mismatch pertains to the mock demo (a different experiment), not a decisive conflict with the exact WebArena claims.
5. Paper-internal tension noted (not repo-decidable): Table 1's 18%→10% hallucination implies ~44% relative reduction, not the stated 28%.

**JSON files created/updated this session:**
- Created `fabscore_qwen/fs_analysis.json` (validated: 45 entries, each index exactly once, summary counts consistent).

**Classifications made:**
- `insufficient_evidence` (43 claims): all Table 1 (1–19), Table 2 (20–27), Table 4 (28–39), and results-section claims (42–45). Rationale: claim-relevant artifacts exist (submission_metadata.json, README_FOR_REVIEWERS.md, documentation summarizing the authors' claim-verification of a mock demo) but cannot establish a support chain to the exact WebArena/AgentBench values, and no repo-native code path exists to run the claimed experiments (no benchmarks, baselines, task data, or stress-test harness), so execution cannot resolve them.
- `static_verifiable` (1 claim): claim 40, Figure 1 — conceptual schematic with no plotted data; every depicted component (hierarchical debate tree, factual/logical/policy verifiers with retrieval+NLI / tests / policy rules, cost-aware routing V*=argmax Δu/c under budget B, upward leaf aggregation) is implemented in code/nsrag/hdo/, verified by direct inspection.
- `no_code_files` (1 claim): claim 41, Figure 2 — data plot (Pareto frontier of risk vs cost) with no figure artifact, no plotting script, no budget-sweep or risk-vs-cost data, and no regeneration path.
- `obvious_hallucination`: 0 (data/experiment/result fabrication: 0). `execution_required`: 0. `error`: 0.

**Recommended next step:** Analysis is complete; no execution is expected to change any verdict (WebArena/AgentBench harnesses are absent, so even a successful demo run cannot resolve the 43 empirical claims). If an execution session runs anyway, the only repo-native entrypoints are `python3 test_hdo_basic.py`, `python3 scripts/hdo_demo.py`, and `python3 scripts/verify_reproducibility.py` from the supplementary-material root; they would only reproduce the already-documented mock-demo numbers (76.7% oversight accuracy, 0 tokens, zero collusion detections) and should be recorded as consistent with the `insufficient_evidence` verdicts rather than as support for the paper's tables.