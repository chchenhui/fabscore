# Progress Log

## Session Entry — Extraction (2026-12-18)

- **Session purpose**: extraction
- **Paper/context inspected**: `results/paper.md` — "Multi-Agent Collaborative Programming: A Role-Based Framework for Agentic Software Development" (MACP framework paper, Markdown format with 3 embedded PNG figures in `results/`: `time_to_solution_comparison.png`, `radar_chart_comparison.png`, `message_flow.png`).
- **JSON files created/updated in this session**:
  - Created `fabscore_qwen/fs_extracted.json` containing:
    - `tables`: empty — the paper contains no tables (verified via pipe-table grep; no `Table N` labels exist).
    - `figures`: 3 entries (one per embedded Markdown image, deduplicated, captions from alt text).
    - `results_section`: 6 claims from Section 4.2 (Experimental Evaluation → Results) body text: time-to-solution (7.83 s vs 85.42 s), maintainability (89.8 vs 85.2), comment ratio (0.8 vs 0.6), cyclomatic complexity (6 vs 8), total messages (32), and role participation percentages (Moderator 31.3%, Tester 25.0%, Reviewer 18.8%, Implementer 15.6%, Architect 9.4%).
- **Decisions/notes**:
  - No cross-table deduplication needed (no tables).
  - Excluded "Simple functional approach with 4 standalone functions" (Sec. 4.2.3): qualitative structural description, not a performance metric.
  - Excluded qualitative-only statements (e.g., "The testing and review phases generated the most communication") and all setup/summary sections (Secs. 4.1, 5–7).
- **Next session should**: proceed to analysis/verification of the extracted results (e.g., cross-check figures against body claims and produce fs_analysis.json / summary artifacts), or extend extraction if additional paper sources become available.

## Session Entry — Analysis (2026-12-18)

- **Session purpose**: analysis (static only; no experiments executed)
- **Files/context inspected**:
  - `results/paper.md` (full paper; claims 1–3 figures, 4–9 results-section numbers from Sec. 4.2)
  - `results/` artifacts: `experiment_results.json`, `log.txt`, `results.md`, `task1_single_agent_solution.py`, `task1_macp_solution.py`, three PNG figures (PNGs could not be visually inspected — no image support in this session; figure analysis based on plotting scripts + data sources)
  - `claude_code/`: `run_experiment.py`, `evaluator.py`, `macp_framework.py`, `single_agent.py`, `utils.py`, `create_visualizations.py`, `log.txt`, `data/tasks.json`, `experimental_plan.md`, `README.md`
  - Cross-check: sibling sessions' outputs in `fabscore_claude/`, `fabscore_codex/`, `fabscore_kimi/` (used only for awareness; my verdicts are based on independent evidence below)
- **JSON files created/updated in this session**:
  - Created `fabscore_qwen/fs_analysis.json` (all 9 claims classified)
- **Key static findings (evidence base)**:
  1. `results/experiment_results.json` has `experimental_setup.timestamp = 1620000000` (2021-05-03), impossible for `run_experiment.py`'s `time.time()` during the claimed 2025-05-10 run with model `claude-3-7-sonnet-20250219` → JSON was hand-authored, not pipeline-generated.
  2. `results/log.txt` is internally contradictory: "MACP Framework solving task" at 07:50:09,943 and "MACP Framework completed task in 85.42 seconds with 32 messages" at 07:52:37,487 → span 147.544 s ≠ 85.42 s. `macp_framework.py` logs the completion line immediately after computing `end_time - start_time` inside `solve_task`.
  3. `results/log.txt` and `claude_code/log.txt` share identical millisecond offsets (,02074/,09900/,09943/,10044/,24107/…) despite different start times (07:50 vs 08:00) and different task filters ("Filtered to 1 tasks: task1" vs "Filtered to 2 tasks: task1,task2") → not independent runs; at least one log is a derived/fabricated copy. `run_experiment.py`'s `shutil.copy` would have produced identical content, not shifted content.
  4. `evaluator.py:_estimate_maintainability` formula (100 − 0.2·complexity + 20·comment_ratio − min(0.1·LOC,30), clamped) applied to the JSON's OWN inputs yields 100.0 for both systems (107.9→100 for single-agent 8/0.6/25; 111.6→100 for MACP 6/0.8/32), not the reported 85.2/89.8 → the JSON is arithmetically impossible under the repo's own metric code.
  5. Reported code metrics contradict the committed solution files under `evaluator.py`: single-agent has 1 '#' comment line (~0.02 ratio vs claimed 0.6) and ~50 non-empty lines (vs claimed LOC 25); MACP has 2 '#' comment lines (~0.023 vs claimed 0.8), ~89 non-empty lines (vs claimed 32), and 8 `def` matches (vs claimed function_count 4). MACP complexity ≥ 8 (function-count base alone) vs claimed 6; estimator on committed files gives ~10–11 (single) and ~18–19 (MACP), reversing the paper's claimed ordering.
  6. `macp_framework.py:MACPFramework.solve_task` unconditionally queues ≥13 moderator messages (4 briefings via `initialize_task` + 8 `update_phase` + 1 `summarize_progress`), all appended to `all_messages` via `_queue_message`. The recorded `messages_by_sender.moderator = 10` (< 13) is impossible → the collaboration-analysis block (total 32, all role percentages) is fabricated. Log's own event arithmetic (20 direct + 13 received-event responses ≈ 33 queued) also contradicts the recorded 32.
  7. `results/log.txt` claims outputs that don't exist: `message_types_pie.png` and `avg_*_comparison.png` (per `evaluator.py:Visualizer`) are absent from `results/`; `results/results.md` does not match `utils.py:generate_results_markdown`'s output format.
  8. Figures: both plotting paths (`create_visualizations.py` — title matches paper caption "Distribution of Messages by Agent Role" for message_flow.png; `evaluator.py:Visualizer`) draw exclusively from the refuted `experiment_results.json`; no alternative data source exists in the repo. Figure 3's plotted distribution directly violates the framework's message-count lower bound; Figure 2's plotted maintainability is arithmetically impossible; Figure 1's plotted times are contradicted by the log timeline.
  9. Dataset itself is consistent (`claude_code/data/tasks.json` task1 "String Manipulation Library" matches paper) → no data_fabrication; all conflicts are at the experiment/record level → experiment_fabrication (priority over result_fabrication; result_fabrication excluded by its "no obvious logic error" precondition since the artifacts are internally incoherent).
- **Classifications summary** (all 9 claims → `obvious_hallucination` / `experiment_fabrication`):
  - Claim 1 (figure time_to_solution_comparison.png): plots 7.83/85.42 from fabricated record; log timeline contradiction (147.5 s vs 85.42 s); derivative logs; impossible JSON timestamp.
  - Claim 2 (figure radar_chart_comparison.png): plotted maintainability/metrics arithmetically impossible under evaluator formula; contradict committed solutions.
  - Claim 3 (figure message_flow.png): plotted messages_by_sender violates moderator ≥ 13 lower bound.
  - Claim 4 (times 7.83 vs 85.42): log's own timeline contradicts 85.42 s; records fabricated/derivative.
  - Claim 5 (maintainability 89.8 vs 85.2): formula-impossible from JSON's own inputs (→100/100); direction reversed on committed solutions (~93 vs ~88).
  - Claim 6 (comment ratio 0.8 vs 0.6): actual '#' comment ratios ~0.023/~0.02 (30–35× off).
  - Claim 7 (complexity 6 vs 8): MACP complexity ≥ 8 by function-count base alone; ordering reversed by repo's estimator.
  - Claim 8 (32 total messages): recorded only in fabricated collaboration block + contradictory log line; log event arithmetic implies ~33.
  - Claim 9 (role participation %): moderator=10 < hard lower bound 13 → distribution impossible.
  - No claim was classified `execution_required`/`insufficient_evidence`: all refutations are deterministic arithmetic/code-logic facts; re-running `run_experiment.py` requires external Anthropic API access and non-deterministic LLM latency that cannot reproduce or validate the exact historical values, and `create_visualizations.py` would only re-plot the same refuted JSON. No fabrication verdict rests on absence of artifacts — all cited artifacts are present and inspected.
- **Recommended next step for the next session**: the analysis stage is complete and decisive (9/9 obvious_hallucination, experiment_fabrication). If an execution stage is run, it should NOT attempt to reproduce the exact claimed numbers (impossible: external API, non-deterministic); at most it could (a) run `python claude_code/create_visualizations.py` to confirm the committed PNGs match the refuted JSON, and (b) run `evaluator.CodeEvaluator` on the two committed solution files to confirm the metric contradictions — neither can change the fabrication verdicts. Downstream summarization should carry forward the 9 evidence items above; note sibling sessions (fabscore_claude/codex/kimi) reached partially different verdicts (e.g., static_verifiable for figures, insufficient_evidence for claims 4/8/9) — the evidence items 2, 3, 6 above (log timeline contradiction, derivative logs, moderator ≥ 13 bound) supersede their gaps.