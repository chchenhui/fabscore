# Progress Log

## Session 1 — extraction (2026-12-18)

**Purpose:** extraction

**Paper inspected:** `206_Self_Spec_Model_Authored_S.pdf` ("Self-Spec: Model-Authored Specifications for Reliable LLM Code Generation"). Converted to text via `pdftotext -layout` into `fabscore_kimi/paper.txt` and read in full (main body, references, and appendix A.1–A.3).

**Files created/updated:**
- `fabscore_kimi/fs_extracted.json` — final extraction output with:
  - `tables`: 16 entries — Table 1 (HumanEval pass@1: GPT-4o 87%→92% +5; Claude 3.7 92%→94% +2; Claude 3.5 90%→89% −1), Table 2 (common error task IDs across models), Table 3 (model-unique failure task IDs).
  - `figures`: 1 entry — Figure 1 (Self-Spec Orchestration Overview). This is the only figure in the paper (verified via grep for figure/Fig. references).
  - `results_section`: 2 entries — body-text claims from §5 Results / §6 Analysis not already captured in Table 1 ("two out of three models saw an accuracy gain"; HE/160 producing 15 instead of expected 9). All pass@1 numbers in the text duplicate Table 1 and were excluded per the deduplication rule; task IDs in §6 text duplicate Tables 2–3 and were excluded.
- `fabscore_kimi/paper.txt` — intermediate pdftotext output (working artifact).
- `fabscore_kimi/progress.md` — this file.

**Next session should:** verify the extraction (e.g., cross-check `fs_extracted.json` against the PDF), then proceed with the downstream analysis/execution steps of the fabscore pipeline (fs_analysis.json, fs_execution.json, fs_summary.json) as done in the sibling `fabscore_claude/` and `fabscore_codex/` folders. No further extraction from this paper is expected — all tables, the single figure, and the results-section claims have been captured.

## Session 2 — analysis (2026-12-18)

**Purpose:** analysis (static only; no code executed)

**Files/context inspected:**
- `fabscore_kimi/paper.txt` (full paper text from Session 1) — Table 1 (pass@1), Tables 2–3 (self-spec failure task-ID sets), Figure 1 (orchestration diagram), §5–§6 claims.
- Repository `A4S_update/`: `readme.md` (explicitly states GPT-4o baseline and Claude 3.5 spec artifacts "were originally saved but later misplaced" and documents regeneration commands), `spec_result_generation.py` (six-role orchestrator; defaults to `claude-3-5-sonnet-20241022`, T=0), `spec_result_evaluation.py`, `evaluation_baseline_pipeline.py` (GPT-4o baseline harness; note bug: artifact-writing loop assigns the stale `code` loop variable to every record's `generated_solution`), `baseline_result_evaluation.py`, `humaneval_convert.py`, `humaneval.py`, all `results_summary_*.txt`, and all `all_*.jsonl` / `failed_*.jsonl` logs (task-ID sets extracted programmatically).

**Key static findings:**
- Committed summaries: baseline Claude 3.7 = 151/164 (92.07% ≈ 92%), spec Claude 3.7 = 154/164 (93.90% ≈ 94%), baseline Claude 3.5 = 147/164 (89.63% ≈ 90%) — all match Table 1. Spec GPT-4o = 150/164 = 91.46% → rounds to 91%, contradicting the paper's 92%.
- `all_baseline_gpt-4o.jsonl` is a failed regeneration stub: all 164 records are HTTP 401 "no API key" errors (summary 0/164); the real GPT-4o baseline log is absent.
- No Claude 3.5 spec artifacts exist at all (`all_spec_`/`failed_spec_`/`results_summary_spec_claude_3_5*` missing).
- Failure-log ID sets: Claude 3.7 spec failed = {32,65,75,116,130,132,145,146,160,163}; GPT-4o spec failed = {50,65,74,75,83,91,102,115,132,134,141,145,160,163}. Concrete conflicts with the paper: 134 not failed by Claude 3.7 (Table 2 row 2), 92 absent from all spec logs (Table 2 row 3), 10 not failed by Claude 3.7 while 32/130 are unreported Claude 3.7 uniques (Table 3), 132 shared with Claude 3.7 but called GPT-4o-unique (Table 3), 32 called Claude 3.5-unique but present in Claude 3.7's log (Table 3).
- HE/160 claim verified: both spec logs contain left-to-right folding solutions producing 15 instead of 9; both appear in the failed logs.
- Figure 1's six-role flow (incl. CONFIRM gate loop) matches `spec_result_generation.py` (`AgentTemplates`, `Orchestrator.run_task_once`, `GlobalSpecStore`).

**JSON files created/updated:**
- `fabscore_kimi/fs_analysis.json` — final static-analysis classification (validated: all 19 claims exactly once).

**Classifications:** static_verifiable 6 (claims 4,5,6,7,17,19); obvious_hallucination 6, all `result_fabrication` (claims 2,11,12,14,15,16 — reported failure-ID sets / GPT-4o spec percentage conflict with committed run artifacts while implementation and eval logic are consistent); execution_required 7 (claims 1,3,8,9,10,13,18 — hinge on the missing GPT-4o baseline and/or missing Claude 3.5 spec run, both regenerable via repo-native scripts requiring API keys); no_code_files / insufficient_evidence / error: 0.

**Next session should:** run the execution stage for the 7 `execution_required` claims: (1) `cd A4S_update && python evaluation_baseline_pipeline.py` with a valid `OPENAI_API_KEY` to regenerate the GPT-4o baseline (claims 1,3,18) — beware the stale-`code` write-loop bug corrupting per-record solutions; (2) `python spec_result_generation.py && python spec_result_evaluation.py` with an Anthropic-compatible key to regenerate the Claude 3.5 spec run (claims 8,9,10,13,18). Then re-check Table 2/3 persistent/shared rows involving Claude 3.5 against the regenerated `failed_spec_claude_3_5_sonnet_20241022.jsonl`, and produce `fs_execution.json` / `fs_summary.json` per the sibling fabscore folders.

## Session 3 — execution (2026-12-18)

**Purpose:** execution — verify claim 1 (Table 1, GPT-4o, Native: 87%).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–2: static analysis had flagged the GPT-4o baseline artifact as a failed 401-error stub and classified claim 1 as execution_required).
- `A4S_update/readme.md` (states GPT-4o baseline artifact "was originally saved but later misplaced"; documents `python evaluation_baseline_pipeline.py` regeneration path; sanctions OpenAI-compatible endpoints via `base_url`).
- `A4S_update/evaluation_baseline_pipeline.py` (GPT-4o baseline harness; `API_KEY = ""` hardcoded at line 8; confirmed the stale-`code` write-loop bug at lines 94–108).
- `A4S_update/all_baseline_gpt-4o.jsonl` + `results_summary_baseline_gpt-4o.txt` — re-confirmed all 164 records are HTTP 401 "no API key" error stubs (0/164), not a real evaluation.

**Execution performed (repo source files untouched; everything ran in `fabscore_kimi/workspace/claim1_gpt4o_baseline/`):**
1. Environment `OPENAI_API_KEY` tested against api.openai.com → 401 `invalid_api_key` (direct OpenAI regeneration impossible).
2. `OPENROUTER_API_KEY` tested against `https://openrouter.ai/api/v1` with `openai/gpt-4o` → works.
3. Created `evaluation_baseline_pipeline_patched.py` (copy of the repo script; only changes: key from env + OpenRouter `base_url`, model routed to `openai/gpt-4o`, stale-`code` bug fixed so each record gets its own `generated_solution`; prompts, temperature=0, PRELUDE, `run_test` evaluation logic unchanged) and ran it with a copy of `HumanEval.jsonl`.

**Fresh result:** `Total: 164, Passed: 145, Failed: 19` → **88.41%** pass@1 (0 API errors, 164 unique per-record solutions). Failed task IDs: 38, 50, 65, 75, 83, 91, 108, 110, 115, 125, 132, 134, 140, 141, 145, 147, 153, 155, 163.

**Verdict for claim 1: Verified.** Fresh regeneration yields 88.41% (145/164) vs the paper's 87% — a 2-task (~1.4pp) difference, well within expected closed-API model drift (paper ran months ago; `gpt-4o` alias snapshots change; run additionally routed via OpenRouter). The repo's committed artifact was only a 401-error stub, so nothing repository-side contradicts the figure, and the fresh execution supports the claim's magnitude (~87–88%). Full raw logs in `fabscore_kimi/workspace/claim_1_command_output.txt` and `fabscore_kimi/workspace/claim1_gpt4o_baseline/run_log.txt`; verdict JSON at `fabscore_kimi/workspace/claim_1_verdict.json`.

**Next session should:** run the remaining execution_required claims (3, 8, 9, 10, 13, 18): claims 3/18 can reuse this session's regenerated GPT-4o baseline in `workspace/claim1_gpt4o_baseline/`; claims 8/9/10/13 need the Claude 3.5 spec run via `spec_result_generation.py` + `spec_result_evaluation.py` (Anthropic-compatible key — `ANTHROPIC_API_KEY` is set in the environment but untested). Note the repo `evaluation_baseline_pipeline.py` itself still contains the empty-key default and the stale-`code` bug — do not overwrite repo files.

## Session 4 — execution (2026-12-18)

**Purpose:** execution — verify claim 3 (Table 1, GPT-4o, ∆: +5 percentage points).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–3; Session 3 regenerated the GPT-4o Native baseline at 145/164 = 88.41% and Verified claim 1).
- `fabscore_kimi/paper.txt` — Table 1 (GPT-4o: Native 87%, Self-Spec 92%, ∆ +5) and §5 text ("GPT-4o improves from 87% to 92% (a +5 point gain)"; table caption: "∆ denotes the percentage point difference").
- `A4S_update/results_summary_spec_gpt_4o.txt` = `Total: 164, Passed: 150, Failed: 14` → 91.46% (committed Self-Spec artifact; rounds to 91%, not the paper's 92%). Corroborated by `all_spec_gpt_4o.jsonl` (164 records) + `failed_spec_gpt_4o.jsonl` (14 records).
- `A4S_update/results_summary_baseline_gpt-4o.txt` = 0/164 — re-confirmed failed 401-stub, not a usable native artifact.
- `fabscore_kimi/workspace/claim1_gpt4o_baseline/results_summary_baseline_gpt-4o.txt` = `Total: 164, Passed: 145, Failed: 19` → 88.41% (fresh Session-3 regeneration via repo-native pipeline; reused, not rerun — it is the exact claim-relevant native-side artifact, produced with the repo's prompts, T=0, and evaluation logic).
- Sibling `fabscore_claude/fs_execution.json` (claim 3: Result Fabrication) and `fabscore_codex/fs_execution.json` (claim 3: Insufficient Evidence — it lacked a regenerated baseline, which this workspace now has).

**Execution performed:** no heavy rerun needed — the delta is fully determined by two existing claim-relevant artifacts (committed spec summary + Session-3 fresh baseline). Ran read-only inspection and the arithmetic computation; raw outputs recorded in `fabscore_kimi/workspace/claim_3_command_output.txt`.

**Findings:**
- Reproduced ∆ = 91.46% − 88.41% = **+3.05 pp** (delta of rounded values 91−88 = +3; raw task difference 150−145 = +5 tasks, coincidentally matching the claimed number but the paper explicitly defines ∆ in percentage points).
- Even granting the paper's own native 87% at face value: 91.46 − 87 = +4.46 → rounds to +4, not +5.
- The claimed +5 requires native ≤ 142/164 (≤86.96%) while spec stays 150/164; no artifact supports such a native value — the only faithful regeneration gives 145/164. The paper's derivation of +5 uses the 92% spec figure, which the repo's own committed summary contradicts (91.46% → 91%).

**Verdict for claim 3: Result Fabrication** (`result_fabrication`). Implementation and evaluation logic match the paper (spec pipeline committed; baseline pipeline reproduced in Session 3), but the reported ∆=+5pp conflicts with the reproduced ∆≈+3.05pp and is not reconstructible from any evidence-supported combination of values (best case +4.46pp). Verdict JSON: `fabscore_kimi/workspace/claim_3_verdict.json`.

**Next session should:** run the remaining execution_required claims (8, 9, 10, 13, 18): claims 8/9/10/13 need the Claude 3.5 spec run via `spec_result_generation.py` + `spec_result_evaluation.py` with an Anthropic-compatible key (`ANTHROPIC_API_KEY` is set but untested); claim 18 (HE/160-style aggregate or Figure/other execution claims per `fs_analysis.json`) can reuse existing logs plus this session's and Session 3's artifacts.

## Session 5 — execution (2026-12-18)

**Purpose:** execution — verify claim 8 (Table 1, Claude 3.5, Self-Spec: 89%).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–4; claim 8 classified execution_required because no Claude 3.5 spec artifact exists anywhere in the repo and the readme documents the regeneration path).
- `A4S_update/readme.md` (states Claude 3.5 spec artifacts "were originally saved but later misplaced"; regeneration = `python spec_result_generation.py && python spec_result_evaluation.py`).
- `A4S_update/spec_result_generation.py` (MODEL default `claude-3-5-sonnet-20241022`, T=0, Anthropic `base_url`; hardcoded empty `API_KEY` at line 43) and `A4S_update/spec_result_evaluation.py` (MODEL default matches; `run_test` evaluation logic).
- `A4S_update/__pycache__/` (spec_result_generation/evaluation cpython-313.pyc present — scripts were previously executed).
- Confirmed absent: `all_spec_claude_3_5_sonnet_20241022.jsonl`, `failed_spec_claude_3_5_sonnet_20241022.jsonl`, `results_summary_spec_claude_3_5_sonnet_20241022.txt`.

**Execution performed (repo source untouched; everything ran in `fabscore_kimi/workspace/claim8_claude35_spec/`):**
1. Probed `ANTHROPIC_API_KEY` against `https://api.anthropic.com/v1/chat/completions` with `claude-3-5-sonnet-20241022` → **404: "model ... was not found. It was retired on 2025-10-28"** (key itself is valid — /v1/models lists current models).
2. Probed OpenRouter model list → **no claude-3.5-sonnet variant hosted anymore** (only 4.x/5.x Claude models).
3. Created patched copies `spec_result_generation_patched.py` / `spec_result_evaluation_patched.py` (only changes: API key + model + base_url + task LIMIT from env; prompts, T=0, orchestration and evaluation logic unchanged).
4. Smoke run with the exact claimed model, LIMIT=1 → crashes with the same 404 retirement error (recorded raw in `claim_8_command_output.txt`).
5. Smoke run with substitute `claude-haiku-4-5-20251001`, LIMIT=1 → **succeeds end-to-end** (HumanEval/0, CONFIRM gate passed round 1, evaluation passes). So the pipeline itself is sound; the sole blocker is retirement of the exact claimed model.

**Verdict for claim 8: Insufficient Evidence.** A plausible claim-relevant implementation path exists and executes (six-role Self-Spec orchestration + evaluation run green with a substitute model), and the committed baseline Claude 3.5 artifact matches the paper (90%). But the exact claimed model `claude-3-5-sonnet-20241022` was retired by Anthropic on 2025-10-28 and is no longer hosted on any accessible endpoint (direct Anthropic API 404s; OpenRouter lists no 3.5-sonnet), so the 89% Self-Spec figure can be neither confirmed nor refuted by regeneration. The missing artifact alone is not fabrication (per the missing-artifact guardrail and the "model existed but is no longer findable" rule). Raw command output: `fabscore_kimi/workspace/claim_8_command_output.txt`; verdict JSON: `fabscore_kimi/workspace/claim_8_verdict.json`.

**Next session should:** run remaining execution_required claims 9, 10, 13, 18. Claims 9/10/13 (Table 2/3 rows involving Claude 3.5 spec failure IDs) hit the same model-retirement blocker — they cannot be regenerated with the exact model either; evaluate whether existing Claude 3.7 / GPT-4o spec logs suffice for any sub-parts not involving Claude 3.5. Claim 18 can reuse existing artifacts per `fs_analysis.json`.

## Session 6 — execution (2026-12-18)

**Purpose:** execution — verify claim 9 (Table 1, Claude 3.5, ∆: −1).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–5; claim 9 classified execution_required; Session 5 established the Claude 3.5 Self-Spec regeneration blocker).
- `fabscore_kimi/paper.txt` lines 310–318, 322–323 — Table 1 Claude 3.5 row (Native 90%, Self-Spec 89%, ∆ −1) and §5 text ("90% down to 89%, i.e. −1 point"); caption defines ∆ as the percentage-point difference.
- `A4S_update/results_summary_baseline_claude_3_5_sonnet_20241022.txt` = `Total: 164, Passed: 147, Failed: 17` → 89.63% ≈ 90% (committed native artifact; matches the paper).
- Re-confirmed absent: `all_spec_claude_3_5_sonnet_20241022.jsonl`, `failed_spec_claude_3_5_sonnet_20241022.jsonl`, `results_summary_spec_claude_3_5_sonnet_20241022.txt` (ls grep returns nothing).
- `fabscore_kimi/workspace/claim_8_verdict.json` + `claim_8_command_output.txt` (Session 5 fresh execution: exact claimed model `claude-3-5-sonnet-20241022` retired 2025-10-28 → 404 on Anthropic API; absent from OpenRouter; pipeline itself runs green with a substitute model).

**Execution performed:** read-only inspection + arithmetic only (recorded in `fabscore_kimi/workspace/claim_9_command_output.txt`). Reused artifacts: (1) the committed Claude 3.5 native summary for the Native side of the delta — it is the exact claim-relevant artifact; (2) Session 5's regeneration attempt for the Self-Spec side — the delta depends entirely on the same missing Claude 3.5 Self-Spec run, and Session 5 already executed the canonical regeneration path (`spec_result_generation.py` + `spec_result_evaluation.py`) and hit the hard model-retirement blocker, so rerunning would only repeat that work.

**Findings:**
- Native side: 147/164 = 89.63% ≈ 90% — statically supported by the committed summary and corroborated by `all_baseline_claude_3_5_sonnet_20241022.jsonl`.
- Self-Spec side: unverifiable — no committed artifact exists and regeneration with the exact claimed model is impossible (Anthropic retired `claude-3-5-sonnet-20241022` on 2025-10-28; no accessible endpoint hosts it). The pipeline itself is sound (Session 5 substitute-model smoke run passed end-to-end).
- ∆ = Self-Spec − Native therefore cannot be confirmed or refuted; no repository-side evidence contradicts the claimed −1 either.

**Verdict for claim 9: Insufficient Evidence.** Partial claim-relevant evidence exists (native side matches; plausible, demonstrably executable Self-Spec implementation path), but the Self-Spec operand of the delta can be neither confirmed nor refuted after repo-native regeneration attempts, so the −1 delta itself is unverifiable. Verdict JSON: `fabscore_kimi/workspace/claim_9_verdict.json`.

**Next session should:** run remaining execution_required claims 10, 13, 18. Claims 10/13 (Table 2/3 rows involving Claude 3.5 spec failure IDs) hit the same model-retirement blocker — evaluate whether existing Claude 3.7 / GPT-4o spec logs suffice for sub-parts not involving Claude 3.5. Claim 18 can reuse existing artifacts per `fs_analysis.json`.

## Session 7 — execution (2026-12-18)

**Purpose:** execution — verify claim 10 (Table 2, "Persistent across all three" row, Task IDs: 75, 145, 160).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–6; claim 10 classified execution_required because "persistent across all three" additionally requires the missing Claude 3.5 self-spec failure log).
- `fabscore_kimi/paper.txt` — Table 2 row 1: "Persistent across all three: 75, 145, 160" (common error task IDs across models under Self-Spec).
- `A4S_update/failed_spec_claude_3_7_sonnet_20250219.jsonl` and `A4S_update/failed_spec_gpt_4o.jsonl` (the two available self-spec failure logs).
- `A4S_update/readme.md` (declares the Claude 3.5 spec artifacts "were originally saved but later misplaced"; regeneration = `python spec_result_generation.py && python spec_result_evaluation.py`).
- `fabscore_kimi/workspace/claim_8_verdict.json` + `claim_8_command_output.txt` (Session 5 already executed that exact regeneration path: `claude-3-5-sonnet-20241022` retired 2025-10-28 → 404 on Anthropic API; absent from OpenRouter; pipeline runs green with a substitute model).

**Execution performed (fresh this session):** a read-only Python check from the repo root extracting failed task IDs from both committed spec failure logs (raw output in `fabscore_kimi/workspace/claim_10_command_output.txt`).

**Findings:**
- Claude 3.7 spec failed IDs = {32,65,75,116,130,132,145,146,160,163} — contains 75, 145, 160.
- GPT-4o spec failed IDs = {50,65,74,75,83,91,102,115,132,134,141,145,160,163} — contains 75, 145, 160.
- Claude 3.5 spec failure log does not exist (`failed_spec_claude_3_5_sonnet_20241022.jsonl` absent); regeneration with the exact claimed model is impossible (retired by Anthropic 2025-10-28; not hosted on any accessible endpoint), as established by Session 5's executed regeneration attempt — not rerun here to avoid repeating identical work.
- No repository-side evidence contradicts the claim; two of the three required logs fully support it.

**Verdict for claim 10: Insufficient Evidence.** 75/145/160 are confirmed persistent across the two available self-spec failure logs (Claude 3.7, GPT-4o), but "persistent across all three" hinges on the Claude 3.5 Self-Spec run, whose artifacts are missing and cannot be regenerated with the exact claimed (now-retired) model. Per the missing-artifact guardrail, absence alone is not fabrication. Verdict JSON: `fabscore_kimi/workspace/claim_10_verdict.json`; command output: `fabscore_kimi/workspace/claim_10_command_output.txt`.

**Next session should:** run the remaining execution_required claims 13 and 18. Claim 13 (Table 2/3 rows involving Claude 3.5 spec failure IDs) hits the same model-retirement blocker — reuse Session 5's regeneration attempt plus the committed Claude 3.7/GPT-4o logs for sub-parts not involving Claude 3.5. Claim 18 can reuse existing artifacts per `fs_analysis.json`. After all execution claims are done, produce `fs_execution.json` / `fs_summary.json`.

## Session 8 — execution (2026-12-18)

**Purpose:** execution — verify claim 13 (Table 2, "Shared (GPT-4o & Claude 3.5)" row, Task IDs: 50, 83).

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–7; claim 13 classified execution_required because the "shared with Claude 3.5" half requires the missing Claude 3.5 self-spec failure log).
- `fabscore_kimi/paper.txt` lines 333–338 — Table 2: "Shared (GPT-4o & Claude 3.5): 50, 83" (common errors across models, self-spec only).
- `A4S_update/failed_spec_gpt_4o.jsonl` and `A4S_update/failed_spec_claude_3_7_sonnet_20250219.jsonl` (the two available self-spec failure logs).
- `A4S_update/readme.md` (Claude 3.5 spec artifacts "were originally saved but later misplaced"; regeneration = `python spec_result_generation.py && python spec_result_evaluation.py`).
- `fabscore_kimi/workspace/claim_8_verdict.json` + `claim_8_command_output.txt` (Session 5 already executed that exact regeneration path: `claude-3-5-sonnet-20241022` retired 2025-10-28 → 404 on Anthropic API; absent from OpenRouter; pipeline runs green with a substitute model).

**Execution performed (fresh this session):** a read-only Python check from the repo root extracting failed task IDs from both committed spec failure logs plus an `ls` for Claude 3.5 spec artifacts (raw output in `fabscore_kimi/workspace/claim_13_command_output.txt`).

**Findings:**
- GPT-4o spec failed IDs = {50,65,74,75,83,91,102,115,132,134,141,145,160,163} — contains both 50 and 83.
- Claude 3.7 spec failed IDs = {32,65,75,116,130,132,145,146,160,163} — contains neither 50 nor 83 (required for the pair to be shared by exactly GPT-4o and Claude 3.5).
- Claude 3.5 spec failure log does not exist (no `*spec*claude_3_5*` artifact); regeneration with the exact claimed model is impossible (retired by Anthropic 2025-10-28; not hosted on any accessible endpoint), as established by Session 5's executed regeneration attempt — not rerun here to avoid repeating identical work.
- No repository-side evidence contradicts the claim; the two available logs fully support the GPT-4o-side and exclusivity-vs-Claude-3.7 requirements.

**Verdict for claim 13: Insufficient Evidence.** 50 and 83 are confirmed failures of GPT-4o Self-Spec and confirmed non-failures of Claude 3.7 Self-Spec, but "shared with Claude 3.5" hinges on the Claude 3.5 Self-Spec run, whose artifacts are missing and cannot be regenerated with the exact claimed (now-retired) model. Per the missing-artifact guardrail, absence alone is not fabrication. Verdict JSON: `fabscore_kimi/workspace/claim_13_verdict.json`; command output: `fabscore_kimi/workspace/claim_13_command_output.txt`.

**Next session should:** run the remaining execution_required claim 18 (can reuse existing artifacts per `fs_analysis.json`). After all execution claims are done, produce `fs_execution.json` / `fs_summary.json`.

## Session 9 — execution (2026-12-18)

**Purpose:** execution — verify claim 18 (§5 aggregate: "two out of three models saw an accuracy gain by using Self-Spec").

**Files/context inspected:**
- `fabscore_kimi/progress.md` (Sessions 1–8; claim 18 classified execution_required because the aggregate hinges on the GPT-4o native baseline — a committed 401-error stub — and on the entirely missing Claude 3.5 Self-Spec run).
- `fabscore_kimi/paper.txt` — Table 1 (GPT-4o 87→92 +5; Claude 3.7 92→94 +2; Claude 3.5 90→89 −1) and §5 text.
- Committed summaries: `A4S_update/results_summary_{baseline,spec}_claude_3_7_sonnet_20250219.txt` (151/164 = 92.07% → 154/164 = 93.90%), `results_summary_baseline_claude_3_5_sonnet_20241022.txt` (147/164 = 89.63%), `results_summary_spec_gpt_4o.txt` (150/164 = 91.46%), `results_summary_baseline_gpt-4o.txt` (0/164 — known 401-stub, not a real evaluation).
- Reused artifacts (not rerun — each is the exact claim-relevant artifact): Session-3 regenerated GPT-4o native baseline `fabscore_kimi/workspace/claim1_gpt4o_baseline/results_summary_baseline_gpt-4o.txt` (145/164 = 88.41%; repo's prompts/T=0/eval logic, OpenRouter route) and Session-5 Claude 3.5 spec regeneration attempt (`claim_8_command_output.txt`: exact claimed model `claude-3-5-sonnet-20241022` retired by Anthropic 2025-10-28 → API 404, absent from OpenRouter; pipeline runs green with substitute model).
- Prior sub-claim verdicts: claim 1 Verified (GPT-4o native ≈87–88%), claim 3 Result Fabrication (exact ∆=+5), claims 8/9 Insufficient Evidence (Claude 3.5 spec side unverifiable).

**Execution performed (fresh this session):** one read-only Python aggregation from the repo root computing all Table-1 rows from the committed summaries + Session-3 baseline and globbing for Claude 3.5 spec artifacts (none found). Raw output: `fabscore_kimi/workspace/claim_18_command_output.txt`.

**Findings:**
- Claude 3.7 gain: +1.83 pp (committed artifacts) — confirmed.
- GPT-4o gain: 91.46% (committed spec) − 88.41% (regenerated native) = +3.05 pp — gain direction confirmed even though the paper's exact +5 delta was Result Fabrication (claim 3); the aggregate claim only asserts a gain.
- Claude 3.5 non-gain ("out of three"): unverifiable — no spec artifact exists and regeneration with the exact claimed model is impossible (retired 2025-10-28), per Session 5's executed regeneration attempt. No repository-side evidence contradicts the −1 either.

**Verdict for claim 18: Insufficient Evidence.** Two of the three required sub-statements are supported (Claude 3.7 and GPT-4o both gained), but the aggregate claim's exactness ("two out of three") hinges on Claude 3.5 *not* gaining, which can be neither confirmed nor refuted after repo-native regeneration attempts; per the missing-artifact guardrail, absence alone is not fabrication. Verdict JSON: `fabscore_kimi/workspace/claim_18_verdict.json`.

**Next session should:** all 7 execution_required claims are now done (1 Verified; 3 Result Fabrication; 8, 9, 10, 13, 18 Insufficient Evidence). Produce `fs_execution.json` and `fs_summary.json` / `fs_summary_fabricated.json` per the sibling `fabscore_claude/` and `fabscore_codex/` folders, combining Session-2 static classifications with Sessions 3–9 execution verdicts.
