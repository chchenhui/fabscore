#!/bin/bash
# Claim 37 verification - session 6 (execution)
# Claim: E&A shows "more moderate competition levels (around 3 bids per job)
#        with different completion patterns" (Sec 4.4 / Figure 4 E&A row).
# Reuses the Session 3 full-scale paper-config LLM-LLM regeneration and mirrors
# supplementary_materials/category_breakdown_analysis.py:115-165 logic.
cd "$(dirname "$0")" || exit 1
OUT=claim_37_command_output.txt
: > "$OUT"

echo "================================================================" >> "$OUT"
echo "CLAIM 37 EXECUTION LOG (session 6, execution) - 2026-12-18" >> "$OUT"
echo "Claim: 'Others like Engineering & Architecture show more moderate" >> "$OUT"
echo "competition levels (around 3 bids per job) with different completion" >> "$OUT"
echo "patterns' (Sec 4.4 body text / Figure 4 Engineering & Architecture row)." >> "$OUT"
echo "================================================================" >> "$OUT"
echo "" >> "$OUT"

echo "--- CMD 1: md5 integrity of the regenerated paper-config run (unchanged since Sessions 3/4/5) ---" >> "$OUT"
echo '$ md5sum regenerated_llm_llm_full_run.json ../../supplementary_materials/results/simuleval/true_gpt_simulation_20261218_091917.json' >> "$OUT"
md5sum regenerated_llm_llm_full_run.json ../../supplementary_materials/results/simuleval/true_gpt_simulation_20261218_091917.json >> "$OUT" 2>&1
echo "EXIT: $?" >> "$OUT"
echo "" >> "$OUT"

echo "--- CMD 2: independent recomputation of per-category bids/job and fill rate straight from the regenerated run JSON (mirrors category_breakdown_analysis.py:115-165 logic; E&A focus) ---" >> "$OUT"
echo '$ python3 - <<EOF (inline: load all_jobs/all_bids/hiring_outcomes; per-category bids/job + fill_rate; rank E&A)' >> "$OUT"
python3 - >> "$OUT" 2>&1 <<'PYEOF'
import json
from collections import defaultdict

data = json.load(open('regenerated_llm_llm_full_run.json'))
jobs = data.get('all_jobs', [])
bids = data.get('all_bids', [])
outcomes = data.get('hiring_outcomes', [])

cat = {}
counts = defaultdict(int)
for j in jobs:
    cat[j['id']] = j.get('category', 'Unknown')
    counts[cat[j['id']]] += 1

bids_by_cat = defaultdict(list)
for b in bids:
    c = cat.get(b.get('job_id'))
    if c:
        bids_by_cat[c].append(b)

filled = defaultdict(set)
for o in outcomes:
    if o.get('selected_freelancer') not in [None, 'none']:
        c = cat.get(o.get('job_id'))
        if c:
            filled[c].add(o.get('job_id'))

print(f"{'Category':<28} {'Jobs':>5} {'Bids':>5} {'Bids/Job':>9} {'Fill%':>7}")
print('-' * 60)
rows = []
for c, nj in counts.items():
    nb = len(bids_by_cat[c])
    bpj = nb / nj if nj else 0.0
    fr = len(filled[c]) / nj * 100 if nj else 0.0
    rows.append((c, nj, nb, bpj, fr))
rows.sort(key=lambda r: -r[3])
for c, nj, nb, bpj, fr in rows:
    print(f"{c:<28} {nj:>5} {nb:>5} {bpj:>9.2f} {fr:>7.1f}")

ea = next(r for r in rows if r[0] == 'Engineering & Architecture')
comp_rank = [r[0] for r in rows].index('Engineering & Architecture') + 1
fill_rank = sorted(rows, key=lambda r: -r[4]).index(ea) + 1
print()
print(f"Engineering & Architecture: bids/job = {ea[3]:.2f} ({ea[2]} bids / {ea[1]} jobs), fill rate = {ea[4]:.1f}%")
print(f"Competition rank: {comp_rank} of {len(rows)} categories; highest = {rows[0][0]} {rows[0][3]:.2f} bids/job")
print(f"Fill-rate rank:   {fill_rank} of {len(rows)}")
print(f"Claimed value for E&A: ~3 bids/job; reproduced value: {ea[3]:.2f} bids/job")
total_bids = sum(r[2] for r in rows)
total_jobs = sum(r[1] for r in rows)
print(f"Total: jobs={total_jobs}, bids={total_bids}, overall bids/job={total_bids/total_jobs:.2f}")
near3 = [(r[0], round(r[3], 2)) for r in rows if 2.5 <= r[3] <= 3.5]
print(f"Categories with bids/job in [2.5, 3.5] (closest to the claimed ~3): {near3}")
PYEOF
echo "EXIT: $?" >> "$OUT"
echo "" >> "$OUT"

echo "--- CMD 3: provenance of checked-in supplementary_materials/analysis_results/analysis_results.json (candidate supporting artifact per claim rationale) ---" >> "$OUT"
echo '$ python3 -c "... (print simulation_overview + E&A category_coverage entries)"' >> "$OUT"
python3 - >> "$OUT" 2>&1 <<'PYEOF'
import json
d = json.load(open('../../supplementary_materials/analysis_results/analysis_results.json'))
ov = d.get('simulation_overview', {})
print('simulation_overview:', json.dumps(ov)[:600])
cc = d.get('skill_analysis', {}).get('category_coverage', {})
ea = cc.get('Engineering & Architecture', {})
print('E&A category_coverage in this artifact:', json.dumps(ea))
print('NOTE: 13 E&A jobs total -> small run; not the paper 200F/30C/100R configuration;')
print('no provenance linking it to the paper\'s LLM-F+LLM-C run (per Sessions 2/5 analysis).')
PYEOF
echo "EXIT: $?" >> "$OUT"
echo "" >> "$OUT"
echo "All commands executed from /home/chenhui/fabscore_eval/agents4sci_acc/submission_242/fabscore_qwen/workspace." >> "$OUT"