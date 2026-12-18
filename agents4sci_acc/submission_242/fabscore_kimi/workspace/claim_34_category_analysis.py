#!/usr/bin/env python3
"""
Claim 34 (Figure 4) verification: fill rates & competition intensity (avg bids/job)
by skill category in the LLM-F+LLM-C configuration.

Metric logic replicated verbatim from
supplementary_materials/category_breakdown_analysis.py lines 38-165
(analyze_llm_llm_by_category) and the figure logic from lines 507-532
(create_category_visualizations panel 2). Only the input file and output dir
differ; no repo files are modified.

Input: fresh full-scale simulation regenerated in the claim-33 session at the
paper's exact config (200 freelancers / 30 clients / 100 rounds, seed 42):
  supplementary_materials/results/simuleval/true_gpt_simulation_20260726_115233.json
"""

import json
import sys
from collections import defaultdict, Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIM_FILE = sys.argv[1] if len(sys.argv) > 1 else \
    "supplementary_materials/results/simuleval/true_gpt_simulation_20260726_115233.json"
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(SIM_FILE, "r") as f:
    simulation_data = json.load(f)

# ---- config sanity ----
cfg = simulation_data.get("simulation_config", {})
print("simulation_config:", json.dumps(cfg, indent=2)[:600])

freelancers = simulation_data.get("freelancer_profiles", {})
all_jobs = simulation_data.get("all_jobs", [])
all_bids = simulation_data.get("all_bids", [])
hiring_outcomes = simulation_data.get("hiring_outcomes", [])
round_data = simulation_data.get("round_data", [])

print(f"\nData Overview:")
print(f"   - Freelancers: {len(freelancers)}")
print(f"   - Jobs: {len(all_jobs)}")
print(f"   - Bids: {len(all_bids)}")
print(f"   - Hiring outcomes: {len(hiring_outcomes)}")
print(f"   - Rounds: {len(round_data)}")

# ---- job distribution by category (verbatim logic, repo lines 89-95) ----
job_categories = defaultdict(list)
job_category_counts = Counter()
for job in all_jobs:
    job_category = job.get("category", "Unknown")
    job_categories[job_category].append(job["id"])
    job_category_counts[job_category] += 1

# ---- bids by job category (verbatim logic, repo lines 120-130; indexed for speed) ----
job_cat_by_id = {job["id"]: job.get("category", "Unknown") for job in all_jobs}
bids_by_job_category = defaultdict(list)
for bid in all_bids:
    job_category = job_cat_by_id.get(bid.get("job_id"))
    if job_category:
        bids_by_job_category[job_category].append(bid)

# ---- category metrics (verbatim logic, repo lines 136-165) ----
print(f"\n{'Category':<28} {'Jobs':<6} {'Bids':<6} {'Avg Bids/Job':<13} {'Fill Rate':<10}")
print("-" * 72)

category_metrics = {}
filled_job_ids_by_cat = defaultdict(set)
for outcome in hiring_outcomes:
    if outcome.get("selected_freelancer") not in [None, "none"]:
        job_id = outcome.get("job_id")
        cat = job_cat_by_id.get(job_id)
        if cat:
            filled_job_ids_by_cat[cat].add(job_id)

for category in job_category_counts.keys():
    jobs_in_category = job_category_counts[category]
    bids_in_category = len(bids_by_job_category[category])
    avg_bids_per_job = bids_in_category / jobs_in_category if jobs_in_category > 0 else 0
    filled_jobs = len(filled_job_ids_by_cat[category])
    fill_rate = (filled_jobs / jobs_in_category) * 100 if jobs_in_category > 0 else 0
    category_metrics[category] = {
        "jobs": jobs_in_category,
        "bids": bids_in_category,
        "avg_bids_per_job": avg_bids_per_job,
        "fill_rate": fill_rate,
        "filled_jobs": filled_jobs,
    }
    print(f"{category:<28} {jobs_in_category:<6} {bids_in_category:<6} "
          f"{avg_bids_per_job:<13.2f} {fill_rate:<10.1f}%")

# rank by competition intensity
ranked = sorted(category_metrics.items(), key=lambda kv: kv[1]["avg_bids_per_job"], reverse=True)
print("\nCompetition ranking (avg bids/job, desc):")
for cat, m in ranked:
    print(f"   {cat:<28} {m['avg_bids_per_job']:.2f}")

fill_vals = [m["fill_rate"] for m in category_metrics.values()]
print(f"\nFill-rate range across categories: {min(fill_vals):.1f}% - {max(fill_vals):.1f}%")

with open(OUT_DIR / "claim_34_category_metrics.json", "w") as f:
    json.dump({"simulation_file": SIM_FILE, "simulation_config": cfg,
               "category_metrics": category_metrics}, f, indent=2)

# ---- figure (verbatim logic, repo lines 507-532) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
categories = list(category_metrics.keys())
fill_rates = [category_metrics[cat]["fill_rate"] for cat in categories]
avg_bids = [category_metrics[cat]["avg_bids_per_job"] for cat in categories]

ax1.bar(range(len(categories)), fill_rates, alpha=0.7, color="green")
ax1.set_title("Fill Rate by Job Category", fontsize=14, fontweight="bold")
ax1.set_ylabel("Fill Rate (%)")
ax1.set_xticks(range(len(categories)))
ax1.set_xticklabels(categories, rotation=45, ha="right")
ax1.grid(True, alpha=0.3)

ax2.bar(range(len(categories)), avg_bids, alpha=0.7, color="red")
ax2.set_title("Competition Level by Job Category", fontsize=14, fontweight="bold")
ax2.set_ylabel("Average Bids per Job")
ax2.set_xticks(range(len(categories)))
ax2.set_xticklabels(categories, rotation=45, ha="right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = OUT_DIR / "claim_34_category_performance_metrics.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nFigure saved: {fig_path}")
