#!/usr/bin/env python3
"""Early-signal analysis: run the repo's comprehensive_rejection_analysis on an
intermediate checkpoint (workspace copy). Names the experiment as LLM-LLM so
generate_paper_pie_charts() can produce the combined figure in CWD/papers/figures.
"""
import json
import sys
from pathlib import Path

REPO = Path("/home/chenhui/fabscore_eval/agents4sci_acc/submission_242/supplementary_materials")
sys.path.append(str(REPO))
import comprehensive_rejection_analysis as cra

path = sys.argv[1]
with open(path) as f:
    data = json.load(f)

res = cra.analyze_experiment_rejections(data, "LLM-LLM (Both Agents Use Reasoning)")
cra.generate_paper_pie_charts({"LLM-LLM (Both Agents Use Reasoning)": res})

summary = {
    "total_jobs": res["total_jobs"],
    "total_bids": res["total_bids"],
    "jobs_with_bids": res["jobs_with_bids"],
    "successful_hires": res["successful_hires"],
    "client_rejections": res["client_rejections"],
    "client_themes": dict(res.get("client_themes", {})),
    "freelancer_rejections_with_reasons": res["freelancer_rejections_with_reasons"],
    "freelancer_rejection_themes": dict(res.get("freelancer_rejection_themes", {})),
    "client_feedback_with_reasons": res["client_feedback_with_reasons"],
    "client_feedback_themes": dict(res.get("client_feedback_themes", {})),
}
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("early_theme_summary.json")
with open(out, "w") as f:
    json.dump(summary, f, indent=2)
print("\nSUMMARY JSON:", json.dumps(summary, indent=2))