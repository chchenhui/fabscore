#!/usr/bin/env python3
"""Workspace wrapper: run the repo's comprehensive_rejection_analysis functions
on regenerated simulation JSONs (claim 32 verification).

The repo script hardcodes two September-2025 input files that are absent from
the repository. This wrapper feeds it the freshly regenerated LLM-LLM run (and
optionally the Random-LLM run) by calling the same functions:
  - analyze_experiment_rejections()  (5-theme keyword classification, Appendix C.1.1)
  - generate_paper_pie_charts()      (writes papers/figures/rejection_analysis_combined.png)
  - comparative_analysis()           (only when both experiments are available)

Run from the workspace directory so that the script's relative output paths
(papers/figures/) land in the workspace, not in the repository.
"""

import json
import sys
from pathlib import Path

REPO = Path("/home/chenhui/fabscore_eval/agents4sci_acc/submission_242/supplementary_materials")
sys.path.append(str(REPO))

import comprehensive_rejection_analysis as cra  # noqa: E402


def load_and_analyze(path: str, name: str):
    with open(path) as f:
        data = json.load(f)
    return cra.analyze_experiment_rejections(data, name)


def main():
    sim_paths = sys.argv[1:]
    if not sim_paths:
        print("usage: run_rejection_analysis.py <sim1.json> [sim2.json] ...")
        sys.exit(1)

    experiment_results = {}
    for p in sim_paths:
        name = "LLM-LLM (Both Agents Use Reasoning)" if "llm_llm" in Path(p).name else (
            "Random-LLM (Random Freelancer, LLM Client)" if "random_llm" in Path(p).name else Path(p).stem)
        experiment_results[name] = load_and_analyze(p, name)

    if len(experiment_results) == 2:
        cra.comparative_analysis(experiment_results)

    cra.generate_paper_pie_charts(experiment_results)

    # Dump machine-readable summary of the theme distributions used for the figure
    summary = {}
    for name, res in experiment_results.items():
        summary[name] = {
            "config": res.get("config", {}),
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
    out = Path("rejection_theme_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved theme summary to {out.resolve()}")


if __name__ == "__main__":
    main()