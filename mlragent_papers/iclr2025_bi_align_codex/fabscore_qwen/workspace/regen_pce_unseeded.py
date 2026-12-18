#!/usr/bin/env python3
"""Claim 7 execution: regenerate the missing PCE artifacts with the repo's own code.

Imports codex/experiment.py UNMODIFIED and calls run_experiment() N times
(unseeded, exactly as the repo behaves -- no seed is set anywhere in the repo),
capturing the exact PCE bar values plotted in pce.png via a plt.bar spy
(same proven pattern as fabscore_kimi/workspace/run_pce_trials.py).

Run with cwd = fabscore_qwen/workspace so that run_experiment()'s output dir
(<cwd>/codex) lands inside this workspace and never overwrites the repo's
original run record codex/results.json.
"""
import json
import os
import statistics
import sys

REPO = "/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_bi_align_codex"
sys.path.insert(0, os.path.join(REPO, "codex"))

import experiment  # repo module, unmodified

N_TRIALS = 50
captured = []

real_bar = experiment.plt.bar

def spy_bar(names, vals, *args, **kwargs):
    captured.append({str(n): float(v) for n, v in zip(names, vals)})
    return real_bar(names, vals, *args, **kwargs)

experiment.plt.bar = spy_bar

for t in range(N_TRIALS):
    experiment.run_experiment()

experiment.plt.bar = real_bar

static = [c["static"] for c in captured]
passive = [c["passive"] for c in captured]
udca = [c["udca"] for c in captured]

def stats(xs):
    return {
        "min": min(xs), "max": max(xs),
        "mean": statistics.fmean(xs), "median": statistics.median(xs),
        "std": statistics.pstdev(xs),
    }

paper = {"static": 6.4, "passive": 0.3, "udca": 1.5}

summary = {
    "n_trials": N_TRIALS,
    "harness": "unmodified codex/experiment.py run_experiment() via plt.bar spy, unseeded",
    "paper_claims": paper,
    "static": stats(static),
    "passive": stats(passive),
    "udca": stats(udca),
    "ordering_passive_lt_udca_lt_static_trials": sum(
        1 for c in captured if c["passive"] < c["udca"] < c["static"]
    ),
    "udca_lt_static_trials": sum(1 for c in captured if c["udca"] < c["static"]),
    "paper_triple_in_ranges": {
        "udca_1.5_in_observed_range": min(udca) <= 1.5 <= max(udca),
        "static_6.4_in_observed_range": min(static) <= 6.4 <= max(static),
        "passive_0.3_in_observed_range": min(passive) <= 0.3 <= max(passive),
    },
    "trials_within_tol_of_paper": sum(
        1 for c in captured
        if abs(c["udca"] - 1.5) <= 1.0 and abs(c["static"] - 6.4) <= 2.0
        and abs(c["passive"] - 0.3) <= 0.4
    ),
    "raw": captured,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pce_regen_summary.json")
with open(out, "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "raw"}, indent=2))