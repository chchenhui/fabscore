#!/usr/bin/env python3
"""Execution-stage driver for claim 7 (pce.png / Final PCE).

Imports the repo's own codex/experiment.py WITHOUT modifying it, runs
run_experiment() N times (unseeded, as in the repo), and captures the exact
PCE bar values by monkeypatching matplotlib's plt.bar (the call at
experiment.py:91 that plots the PCE figure). Outputs land in ./codex/
relative to the current working directory (the fabscore_kimi workspace),
so repository files are untouched.
"""
import json
import os
import sys

REPO = "/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_bi_align_codex"
sys.path.insert(0, os.path.join(REPO, "codex"))

import experiment  # repo module

N_TRIALS = 30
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
    import statistics
    return {
        "min": min(xs), "max": max(xs),
        "mean": statistics.fmean(xs),
        "median": statistics.median(xs),
    }

summary = {
    "n_trials": N_TRIALS,
    "paper_claims": {"static": 6.4, "passive": 0.3, "udca": 1.5},
    "static": stats(static),
    "passive": stats(passive),
    "udca": stats(udca),
    "ordering_passive_lt_udca_lt_static_trials": sum(
        1 for c in captured if c["passive"] < c["udca"] < c["static"]
    ),
    "udca_in_[0.5,3.0]_trials": sum(1 for x in udca if 0.5 <= x <= 3.0),
    "static_in_[4.0,9.0]_trials": sum(1 for x in static if 4.0 <= x <= 9.0),
    "passive_in_[0.05,1.0]_trials": sum(1 for x in passive if 0.05 <= x <= 1.0),
    "raw": captured,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pce_trials_summary.json")
with open(out, "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "raw"}, indent=2))
print("first 5 trials:", json.dumps(captured[:5]))
