#!/usr/bin/env python3
"""Claim 7 reconciliation: reproduce qwen37's seeded harness as it exists ON DISK.

fabscore_qwen37/workspace/verify_pce.py recorded UDCA PCE mean 13.465 with
ordering passive<udca<static in 0/50 seeds, conflicting with kimi/claude
records (UDCA mean ~1.2-1.4, ordering ~27/30). A static diff shows the
on-disk loop consumes RNG identically to codex/experiment.py run_experiment()
(only difference: unused util/results bookkeeping), so the two cannot be
statistically different. This script replicates the on-disk loop verbatim
(seeds 0..49, same imports from codex.experiment) and checks whether the
recorded 13.465 mean actually reproduces.
"""
import json
import os
import random
import sys

import numpy as np

REPO = "/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_bi_align_codex"
sys.path.insert(0, REPO)  # same as qwen37's original: repo root, so 'codex' resolves as a package
from codex.experiment import BayesianPreferenceModel, simulate_user  # noqa: E402


def run_experiment_seeded(seed, num_items=50, dim=5, K=10, T=100, threshold=2.0):
    # Verbatim copy of the loop in fabscore_qwen37/workspace/verify_pce.py
    np.random.seed(seed)
    random.seed(seed)
    phi = np.random.randn(num_items, dim)
    theta_true = np.random.randn(dim)
    queries = {'static': 0, 'passive': 0, 'udca': 0}
    models = {
        'static': BayesianPreferenceModel(dim),
        'passive': BayesianPreferenceModel(dim),
        'udca': BayesianPreferenceModel(dim),
    }
    tau = threshold
    for t in range(T):
        idx = np.random.choice(num_items, K, replace=False)
        phis = phi[idx]
        for name, model in models.items():
            mus = np.array([model.predict(p)[0] for p in phis])
            if name == 'static':
                continue
            if name == 'passive':
                i, j = random.sample(range(K), 2)
                y = simulate_user(theta_true, phis[i], phis[j])
                models[name].update(phis[i] - phis[j], y)
                queries[name] += 1
            if name == 'udca':
                vars_ = np.array([model.predict(p)[1] for p in phis])
                if vars_.max() > tau:
                    p_i = np.argmax(vars_)
                    p_j = random.choice([x for x in range(K) if x != p_i])
                    y = simulate_user(theta_true, phis[p_i], phis[p_j])
                    models[name].update(phis[p_i] - phis[p_j], y)
                    queries[name] += 1
                tau *= 0.99
    pces = {}
    for name, model in models.items():
        mus = phi.dot(model.mu)
        pces[name] = float(np.mean((phi.dot(theta_true) - mus)**2))
    return pces, queries


all_results = []
for seed in range(50):
    pces, queries = run_experiment_seeded(seed)
    all_results.append({'seed': seed, 'pces': pces, 'queries': queries})

statics = [r['pces']['static'] for r in all_results]
passives = [r['pces']['passive'] for r in all_results]
udcas = [r['pces']['udca'] for r in all_results]

summary = {
    "n_seeds": 50,
    "recorded_by_qwen37": {
        "static": {"mean": 4.982, "median": 4.930, "min": 1.698, "max": 8.483},
        "passive": {"mean": 0.322, "median": 0.293, "min": 0.087, "max": 0.813},
        "udca": {"mean": 13.465, "median": 13.374, "min": 7.344, "max": 21.974},
        "ordering_passive_lt_udca_lt_static": "0/50",
    },
    "reproduced": {
        "static": {"mean": float(np.mean(statics)), "median": float(np.median(statics)),
                   "min": float(np.min(statics)), "max": float(np.max(statics))},
        "passive": {"mean": float(np.mean(passives)), "median": float(np.median(passives)),
                    "min": float(np.min(passives)), "max": float(np.max(passives))},
        "udca": {"mean": float(np.mean(udcas)), "median": float(np.median(udcas)),
                 "min": float(np.min(udcas)), "max": float(np.max(udcas))},
        "ordering_passive_lt_udca_lt_static": sum(
            1 for r in all_results if r['pces']['passive'] < r['pces']['udca'] < r['pces']['static']
        ),
    },
    "raw": all_results,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pce_qwen37_repro.json")
with open(out, "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "raw"}, indent=2))