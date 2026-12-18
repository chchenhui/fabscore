#!/usr/bin/env python3
"""Claim 33 (Figure 3): reputation tier distribution after 100 rounds.

Loads a freshly regenerated simulation JSON and:
  1. counts the stored reputation tiers (what analyze_reputation_tiers() plots),
  2. independently recomputes tiers from raw hire counts using the repo's own
     calculate_freelancer_tier() (market_metrics_utils.py) as a cross-check.

Usage: python3 claim_33_tier_analysis.py <simulation_json> <out_json>
"""
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path("/home/chenhui/fabscore_eval/agents4sci_acc/submission_242/supplementary_materials")
sys.path.insert(0, str(REPO / "src"))
from marketplace.market_metrics_utils import calculate_freelancer_tier  # noqa: E402


def main():
    sim_path, out_path = sys.argv[1], sys.argv[2]
    with open(sim_path) as f:
        sim = json.load(f)

    cfg = sim.get("simulation_config", {})
    freelancers = sim.get("reputation_data", {}).get("freelancers", {})
    n = len(freelancers)
    print(f"Input: {sim_path}")
    print(f"Config: seed={cfg.get('random_seed')} "
          f"freelancers={cfg.get('num_freelancers')} clients={cfg.get('num_clients')} "
          f"rounds={cfg.get('num_rounds')}")
    print(f"Freelancers with reputation records: {n}")

    # 1) stored tiers (this is exactly what category_breakdown_analysis.analyze_reputation_tiers plots)
    stored = Counter(v.get("tier", "Unknown") for v in freelancers.values())

    # 2) recomputed tiers from raw counts via repo's own tier function
    recomputed = Counter()
    for v in freelancers.values():
        recomputed[calculate_freelancer_tier(v)] += 1

    result = {"input": sim_path, "n_freelancers": n, "config": cfg,
              "stored": {}, "recomputed": {}}
    for label, counts in (("stored", stored), ("recomputed", recomputed)):
        print(f"\n{label.upper()} TIER DISTRIBUTION (total {n}):")
        for tier in ("New", "Established", "Expert", "Elite"):
            c = counts.get(tier, 0)
            pct = c / n * 100 if n else 0.0
            result[label][tier] = {"count": c, "pct": round(pct, 2)}
            print(f"   {tier:<12}: {c:3d} ({pct:5.1f}%)")

    # claim reference values
    print("\nPaper claim (Figure 3): New 63% / Established 27% / Expert 9.5% / Elite 0.5% (1 of 200)")

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
