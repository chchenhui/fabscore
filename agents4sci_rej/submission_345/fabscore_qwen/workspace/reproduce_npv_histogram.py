#!/usr/bin/env python3
"""Repo-native reproduction of reports/generate_paper_figures.py::generate_npv_histogram().

Runs the exact same Monte Carlo call (base_params/uncertainty_params copied verbatim
from generate_npv_histogram, n_simulations=10000, random_seed=42) via
src/econ/npv.py::monte_carlo_npv, records p10/p50/p90/prob_positive, saves the raw
NPV values (.npy) and metrics (.json) into this workspace, and re-renders the figure
into the workspace for comparison against reports/figs/npv_histogram.png.

Nothing in the repository is modified: outputs go to this workspace directory only.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/home/chenhui/fabscore_eval/agents4sci_rej/submission_345/345_Multi_Agent_AI_System_for__Supplementary Material")
SRC = REPO / "src"
WS = Path("/home/chenhui/fabscore_eval/agents4sci_rej/submission_345/fabscore_qwen/workspace")
sys.path.insert(0, str(SRC))

from models.bass import bass_adopters
from econ.npv import monte_carlo_npv

# --- Parameters copied verbatim from generate_npv_histogram() ---
np.random.seed(42)
plt.style.use('seaborn-v0_8-darkgrid')

base_params = {
    'adopters': bass_adopters(40, 500000, 0.03, 0.4),  # 10 years, 500k market
    'list_price_monthly': 2500,
    'gtn_pct': 0.72,
    'cogs_pct': 0.15,
    'sga_launch': 50_000_000,
    'sga_decay_to_pct': 0.3,
    'adherence_rate': 0.80,
    'wacc_annual': 0.12
}

uncertainty_params = {
    'gtn_pct': 0.05,
    'adherence_rate': 0.10,
    'list_price_monthly': 375,  # 15% of base
    'sga_launch': 15_000_000
}

print("[REPRO] Running monte_carlo_npv(n_simulations=10000, random_seed=42) ...")
mc_results = monte_carlo_npv(base_params, uncertainty_params, n_simulations=10000, random_seed=42)

npv_values = mc_results['npv']['values'] / 1e9  # Convert to billions

p10 = mc_results['npv']['p10'] / 1e9
p50 = mc_results['npv']['p50'] / 1e9
p90 = mc_results['npv']['p90'] / 1e9
prob_positive = mc_results['npv']['prob_positive']

metrics = {
    "n_simulations_requested": 10000,
    "n_simulations_completed": mc_results['n_simulations'],
    "success_rate": mc_results['success_rate'],
    "random_seed": mc_results['random_seed'],
    "p10_billions": float(p10),
    "p50_billions": float(p50),
    "p90_billions": float(p90),
    "mean_billions": float(mc_results['npv']['mean'] / 1e9),
    "std_billions": float(mc_results['npv']['std'] / 1e9),
    "prob_positive": float(prob_positive),
    "figure_annotations": {
        "P10_label": f"P10: ${p10:.1f}B",
        "P50_label": f"P50: ${p50:.1f}B",
        "P90_label": f"P90: ${p90:.1f}B",
        "prob_annotation": f"Prob(NPV>0) = {prob_positive:.1%}",
        "title": "NPV Distribution from Monte Carlo Simulation (n=10,000)"
    }
}

metrics_path = WS / "npv_mc_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

np.save(WS / "npv_mc_values.npy", mc_results['npv']['values'])

print("\n[REPRO] Monte Carlo NPV results (n=10,000, seed=42):")
print(f"  Completed simulations : {mc_results['n_simulations']} (success rate {mc_results['success_rate']:.4f})")
print(f"  P10  = ${p10:.4f}B  ({p10:,.0f})")
print(f"  P50  = ${p50:.4f}B  ({p50:,.0f})")
print(f"  P90  = ${p90:.4f}B  ({p90:,.0f})")
print(f"  Mean = ${mc_results['npv']['mean']/1e9:.4f}B, Std = ${mc_results['npv']['std']/1e9:.4f}B")
print(f"  Min  = ${npv_values.min():.4f}B, Max = ${npv_values.max():.4f}B")
print(f"  Prob(NPV>0) = {prob_positive:.4f} ({prob_positive:.1%})")
print(f"  Figure labels -> P10: ${p10:.1f}B | P50: ${p50:.1f}B | P90: ${p90:.1f}B | Prob(NPV>0) = {prob_positive:.1%}")
print(f"\n[REPRO] Saved metrics: {metrics_path}")
print(f"[REPRO] Saved raw NPV values: {WS / 'npv_mc_values.npy'}")

# --- Re-render the figure exactly as generate_npv_histogram() does ---
fig, ax = plt.subplots(figsize=(8, 5))

n, bins, patches = ax.hist(npv_values, bins=50, density=True, alpha=0.7,
                           color='#2E86AB', edgecolor='black')

for i, patch in enumerate(patches):
    if bins[i] >= 0:
        patch.set_facecolor('#27AE60')

ax.axvline(p10, color='red', linestyle='--', alpha=0.7, label=f'P10: ${p10:.1f}B')
ax.axvline(p50, color='blue', linestyle='-', alpha=0.7, linewidth=2, label=f'P50: ${p50:.1f}B')
ax.axvline(p90, color='green', linestyle='--', alpha=0.7, label=f'P90: ${p90:.1f}B')
ax.axvline(0, color='black', linestyle='-', alpha=0.5, linewidth=1)

ax.text(0.02, 0.95, f'Prob(NPV>0) = {prob_positive:.1%}',
        transform=ax.transAxes, fontsize=12, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('NPV ($ Billions)', fontsize=11)
ax.set_ylabel('Probability Density', fontsize=11)
ax.set_title('NPV Distribution from Monte Carlo Simulation (n=10,000)', fontsize=13)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()

regen_path = WS / "npv_histogram_regenerated.png"
fig.savefig(regen_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"[REPRO] Regenerated figure: {regen_path}")

# --- Compare with the repository artifact ---
repo_png = REPO / "reports" / "figs" / "npv_histogram.png"
repo_bytes = repo_png.read_bytes()
regen_bytes = regen_path.read_bytes()
repo_md5 = hashlib.md5(repo_bytes).hexdigest()
regen_md5 = hashlib.md5(regen_bytes).hexdigest()
print(f"\n[COMPARE] repo PNG   : {repo_png}  md5={repo_md5}  size={len(repo_bytes)}")
print(f"[COMPARE] regen PNG  : {regen_path} md5={regen_md5}  size={len(regen_bytes)}")
print(f"[COMPARE] byte-identical: {repo_bytes == regen_bytes}")

try:
    from PIL import Image
    repo_img = np.asarray(Image.open(repo_png).convert("RGB"))
    regen_img = np.asarray(Image.open(regen_path).convert("RGB"))
    print(f"[COMPARE] repo shape={repo_img.shape}, regen shape={regen_img.shape}")
    if repo_img.shape == regen_img.shape:
        diff = np.abs(repo_img.astype(int) - regen_img.astype(int))
        print(f"[COMPARE] pixel diff: max={diff.max()}, mean={diff.mean():.6f}, "
              f"fraction differing pixels={(diff.sum(axis=2) > 0).mean():.6f}")
    else:
        print("[COMPARE] shapes differ; skipping pixel diff")
except ImportError:
    print("[COMPARE] PIL not available; skipping pixel diff")

print("\n[REPRO] DONE")