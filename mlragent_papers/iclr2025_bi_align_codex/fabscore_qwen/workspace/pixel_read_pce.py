#!/usr/bin/env python3
"""Claim 7: pixel-read the bar heights of a matplotlib PCE bar figure.

Step 1 (method validation): run the repo's run_experiment() once with a
plt.bar spy to capture the true PCE values, then pixel-read the produced
pce.png and compare pixel-height ratios to the true value ratios.
Step 2: apply the validated reader to the ORIGINAL results/pce.png to check
whether the original figure's bars are consistent with the paper's claimed
values (static 6.4, passive 0.3, udca 1.5) and with the code's behavior.

Bar color: matplotlib default C0 = #1f77b4 (31,119,180). Bars start at y=0,
so pixel height of each bar is proportional to its value; ratios are
calibration-free.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

REPO = "/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_bi_align_codex"
WS = os.path.dirname(os.path.abspath(__file__))


def read_bars(png_path, tol=40):
    """Return list of (x_lo, x_hi, top_row, bottom_row, height_px) per bar, left to right."""
    img = np.asarray(Image.open(png_path).convert("RGB")).astype(int)
    target = np.array([31, 119, 180])  # matplotlib C0 tab:blue
    mask = (np.abs(img - target) <= tol).all(axis=2)
    cols = np.where(mask.any(axis=0))[0]
    if len(cols) == 0:
        return []
    # group contiguous columns into bars (allow 1-px gaps from antialiasing)
    groups = []
    start = cols[0]
    prev = cols[0]
    for c in cols[1:]:
        if c - prev > 2:
            groups.append((start, prev))
            start = c
        prev = c
    groups.append((start, prev))
    bars = []
    for x_lo, x_hi in groups:
        sub = mask[:, x_lo:x_hi + 1]
        rows = np.where(sub.any(axis=1))[0]
        bars.append({
            "x": [int(x_lo), int(x_hi)],
            "top_row": int(rows.min()),
            "bottom_row": int(rows.max()),
            "height_px": int(rows.max() - rows.min() + 1),
        })
    return bars


def ratios(bars):
    h = [b["height_px"] for b in bars]
    return [x / min(h) for x in h]


# ---- Step 1: validate reader against a fresh captured trial ----
sys.path.insert(0, os.path.join(REPO, "codex"))
import experiment  # repo module, unmodified

captured = []
real_bar = experiment.plt.bar

def spy_bar(names, vals, *a, **k):
    captured.append({str(n): float(v) for n, v in zip(names, vals)})
    return real_bar(names, vals, *a, **k)

experiment.plt.bar = spy_bar
out_dir = experiment.run_experiment()
experiment.plt.bar = real_bar

true_vals = captured[-1]  # {'static':..,'passive':..,'udca':..}
fresh_png = os.path.join(out_dir, "pce.png")
fresh_bars = read_bars(fresh_png)
# bar order in figure = dict insertion order: static, passive, udca
order = ["static", "passive", "udca"]
true_r = ratios([{"height_px": 1} for _ in order])  # placeholder
true_h = [true_vals[n] for n in order]
true_rat = [v / min(true_h) for v in true_h]
pix_rat = ratios(fresh_bars) if len(fresh_bars) == 3 else None

validation = {
    "true_values": true_vals,
    "true_ratios_static_passive_udca": true_rat,
    "pixel_ratios_static_passive_udca": pix_rat,
    "n_bars_found": len(fresh_bars),
    "bars": fresh_bars,
}

# ---- Step 2: read the ORIGINAL figure ----
orig_png = os.path.join(REPO, "results", "pce.png")
orig_bars = read_bars(orig_png)
orig_rat = ratios(orig_bars) if len(orig_bars) == 3 else None
# paper claims static 6.4, passive 0.3, udca 1.5 -> ratios vs min: 21.33 : 1 : 5.0
paper_rat = [6.4 / 0.3, 1.0, 1.5 / 0.3]

result = {
    "validation_fresh_trial": validation,
    "original_results_pce_png": {
        "n_bars_found": len(orig_bars),
        "bars": orig_bars,
        "pixel_ratios_static_passive_udca": orig_rat,
        "paper_claim_ratios_static_passive_udca": paper_rat,
    },
}

out = os.path.join(WS, "pce_pixel_analysis.json")
with open(out, "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))