"""Localize pixel differences between shipped and re-rendered loss-curve figures.

For each dataset: report bounding box / row-distribution of differing pixels,
and check whether differences are concentrated along the curve lines (small
vertical shifts) vs systematic (different layout/ylim).
"""
import os

import numpy as np
from PIL import Image

SUB = "/home/chenhui/fabscore_eval/agents4sci_rej/submission_341"
SHIPPED = os.path.join(
    SUB,
    "agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/figures",
)
REGEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "claim14_plotroot", "figures")

for ds in ["BPI2012", "ROAD"]:
    a = np.asarray(Image.open(os.path.join(SHIPPED, f"{ds}_loss_curves.png")).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(os.path.join(REGEN, f"{ds}_loss_curves.png")).convert("RGB"), dtype=np.int16)
    d = np.abs(a - b).max(axis=2)
    mask = d > 10
    ys, xs = np.where(mask)
    print(f"=== {ds} === differing pixels (>10): {mask.sum()}")
    if mask.sum():
        print(f"  bbox rows [{ys.min()},{ys.max()}] cols [{xs.min()},{xs.max()}]")
        # row histogram coarse
        hist, edges = np.histogram(ys, bins=12, range=(0, a.shape[0]))
        print("  row-band histogram (top->bottom):", hist.tolist())
        # are diff pixels colored (curve) or gray (text/gridline)?
        pa = a[ys, xs]
        pb = b[ys, xs]
        def is_colored(px):
            return px.max(axis=1).astype(int) - px.min(axis=1).astype(int) > 40
        print(f"  diff px colored(shipped): {is_colored(pa).mean():.2f}  colored(regen): {is_colored(pb).mean():.2f}")
        # column histogram coarse
        h2, _ = np.histogram(xs, bins=12, range=(0, a.shape[1]))
        print("  col-band histogram:", h2.tolist())