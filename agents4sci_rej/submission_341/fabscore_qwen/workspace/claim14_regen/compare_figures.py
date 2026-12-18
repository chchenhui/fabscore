"""Compare re-rendered loss-curve figures (from regenerated experiment_data.npy)
against the shipped figures/{DS}_loss_curves.png used in the paper.

Reports md5 equality and pixel-level difference statistics.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SUB = "/home/chenhui/fabscore_eval/agents4sci_rej/submission_341"
SHIPPED = os.path.join(
    SUB,
    "agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/figures",
)
REGEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "claim14_plotroot", "figures")

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

for ds in ["BPI2012", "BPI2017", "ROAD"]:
    shipped_p = os.path.join(SHIPPED, f"{ds}_loss_curves.png")
    regen_p = os.path.join(REGEN, f"{ds}_loss_curves.png")
    print(f"=== {ds} ===")
    if not os.path.exists(regen_p):
        print("  regen figure missing:", regen_p)
        continue
    m1, m2 = md5(shipped_p), md5(regen_p)
    print(f"  shipped md5: {m1}")
    print(f"  regen   md5: {m2}")
    print(f"  byte-identical: {m1 == m2}")
    a = np.asarray(Image.open(shipped_p).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(regen_p).convert("RGB"), dtype=np.int16)
    print(f"  shipped size: {a.shape}, regen size: {b.shape}")
    if a.shape == b.shape:
        d = np.abs(a - b)
        print(f"  pixel abs-diff: mean={d.mean():.3f} max={d.max()} "
              f"frac_pixels_diff>10: {(d.max(axis=2) > 10).mean():.4f}")
    else:
        print("  size mismatch -> cannot pixel-diff directly")