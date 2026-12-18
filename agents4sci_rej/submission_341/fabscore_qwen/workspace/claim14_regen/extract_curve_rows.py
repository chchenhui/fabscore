"""Extract per-epoch train/val curve pixel positions from shipped and
re-rendered loss-curve figures; compare gap patterns directly.

For each figure: detect axes spines, map epoch x-positions, find mean row of
blue (train) and orange (val) pixels per epoch, excluding the legend region.
Then compare shipped vs regen per-epoch (orange_row - blue_row) pixel gaps.
"""
import os

import numpy as np
from PIL import Image

SUB = "/home/chenhui/fabscore_eval/agents4sci_rej/submission_341"
SHIPPED = os.path.join(
    SUB, "agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/figures")
REGEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "claim14_plotroot", "figures")

C_BLUE = np.array([31, 119, 180])
C_ORANGE = np.array([255, 127, 14])


def color_mask(img, color, tol=60):
    d = np.linalg.norm(img.astype(int) - color[None, None, :], axis=2)
    return d < tol


def find_spines(img):
    """Detect axes bounding box from dark spine lines."""
    dark = (img.max(axis=2) < 120)
    H, W = dark.shape
    col_frac = dark.mean(axis=0)
    row_frac = dark.mean(axis=1)
    vlines = np.where(col_frac > 0.5)[0]
    hlines = np.where(row_frac > 0.5)[0]
    # group contiguous
    def groups(idx):
        if not len(idx):
            return []
        out, s, p = [], idx[0], idx[0]
        for v in idx[1:]:
            if v - p > 3:
                out.append((s + p) / 2)
                s = v
            p = v
        out.append((s + p) / 2)
        return out
    return groups(vlines), groups(hlines)


def extract_curves(path):
    img = np.asarray(Image.open(path).convert("RGB"))
    H, W, _ = img.shape
    vlines, hlines = find_spines(img)
    if len(vlines) < 2 or len(hlines) < 2:
        return None
    x_left, x_right = vlines[0], vlines[-1]
    y_top, y_bot = hlines[0], hlines[-1]
    mb = color_mask(img, C_BLUE)
    mo = color_mask(img, C_ORANGE)
    # legend: colored pixels clustered in a compact box; find via connected-ish
    # heuristic: legend swatches are short horizontal segments near top-right or
    # top-left; exclude colored pixels within 60px of the top and inside a
    # narrow x-window where both colors co-occur in short runs.
    # Simpler robust approach: per-epoch columns are >150px apart; legend width
    # < 25% of plot width. Detect columns where blue&orange overlap vertically
    # within a short span => legend. We instead mask a rectangle found as the
    # bbox of colored pixels that lie ABOVE the topmost curve pixel + margin.
    # Fallback: iterate epochs, and if a column's blue/orange rows are bimodal
    # with one mode in a compact cluster, drop the cluster.
    blue_rows, orange_rows = [], []
    # matplotlib default xlim margins: data 1..10 -> xlim [0.55, 10.45]
    for e in range(1, 11):
        xc = x_left + (e - 0.55) / (10.45 - 0.55) * (x_right - x_left)
        lo, hi = int(xc - 3), int(xc + 4)
        yb = np.where(mb[:, lo:hi].any(axis=1))[0]
        yo = np.where(mo[:, lo:hi].any(axis=1))[0]
        blue_rows.append(yb)
        orange_rows.append(yo)
    # legend detection: columns where BOTH colors appear in a compact cluster
    # away from the main curves. Use median-row sanity: main curves are smooth;
    # detect legend as colored pixels whose row is within 40px of figure top
    # (title zone excluded via y_top) AND x within right 30% OR left 30%.
    ys_b, xs_b = np.where(mb)
    ys_o, xs_o = np.where(mo)
    # legend swatch rows: find rows containing both colors within a 300px x span
    leg_rows = set()
    for y in range(int(y_top), int(y_top) + 220):
        xb = np.where(mb[y])[0]
        xo = np.where(mo[y])[0]
        if len(xb) and len(xo):
            # check if they are within a compact window (legend line+text area)
            allx = np.concatenate([xb, xo])
            if allx.max() - allx.min() < 400 and len(allx) < 300:
                leg_rows.add(y)
    if leg_rows:
        r = sorted(leg_rows)
        y0, y1 = r[0] - 5, r[-1] + 5
        print(f"  legend band rows [{y0},{y1}]")
        mb[y0:y1 + 1] = False
        mo[y0:y1 + 1] = False
    for e in range(10):
        yb, yo = blue_rows[e], orange_rows[e]
        blue_rows[e] = yb[(yb > y_top) & (yb < y_bot)] if len(yb) else yb
        orange_rows[e] = yo[(yo > y_top) & (yo < y_bot)] if len(yo) else yo
    b_mean = [float(np.mean(v)) if len(v) else np.nan for v in blue_rows]
    o_mean = [float(np.mean(v)) if len(v) else np.nan for v in orange_rows]
    return b_mean, o_mean, (x_left, x_right, y_top, y_bot)


for ds in ["BPI2012", "BPI2017", "ROAD"]:
    print(f"=== {ds} ===")
    res = {}
    for tag, d in [("shipped", SHIPPED), ("regen", REGEN)]:
        out = extract_curves(os.path.join(d, f"{ds}_loss_curves.png"))
        if out is None:
            print(f"  {tag}: spine detection failed")
            continue
        b, o, box = out
        gaps = [oo - bb for bb, oo in zip(b, o)]  # >0 => train loss above val (overfit)
        res[tag] = (b, o, gaps)
        print(f"  {tag}: box={tuple(round(v,1) for v in box)}")
        print(f"    blue rows : {[round(v,1) if v==v else None for v in b]}")
        print(f"    orange rows: {[round(v,1) if v==v else None for v in o]}")
        print(f"    pixel gaps (orange-blue): {[round(v,1) if v==v else None for v in gaps]}")
    if "shipped" in res and "regen" in res:
        db = np.array(res["shipped"][0]); dr = np.array(res["regen"][0])
        do_s = np.array(res["shipped"][1]); do_r = np.array(res["regen"][1])
        gs = np.array(res["shipped"][2]); gr = np.array(res["regen"][2])
        m = np.isfinite(db) & np.isfinite(dr)
        print(f"  |blue row diff| shipped-vs-regen: mean={np.nanmean(np.abs(db[m]-dr[m])):.2f} "
              f"max={np.nanmax(np.abs(db[m]-dr[m])):.2f}")
        m2 = np.isfinite(do_s) & np.isfinite(do_r)
        print(f"  |orange row diff|: mean={np.nanmean(np.abs(do_s[m2]-do_r[m2])):.2f} "
              f"max={np.nanmax(np.abs(do_s[m2]-do_r[m2])):.2f}")
        m3 = np.isfinite(gs) & np.isfinite(gr)
        print(f"  pixel-gap diff: mean={np.mean(gs[m3]-gr[m3]):+.2f} max|.|={np.max(np.abs(gs[m3]-gr[m3])):.2f}")
        print(f"  shipped mean pixel gap={np.nanmean(gs):.1f}  regen mean pixel gap={np.nanmean(gr):.1f}")