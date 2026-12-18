"""Extract plotted curve values from shipped figures/{DS}_loss_curves.png (v2).

Fixes vs v1: correct blend projection direction; explicit legend masking;
x-calibration from detected vertical gridlines (x_data = 0,2,4,6,8).
y-calibration: affine fit of orange-curve pixel positions against the recorded
validation-loss trajectory (journal stdout of the reported run).
"""
import os

import numpy as np
from PIL import Image

SUB = "/home/chenhui/fabscore_eval/agents4sci_rej/submission_341"
FIGS = os.path.join(
    SUB,
    "agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/figures",
)

C_BLUE = np.array([31, 119, 180], float)
C_ORANGE = np.array([255, 127, 14], float)
WHITE = np.array([255, 255, 255], float)

RECORDED_VAL = {
    "BPI2012": [0.5594, 0.5308, 0.5333, 0.5195, 0.5221, 0.5249, 0.5073, 0.5113, 0.5105, 0.5201],
    "BPI2017": [0.4172, 0.4004, 0.3864, 0.3847, 0.3812, 0.3802, 0.3769, 0.3799, 0.3805, 0.3756],
    "ROAD":    [0.4913, 0.4561, 0.4566, 0.4482, 0.4355, 0.4334, 0.4328, 0.4334, 0.4274, 0.4329],
}


def color_mask(img, color, alpha_min=0.35, resid_max=28):
    d = WHITE - color  # direction from white toward color
    v = WHITE[None, None, :] - img.astype(float)
    alpha = (v @ d) / (d @ d)
    proj = WHITE[None, None, :] - alpha[..., None] * d[None, None, :]
    resid = np.linalg.norm(img.astype(float) - proj, axis=2)
    return (alpha > alpha_min) & (resid < resid_max)


def main():
    results = {}
    for ds in ["BPI2012", "BPI2017", "ROAD"]:
        p = os.path.join(FIGS, f"{ds}_loss_curves.png")
        img = np.asarray(Image.open(p).convert("RGB"))
        H, W, _ = img.shape
        print(f"\n=== {ds} === {W}x{H}")
        m_blue = color_mask(img, C_BLUE)
        m_orange = color_mask(img, C_ORANGE)

        # --- vertical gridlines (gray columns inside plot) ---
        gray = img.mean(axis=2)
        is_grid = (np.abs(img[:, :, 0].astype(int) - img[:, :, 1]) < 8) & \
                  (np.abs(img[:, :, 1].astype(int) - img[:, :, 2]) < 8) & \
                  (gray > 150) & (gray < 235)
        col_counts = is_grid.sum(axis=0)
        cand = np.where(col_counts > H * 0.55)[0]
        groups = []
        if len(cand):
            start = prev = cand[0]
            for c in cand[1:]:
                if c - prev > 2:
                    groups.append((start + prev) / 2)
                    start = c
                prev = c
            groups.append((start + prev) / 2)
        g = np.array(groups)
        print("gridline candidates:", np.round(g, 1))
        # find the maximal evenly-spaced arithmetic progression among candidates
        best = None
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                s = g[j] - g[i]
                if s <= 50:
                    continue
                seq = [g[i]]
                x = g[i]
                while True:
                    nxt = x + s
                    hit = g[np.abs(g - nxt) < 4]
                    if len(hit) == 0:
                        break
                    seq.append(hit[0])
                    x = hit[0]
                if best is None or len(seq) > len(best):
                    best = seq
        if best is None or len(best) < 4:
            print("gridline detection failed")
            continue
        best = np.array(best)
        print("selected gridlines:", np.round(best, 1))
        # assume these are x_data = 0, 2, 4, ... (step 2)
        xdata_ticks = np.arange(len(best)) * 2.0
        Ax = np.vstack([xdata_ticks, np.ones_like(xdata_ticks)]).T
        slope, intercept = np.linalg.lstsq(Ax, best, rcond=None)[0]
        print(f"x calibration: x_pix = {slope:.3f} * x_data + {intercept:.1f} "
              f"({slope:.1f} px per epoch)")

        # --- legend mask: upper-right region containing curve colors ---
        legend = np.zeros_like(m_blue)
        ys_b, xs_b = np.where(m_blue)
        ys_o, xs_o = np.where(m_orange)
        # legend = colored pixels with y < H*0.25 and x > W*0.55 (verify per figure)
        leg_b = (ys_b < H * 0.25) & (xs_b > W * 0.55)
        leg_o = (ys_o < H * 0.25) & (xs_o > W * 0.55)
        print(f"legend candidate pixels: blue={leg_b.sum()} orange={leg_o.sum()}")
        m_blue[ys_b[leg_b], xs_b[leg_b]] = False
        m_orange[ys_o[leg_o], xs_o[leg_o]] = False

        # --- per-epoch curve y positions ---
        val_rec = np.array(RECORDED_VAL[ds])
        orange_ys, blue_ys = [], []
        for e in range(10):
            xpix = int(round(intercept + slope * e))
            lo, hi = xpix - 2, xpix + 3
            yo = np.where(m_orange[:, lo:hi].any(axis=1))[0]
            yb = np.where(m_blue[:, lo:hi].any(axis=1))[0]
            orange_ys.append(yo.mean() if len(yo) else np.nan)
            blue_ys.append(yb.mean() if len(yb) else np.nan)
        orange_ys = np.array(orange_ys, float)
        blue_ys = np.array(blue_ys, float)
        print("orange y-pix:", np.round(orange_ys, 1))
        print("blue   y-pix:", np.round(blue_ys, 1))

        # --- robust affine calibration y_pix -> loss using recorded val ---
        w = np.ones(10)
        a = b = None
        for _ in range(8):
            m = np.isfinite(orange_ys)
            A = np.vstack([orange_ys[m], np.ones(m.sum())]).T
            ww = w[m]
            sol, *_ = np.linalg.lstsq(A * ww[:, None], val_rec[m] * ww, rcond=None)
            a, b = sol
            pred = a * orange_ys + b
            res = np.abs(pred - val_rec)
            thr = max(0.003, 3 * np.median(res))
            w = np.where(res < thr, 1.0, 0.1)
        print(f"calibration loss = {a:.6f}*y_pix + {b:.4f}; "
              f"max fit residual vs recorded val = {np.max(np.abs(a*orange_ys+b-val_rec)):.4f}")
        train_est = a * blue_ys + b
        gaps = train_est - val_rec
        print("extracted TRAIN per epoch:", np.round(train_est, 4))
        print("recorded VAL   per epoch:", val_rec)
        print("gap (train-val) per epoch:", np.round(gaps, 4))
        print(f"mean gap={gaps.mean():.4f}  mean |gap| epochs2-10={np.abs(gaps[1:]).mean():.4f}  "
              f"epoch10 gap={gaps[-1]:+.4f}")
        results[ds] = {
            "train": train_est.tolist(), "val_recorded": val_rec.tolist(),
            "gap": gaps.tolist(), "mean_gap": float(gaps.mean()),
        }
    import json
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure_extracted_values.json")
    json.dump(results, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()