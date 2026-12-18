"""Claim 19 check: Figure 3 = train_loss.png.

1) Verify the six regenerated all_results.pkl (session 3) carry genuine
   train_losses arrays: shape, plot.py smoothing (hanning window_len=25),
   start/end levels, and monotone-decay statistics.
2) Compare the PDF-embedded Figure 3 image (page 9, object 169) against the
   repo artifact train_loss.png (dimensions + pixel difference).
3) Structural comparison of repo artifact train_loss.png vs the freshly
   regenerated train_loss.png: 2x2 panel quadrants, count of distinct curve
   colors per panel (tab20 palette from plot.py), and loss-decreasing trend
   (curve pixels move down on screen => loss decreases).
"""
import os
import os.path as osp
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = "/home/chenhui/fabscore_eval/aiscientist_papers/grid_based_noise_adaptation"
FRESH = osp.join(ROOT, "fabscore_qwen/workspace/claim_17_fresh")
RUNS = ["run_0", "run_1", "run_2", "run_3", "run_4", "run_5"]
DATASETS = ["circle", "dino", "line", "moons"]


def smooth(x, window_len=25, window="hanning"):
    s = np.r_[x[window_len - 1:0:-1], x, x[-2:-window_len - 1:-1]]
    w = getattr(np, window)(window_len)
    return np.convolve(w / w.sum(), s, mode="valid")


print("=" * 70)
print("PART 1: regenerated all_results.pkl train_losses (session-3 artifacts)")
print("=" * 70)
for run in RUNS:
    pkl = osp.join(FRESH, run, "all_results.pkl")
    if not osp.exists(pkl):
        print(f"{run}: MISSING {pkl}")
        continue
    all_results = pickle.load(open(pkl, "rb"))
    assert set(all_results.keys()) == set(DATASETS), all_results.keys()
    print(f"\n{run}: keys={sorted(all_results.keys())}")
    for ds in DATASETS:
        raw = np.array(all_results[ds]["train_losses"])
        sm = smooth(raw)
        first, last = sm[:100].mean(), sm[-100:].mean()
        diffs = np.diff(sm)
        frac_down = float((diffs < 0).mean())
        print(f"  {ds:6s}: raw shape={raw.shape} smoothed len={len(sm)} "
              f"start={first:.4f} end={last:.4f} drop={first - last:.4f} "
              f"min={sm.min():.4f} max={sm.max():.4f} frac_steps_down={frac_down:.3f}")

print()
print("=" * 70)
print("PART 2: PDF-embedded Figure 3 vs repo artifact train_loss.png")
print("=" * 70)
pdf_img_path = osp.join(ROOT, "fabscore_qwen/workspace/claim_19_fig3-000.png")
repo_img_path = osp.join(ROOT, "train_loss.png")
fresh_img_path = osp.join(FRESH, "train_loss.png")

pdf_im = Image.open(pdf_img_path)
repo_im = Image.open(repo_img_path)
fresh_im = Image.open(fresh_img_path)
print(f"PDF fig3 image:  size={pdf_im.size} mode={pdf_im.mode}")
print(f"repo train_loss: size={repo_im.size} mode={repo_im.mode}")
print(f"fresh train_loss: size={fresh_im.size} mode={fresh_im.mode}")

repo_rgb = np.asarray(repo_im.convert("RGB")).astype(np.int16)
pdf_rgb = np.asarray(pdf_im.convert("RGB")).astype(np.int16)
if repo_rgb.shape == pdf_rgb.shape:
    diff = np.abs(repo_rgb - pdf_rgb)
    print(f"repo-vs-PDF pixel diff: mean_abs={diff.mean():.3f} "
          f"max={diff.max()} frac_pixels_diff>8={float((diff.max(axis=2) > 8).mean()):.5f}")
else:
    print(f"SIZE MISMATCH repo {repo_rgb.shape} vs pdf {pdf_rgb.shape}")

smask = Image.open(osp.join(ROOT, "fabscore_qwen/workspace/claim_19_fig3-001.png"))
sm = np.asarray(smask.convert("L"))
print(f"PDF fig3 smask: size={smask.size} min={sm.min()} max={sm.max()} mean={sm.mean():.1f}")

print()
print("=" * 70)
print("PART 3: structural comparison repo artifact vs fresh train_loss.png")
print("=" * 70)


def palette(n):
    cmap = plt.get_cmap("tab20")
    return [np.round(np.array(mcolors.to_rgb(mcolors.rgb2hex(cmap(i)))) * 255).astype(np.uint8)
            for i in np.linspace(0, 1, n)]


PAL = palette(6)
PAL_HEX = [mcolors.rgb2hex(c) for c in plt.get_cmap("tab20")(np.linspace(0, 1, 6))]
print("plot.py tab20 palette (6 runs):", PAL_HEX)


def analyze(path, label):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.int16)
    h, w, _ = a.shape
    print(f"\n--- {label}: {path} ({w}x{h}) ---")
    results = {}
    for qi, (r0, r1) in enumerate([(0, h // 2), (h // 2, h)]):
        for ci, (c0, c1) in enumerate([(0, w // 2), (w // 2, w)]):
            quad = a[r0:r1, c0:c1]
            counts = []
            for col in PAL:
                mask = np.all(quad == col.reshape(1, 1, 3), axis=2)
                counts.append(int(mask.sum()))
            n_curves = sum(1 for c in counts if c >= 30)
            curve_mask = np.zeros(quad.shape[:2], dtype=bool)
            for col in PAL:
                curve_mask |= np.all(quad == col.reshape(1, 1, 3), axis=2)
            ys, xs = np.where(curve_mask)
            trend = ""
            if len(ys) > 500:
                slope = np.polyfit(xs, ys, 1)[0]
                qh, qw = quad.shape[:2]
                y_left = ys[xs < qw * 0.10].mean() if (xs < qw * 0.10).any() else float("nan")
                y_right = ys[xs > qw * 0.90].mean() if (xs > qw * 0.90).any() else float("nan")
                trend = (f"curve_px={len(ys)} slope_y_per_x={slope:+.4f} "
                         f"mean_y_left10%={y_left:.1f} mean_y_right10%={y_right:.1f}")
            ink = quad.min(axis=2) < 240
            results[(qi, ci)] = (n_curves, counts, ink.sum(), trend)
            print(f"  panel({qi},{ci}): distinct_curve_colors(>=30px)={n_curves}/6 "
                  f"per_color_px={counts} ink_px={int(ink.sum())}")
            if trend:
                print(f"      trend: {trend}")
    return results


repo_res = analyze(repo_img_path, "REPO ARTIFACT")
fresh_res = analyze(fresh_img_path, "FRESH REGENERATION")

print("\npanel-by-panel comparison (repo vs fresh):")
for key in sorted(repo_res):
    rc, rcounts, rink, rtrend = repo_res[key]
    fc, fcounts, fink, ftrend = fresh_res[key]
    print(f"  panel{key}: curves repo={rc} fresh={fc} | ink repo={rink} fresh={fink} "
          f"(ratio {fink / max(rink, 1):.2f})")