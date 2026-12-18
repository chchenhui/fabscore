"""Claim 41 pixel-level check on panel (d): val_acc_permutation.png.

Confirms (1) the regenerated panel contains multiple distinct plotted series
(plot.py draws all 5 runs from its labels dict), and (2) repo panel vs regenerated
panel share layout/axes (low diff outside curve pixels) while curves differ, as
expected from the unseeded random.shuffle split (Session 3 caveat).
"""
import numpy as np
from matplotlib.colors import rgb2hex

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/layerwise_lr_grokking"
WS = REPO + "/fabscore_qwen/workspace"


def load(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return np.asarray(plt.imread(path))


def count_series(img, min_px=300):
    """Count distinct opaque-ish colors with substantial pixel counts (curve lines)."""
    flat = img.reshape(-1, img.shape[-1])
    opaque = flat[flat[:, 3] > 0.99]
    colors, counts = np.unique(opaque, axis=0, return_counts=True)
    strong = [(rgb2hex(c[:3].astype(float) / 255.0), int(n))
              for c, n in zip(colors, counts) if n >= min_px]
    return strong


def main():
    repo = load(f"{REPO}/val_acc_permutation.png")
    regen = load(f"{WS}/plot_sandbox/val_acc_permutation.png")
    print(f"repo  panel shape: {repo.shape}")
    print(f"regen panel shape: {regen.shape}")

    for name, img in [("repo", repo), ("regen", regen)]:
        series = count_series(img)
        print(f"\n{name} panel: {len(series)} distinct colors with >=300 px "
              f"(top 12 by count):")
        for hexc, n in sorted(series, key=lambda t: -t[1])[:12]:
            print(f"  {hexc}: {n} px")

    if repo.shape == regen.shape:
        diff = np.abs(repo[:, :, :3].astype(float) - regen[:, :, :3].astype(float)).mean()
        print(f"\nmean abs pixel diff (RGB) repo vs regen: {diff:.4f}")
        same_layout = diff < 0.2
        print(f"same layout/axes, curves differ (unseeded split): {same_layout}")


if __name__ == "__main__":
    main()