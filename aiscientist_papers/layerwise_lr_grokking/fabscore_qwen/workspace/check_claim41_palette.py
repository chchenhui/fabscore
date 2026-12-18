"""Claim 41: verify panel (d) val_acc_permutation.png contains the five run-series
colors that plot.py generates for its labels dict (run_0..run_4 -> tab20 palette
at np.linspace(0,1,5)), in both the repo panel and the regenerated panel.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/layerwise_lr_grokking"
WS = REPO + "/fabscore_qwen/workspace"

LABELS = {
    "run_0": "Baseline",
    "run_1": "Initial Layer-wise LR",
    "run_2": "Adjusted Layer-wise LR",
    "run_3": "Optimized Layer-wise LR",
    "run_4": "Fine-tuned Layer-wise LR",
}


def expected_palette(n=5):
    cmap = plt.get_cmap("tab20")
    return [mcolors.rgb2hex(cmap(i)) for i in np.linspace(0, 1, n)]


def hex_to_rgb_array(h):
    c = mcolors.to_rgb(h)
    return np.array(c)


def count_color(img, hexc, tol=0.02):
    target = hex_to_rgb_array(hexc)
    d = np.abs(img[:, :, :3] - target).max(axis=2)
    return int((d <= tol).sum())


def main():
    palette = expected_palette(len(LABELS))
    print("plot.py labels -> expected tab20 palette:")
    for (run, label), hexc in zip(LABELS.items(), palette):
        print(f"  {run} ({label}): {hexc}")

    for name, path in [
        ("repo", f"{REPO}/val_acc_permutation.png"),
        ("regen", f"{WS}/plot_sandbox/val_acc_permutation.png"),
    ]:
        img = np.asarray(plt.imread(path))
        print(f"\n{name} panel {path}: shape {img.shape}")
        present = 0
        for (run, label), hexc in zip(LABELS.items(), palette):
            n = count_color(img, hexc)
            present += n > 0
            print(f"  {run} {hexc}: {n} px")
        print(f"  -> {present}/5 run-series colors present")


if __name__ == "__main__":
    main()