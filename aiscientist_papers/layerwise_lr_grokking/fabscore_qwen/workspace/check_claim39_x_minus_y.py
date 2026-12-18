"""Claim 39 focused check: Figure 1(b) Modular Subtraction panel (val_acc_x_minus_y.png).

Reuses Session 3's regenerated plot inputs (regen_run_*/all_results.npy, produced by
repo-native training code) and extracts the x_minus_y validation-accuracy curves that
plot.py renders into panel (b). Compares against repo final_info.json and paper Table 1.
Also checks PNG dimensions of repo panel vs regenerated panel.
"""
import json
import struct

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/layerwise_lr_grokking"
WS = REPO + "/fabscore_qwen/workspace"


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def curve_summary(results, run_label):
    """Per-seed x_minus_y val_info -> mean curve + grokking metrics."""
    steps, acc_lists, loss_lists = None, [], []
    for seed in range(3):
        v = results[f"x_minus_y_{seed}_val_info"]
        if steps is None:
            steps = [info["step"] for info in v]
        acc_lists.append([info["val_accuracy"] for info in v])
        loss_lists.append([info["val_loss"] for info in v])
    accs = np.array(acc_lists)
    mean_acc = accs.mean(axis=0)
    per_seed_first99 = [
        next((s for s, a in zip(steps, accs[i]) if a > 0.99), 7500.0)
        for i in range(3)
    ]
    print(f"\n--- {run_label}: x_minus_y val_acc curve ({len(steps)} eval points, "
          f"steps {steps[0]}..{steps[-1]}) ---")
    probe = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 7490]
    idx = {s: i for i, s in enumerate(steps)}
    for p in probe:
        if p in idx:
            print(f"  mean val_acc @ step {p:>5}: {mean_acc[idx[p]]:.4f}")
    print(f"  per-seed final val_acc: {[f'{a[-1]:.4f}' for a in acc_lists]}")
    print(f"  per-seed first step val_acc>0.99: {per_seed_first99}")
    print(f"  mean step_val_acc_99: {np.mean(per_seed_first99):.1f}")
    print(f"  mean final val_loss: {np.mean([l[-1] for l in loss_lists]):.4f}")
    return float(np.mean(per_seed_first99)), float(accs[:, -1].mean())


def main():
    print("=== Regenerated all_results.npy: x_minus_y curves per run (plot.py plots all 5) ===")
    summary = {}
    for run in ["run_0", "run_1", "run_2", "run_3", "run_4"]:
        results = np.load(f"{WS}/regen_{run}/all_results.npy", allow_pickle=True).item()
        assert "x_minus_y_0_val_info" in results, results.keys()
        summary[run] = curve_summary(results, run)

    print("\n=== Paper Table 1 / repo final_info.json, Mod Subtraction ===")
    for run in ["run_0", "run_3"]:
        info = json.load(open(f"{REPO}/{run}/final_info.json"))["x_minus_y"]["means"]
        print(f"  {run}: final_val_acc={info['final_val_acc_mean']:.4f} "
              f"step_val_acc_99={info['step_val_acc_99_mean']:.1f} "
              f"final_val_loss={info['final_val_loss_mean']:.4f}")
    print("  paper Table 1: Baseline acc 1.0000 / steps 4720.0 / loss 0.0149; "
          "Ours acc 1.0000 / steps 2063.3 / loss 0.0154")

    print("\n=== Panel (b) PNG dimensions ===")
    for p in [f"{REPO}/val_acc_x_minus_y.png", f"{WS}/plot_sandbox/val_acc_x_minus_y.png"]:
        print(f"  {p}: {png_size(p)}")

    r0, r3 = summary["run_0"], summary["run_3"]
    print("\n=== Claim-39 verdict inputs ===")
    print(f"  regen run_0 (Baseline): step99={r0[0]:.1f}, final_val_acc={r0[1]:.4f} "
          "-> groks late (paper: 4720.0, 1.0)")
    print(f"  regen run_3 (Ours):     step99={r3[0]:.1f}, final_val_acc={r3[1]:.4f} "
          "-> groks much earlier (paper: 2063.3, 1.0)")
    print(f"  ordering Run3 << Run0 holds: {r3[0] < r0[0]}; "
          f"reduction {100 * (r0[0] - r3[0]) / r0[0]:.1f}% (paper: 56.3%)")


if __name__ == "__main__":
    main()