"""Claim 41 focused check: Figure 1(d) Permutation panel (val_acc_permutation.png).

Reuses Session 3's regenerated plot inputs (regen_run_*/all_results.npy, produced by
repo-native training code) and extracts the permutation validation-accuracy curves that
plot.py renders into panel (d). Compares against repo final_info.json and paper Table 1.
Also checks PNG dimensions of repo panel vs regenerated panel, and the Run-3 vs Run-4
step-to-99% distinction that the claim flags as relevant (paper Table 1 'Ours' 5270.0
matches run_4, while run_3's own permutation step99 is 5050.0).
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
    """Per-seed permutation val_info -> mean curve + grokking metrics."""
    steps, acc_lists, loss_lists = None, [], []
    for seed in range(3):
        v = results[f"permutation_{seed}_val_info"]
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
    print(f"\n--- {run_label}: permutation val_acc curve ({len(steps)} eval points, "
          f"steps {steps[0]}..{steps[-1]}) ---")
    probe = [0, 1000, 2000, 3000, 4000, 5000, 5270, 6000, 7000, 7490]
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
    print("=== Regenerated all_results.npy: permutation curves per run (plot.py plots all 5) ===")
    summary = {}
    for run in ["run_0", "run_1", "run_2", "run_3", "run_4"]:
        results = np.load(f"{WS}/regen_{run}/all_results.npy", allow_pickle=True).item()
        assert "permutation_0_val_info" in results, sorted(results.keys())
        summary[run] = curve_summary(results, run)

    print("\n=== Repo final_info.json + paper Table 1, Permutation ===")
    for run in ["run_0", "run_3", "run_4"]:
        info = json.load(open(f"{REPO}/{run}/final_info.json"))["permutation"]["means"]
        print(f"  {run}: final_val_acc={info['final_val_acc_mean']:.4f} "
              f"step_val_acc_99={info['step_val_acc_99_mean']:.1f} "
              f"final_val_loss={info['final_val_loss_mean']:.4f}")
    print("  paper Table 1 'Permutation': Baseline acc 0.0359 / steps 7500.0* / loss 6.8042; "
          "Ours acc 0.9995 / steps 5270.0 / loss 0.0106")
    print("  NOTE: paper 'Ours' steps 5270.0 & loss 0.0106 match run_4 (5270.0 / 0.010567), "
          "NOT run_3 (5050.0 / 0.019624) which the caption attributes to 'Run 3'.")

    print("\n=== Panel (d) PNG dimensions ===")
    for p in [f"{REPO}/val_acc_permutation.png", f"{WS}/plot_sandbox/val_acc_permutation.png"]:
        print(f"  {p}: {png_size(p)}")

    r0, r3 = summary["run_0"], summary["run_3"]
    print("\n=== Claim-41 verdict inputs ===")
    print(f"  regen run_0 (Baseline): step99={r0[0]:.1f}, final_val_acc={r0[1]:.4f} "
          "-> never groks (paper baseline: 0.0359, sentinel 7500)")
    print(f"  regen run_3 (Ours):     step99={r3[0]:.1f}, final_val_acc={r3[1]:.4f} "
          "-> groks but unstable under unseeded split (repo run_3: 0.9995 / 5050.0)")
    print(f"  ordering Run3 >> Run0 holds (final val_acc): {r3[1] > r0[1]} "
          f"({r3[1]:.4f} vs {r0[1]:.4f})")


if __name__ == "__main__":
    main()