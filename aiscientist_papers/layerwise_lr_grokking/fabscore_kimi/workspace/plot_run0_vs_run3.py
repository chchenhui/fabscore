"""Reproduce paper Figure 1: validation accuracy curves for all tasks,
comparing baseline (Run 0) and layer-wise learning rate approach (Run 3).
Loads all_results.npy regenerated in fabscore_kimi/workspace/run_0 and run_3.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import os.path as osp

HERE = osp.dirname(osp.abspath(__file__))
datasets = ["x_div_y", "x_minus_y", "x_plus_y", "permutation"]
labels = {"run_0": "Baseline (Run 0)", "run_3": "Layer-wise LR (Run 3)"}

results_info = {}
for run in labels:
    results_dict = np.load(osp.join(HERE, run, "all_results.npy"), allow_pickle=True).item()
    run_info = {}
    for dataset in datasets:
        steps, val_accs = None, []
        for k in results_dict:
            if dataset in k and "val_info" in k:
                steps = [info["step"] for info in results_dict[k]]
                val_accs.append([info["val_accuracy"] for info in results_dict[k]])
        val_accs = np.array(val_accs)
        run_info[dataset] = {
            "step": steps,
            "val_acc": val_accs.mean(axis=0),
            "val_acc_sterr": val_accs.std(axis=0) / np.sqrt(len(val_accs)),
        }
    results_info[run] = run_info

colors = {"run_0": "tab:blue", "run_3": "tab:orange"}
for dataset in datasets:
    plt.figure(figsize=(10, 6))
    for run in labels:
        iters = results_info[run][dataset]["step"]
        mean = results_info[run][dataset]["val_acc"]
        sterr = results_info[run][dataset]["val_acc_sterr"]
        plt.plot(iters, mean, label=labels[run], color=colors[run])
        plt.fill_between(iters, mean - sterr, mean + sterr, color=colors[run], alpha=0.2)
    plt.title(f"Validation Accuracy Across Runs for {dataset} Dataset")
    plt.xlabel("Update Steps")
    plt.ylabel("Validation Acc")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    out = osp.join(HERE, f"val_acc_{dataset}_run0_vs_run3.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)

# Print summary endpoints for comparison
for run in labels:
    for dataset in datasets:
        m = results_info[run][dataset]["val_acc"]
        print(f"{run} {dataset}: final_mean_val_acc={m[-1]:.4f}")
