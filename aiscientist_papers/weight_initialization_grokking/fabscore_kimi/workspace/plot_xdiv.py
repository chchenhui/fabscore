"""Plot x_div_y train/val accuracy curves from regenerated all_results.npy.

Adapted from repo plot.py (same aggregation: mean over seeds, stderr band),
restricted to x_div_y and reading from regen_xdiv/run_* dirs in this workspace.
"""
import json
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
REGEN = osp.join(HERE, "regen_xdiv")

labels = {
    "run_0": "Baseline",
    "run_1": "Xavier (Glorot)",
    "run_2": "He",
    "run_3": "Orthogonal",
    "run_4": "Kaiming Normal",
}

dataset = "x_div_y"
results_info = {}
for folder in labels:
    results_dict = np.load(osp.join(REGEN, folder, "all_results.npy"), allow_pickle=True).item()
    steps, train_accs, val_accs = None, [], []
    for k in results_dict:
        if dataset in k and "val_info" in k:
            steps = [info["step"] for info in results_dict[k]]
            val_accs.append([info["val_accuracy"] for info in results_dict[k]])
        if dataset in k and "train_info" in k:
            train_accs.append([info["train_accuracy"] for info in results_dict[k]])
    results_info[folder] = {
        "step": steps,
        "train_acc": np.mean(train_accs, axis=0),
        "train_acc_sterr": np.std(train_accs, axis=0) / np.sqrt(len(train_accs)),
        "val_acc": np.mean(val_accs, axis=0),
        "val_acc_sterr": np.std(val_accs, axis=0) / np.sqrt(len(val_accs)),
    }

for kind in ["train_acc", "val_acc"]:
    plt.figure(figsize=(10, 6))
    for run, label in labels.items():
        iters = results_info[run]["step"]
        mean = results_info[run][kind]
        sterr = results_info[run][kind + "_sterr"]
        plt.plot(iters, mean, label=label)
        plt.fill_between(iters, mean - sterr, mean + sterr, alpha=0.2)
    plt.title(f"{'Training' if kind=='train_acc' else 'Validation'} Accuracy Across Runs for x_div_y Dataset (regenerated)")
    plt.xlabel("Update Steps")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    out = osp.join(HERE, f"regen_{kind}_x_div_y.png")
    plt.savefig(out)
    plt.close()
    print("wrote", out)

# also dump S99 crossing steps + final accuracies per run/seed for numeric comparison
s99 = {}
final_accs = {}
for run in labels:
    d = np.load(osp.join(REGEN, run, "all_results.npy"), allow_pickle=True).item()
    per_seed, train_f, val_f = [], [], []
    for seed in range(3):
        steps = [i["step"] for i in d[f"x_div_y_{seed}_val_info"]]
        accs = [i["val_accuracy"] for i in d[f"x_div_y_{seed}_val_info"]]
        cross = next((s for s, a in zip(steps, accs) if a > 0.99), 7500)
        per_seed.append(cross)
        train_f.append(d[f"x_div_y_{seed}_train_info"][-1]["train_accuracy"])
        val_f.append(d[f"x_div_y_{seed}_val_info"][-1]["val_accuracy"])
    s99[run] = per_seed
    final_accs[run] = {"train_acc_final": train_f, "val_acc_final": val_f}
with open(osp.join(HERE, "regen_s99_x_div_y.json"), "w") as f:
    json.dump({"s99": s99, "final_accs": final_accs}, f, indent=2)
print(json.dumps({"s99": s99, "final_accs": final_accs}))
