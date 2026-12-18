"""Plot permutation train/val loss curves from regenerated all_results.npy.

Adapted from repo plot.py (same aggregation: mean over seeds, stderr band),
restricted to permutation and reading from regen_perm/run_* dirs in this workspace.
"""
import json
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
REGEN = osp.join(HERE, "regen_perm")

labels = {
    "run_0": "Baseline",
    "run_1": "Xavier (Glorot)",
    "run_2": "He",
    "run_3": "Orthogonal",
    "run_4": "Kaiming Normal",
}

dataset = "permutation"
results_info = {}
for folder in labels:
    results_dict = np.load(osp.join(REGEN, folder, "all_results.npy"), allow_pickle=True).item()
    steps, train_losses, val_losses = None, [], []
    for k in results_dict:
        if dataset in k and "val_info" in k:
            steps = [info["step"] for info in results_dict[k]]
            val_losses.append([info["val_loss"] for info in results_dict[k]])
        if dataset in k and "train_info" in k:
            train_losses.append([info["train_loss"] for info in results_dict[k]])
    results_info[folder] = {
        "step": steps,
        "train_loss": np.mean(train_losses, axis=0),
        "train_loss_sterr": np.std(train_losses, axis=0) / np.sqrt(len(train_losses)),
        "val_loss": np.mean(val_losses, axis=0),
        "val_loss_sterr": np.std(val_losses, axis=0) / np.sqrt(len(val_losses)),
    }

for kind in ["train_loss", "val_loss"]:
    plt.figure(figsize=(10, 6))
    for run, label in labels.items():
        iters = results_info[run]["step"]
        mean = results_info[run][kind]
        sterr = results_info[run][kind + "_sterr"]
        plt.plot(iters, mean, label=label)
        plt.fill_between(iters, mean - sterr, mean + sterr, alpha=0.2)
    plt.title(f"{'Training' if kind=='train_loss' else 'Validation'} Loss Across Runs for permutation Dataset (regenerated)")
    plt.xlabel("Update Steps")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    out = osp.join(HERE, f"regen_{kind}_permutation.png")
    plt.savefig(out)
    plt.close()
    print("wrote", out)

# also dump S99 crossing steps + final losses per run/seed for numeric comparison
s99 = {}
final_losses = {}
for run in labels:
    d = np.load(osp.join(REGEN, run, "all_results.npy"), allow_pickle=True).item()
    per_seed, train_f, val_f = [], [], []
    for seed in range(3):
        steps = [i["step"] for i in d[f"permutation_{seed}_val_info"]]
        accs = [i["val_accuracy"] for i in d[f"permutation_{seed}_val_info"]]
        cross = next((s for s, a in zip(steps, accs) if a > 0.99), 7500)
        per_seed.append(cross)
        train_f.append(d[f"permutation_{seed}_train_info"][-1]["train_loss"])
        val_f.append(d[f"permutation_{seed}_val_info"][-1]["val_loss"])
    s99[run] = per_seed
    final_losses[run] = {"train_loss_final": train_f, "val_loss_final": val_f}
with open(osp.join(HERE, "regen_s99_permutation.json"), "w") as f:
    json.dump({"s99": s99, "final_losses": final_losses}, f, indent=2)
print(json.dumps({"s99": s99, "final_losses": final_losses}))
