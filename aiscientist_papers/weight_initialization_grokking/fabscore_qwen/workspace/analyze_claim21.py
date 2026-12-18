"""Claim 21 (Figure 1) post-regeneration analysis.

Loads the freshly regenerated run_*/all_results.npy (produced by the repo's own
experiment.py / run_1.py..run_5.py) and compares the x_plus_y train/val
accuracy trajectories against the ORIGINAL run_*/final_info.json records.

Usage: python analyze_claim21.py <regen_root> <repo_root>
"""
import json
import os
import sys

import numpy as np

regen_root, repo_root = sys.argv[1], sys.argv[2]

METHODS = {
    "run_0": "Baseline (uniform -0.1..0.1)",
    "run_1": "Xavier (Glorot)",
    "run_2": "He (kaiming_uniform)",
    "run_3": "Orthogonal",
    "run_4": "Kaiming Normal",
    "run_5": "Uniform (dup of baseline)",
}

out = {}
for run, label in METHODS.items():
    d = np.load(os.path.join(regen_root, run, "all_results.npy"), allow_pickle=True).item()
    with open(os.path.join(regen_root, run, "final_info.json")) as f:
        fi = json.load(f)["x_plus_y"]
    per_seed = []
    for s in range(3):
        tr = d[f"x_plus_y_{s}_train_info"]
        va = d[f"x_plus_y_{s}_val_info"]
        steps = [m["step"] for m in va]
        val_accs = [m["val_accuracy"] for m in va]
        train_accs = [m["train_accuracy"] for m in tr]
        # grokking descriptor: first eval step with val_acc > 0.99
        first99 = next((st for st, a in zip(steps, val_accs) if a > 0.99), 7500)
        per_seed.append({
            "seed": s,
            "S99_recorded": fi["final_info_dict"]["step_val_acc_99"][s],
            "first_val_acc_gt_099_step": first99,
            "final_train_acc": round(train_accs[-1], 4),
            "final_val_acc": round(val_accs[-1], 4),
            "val_acc_at_500": round(val_accs[49], 4),
            "val_acc_at_1500": round(val_accs[149], 4),
        })
    tr_curves = np.array([[m["train_accuracy"] for m in d[f"x_plus_y_{s}_train_info"]] for s in range(3)])  # (3, 750)
    va_curves = np.array([[m["val_accuracy"] for m in d[f"x_plus_y_{s}_val_info"]] for s in range(3)])
    tr_mean = tr_curves.mean(axis=0)
    va_mean = va_curves.mean(axis=0)
    out[run] = {
        "label": label,
        "S99_mean_regen": fi["means"]["step_val_acc_99_mean"],
        "per_seed": per_seed,
        "train_acc_curve_checkpoints": {str(st): round(float(tr_mean[int(st / 10) - 1]), 4) for st in [100, 500, 1000, 3000, 7500]},
        "val_acc_curve_checkpoints": {str(st): round(float(va_mean[int(st / 10) - 1]), 4) for st in [100, 500, 1000, 1500, 3000, 5000, 7500]},
    }

print(json.dumps(out, indent=2))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "regen_claim21_xplus_analysis.json"), "w") as f:
    json.dump(out, f, indent=2)

# Compare against ORIGINAL recorded metrics
print("\n=== ORIGINAL run_*/final_info.json (x_plus_y) ===")
orig = {}
for run in METHODS:
    with open(os.path.join(repo_root, run, "final_info.json")) as f:
        d = json.load(f)
    x = d["x_plus_y"]
    orig[run] = x["final_info_dict"]["step_val_acc_99"]
    print(f"{run} ({METHODS[run]}): per-seed S99={x['final_info_dict']['step_val_acc_99']} mean={x['means']['step_val_acc_99_mean']:.2f}")