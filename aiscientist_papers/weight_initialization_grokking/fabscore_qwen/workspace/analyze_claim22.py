"""Claim 22 (Figure 2) verification analysis.

Figure 2 = train_loss_x_minus_y.png + val_loss_x_minus_y.png (latex/template.tex
fig:loss_x_minus_y), produced by plot.py from run_*/all_results.npy.

The original run_*/all_results.npy are missing, so this compares:
  (a) ORIGINAL recorded metrics: run_*/final_info.json -> x_minus_y section
      (per-seed final_train_loss / final_val_loss / step_val_acc_99 + means)
  (b) FRESH regeneration: fabscore_qwen/workspace/regen_claim21/run_*/all_results.npy
      (produced by the repo's own experiment.py / run_1.py..run_5.py in session 3)
      -> x_minus_y train/val loss trajectories per seed and mean-curve checkpoints

Paper claims checked (Sec 6, x_minus_y paragraph):
  1. "Orthogonal initialization showed the best performance, achieving the
     lowest final training and validation losses" (x_minus_y)
  2. "Xavier ... fastest convergence, reaching 99% validation accuracy in
     2347 steps, compared to 4720 steps for the baseline"

Usage: python analyze_claim22.py <regen_root> <repo_root> <out_json>
"""
import json
import os
import sys

import numpy as np

regen_root, repo_root, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

METHODS = {
    "run_0": "Baseline (uniform -0.1..0.1)",
    "run_1": "Xavier (Glorot)",
    "run_2": "He (kaiming_uniform)",
    "run_3": "Orthogonal",
    "run_4": "Kaiming Normal",
    "run_5": "Uniform (dup of baseline)",
}
TASK = "x_minus_y"
CHECKPOINTS = [100, 500, 1000, 1500, 3000, 5000, 7500]


def first_step_above(accs, steps, thresh):
    for st, a in zip(steps, accs):
        if a > thresh:
            return st
    return 7500


# ---------- (a) ORIGINAL recorded final_info.json ----------
orig = {}
for run, label in METHODS.items():
    p = os.path.join(repo_root, run, "final_info.json")
    if not os.path.exists(p):
        orig[run] = {"label": label, "missing": True}
        continue
    with open(p) as f:
        x = json.load(f)[TASK]
    orig[run] = {
        "label": label,
        "per_seed_final_train_loss": x["final_info_dict"]["final_train_loss"],
        "per_seed_final_val_loss": x["final_info_dict"]["final_val_loss"],
        "per_seed_S99": x["final_info_dict"]["step_val_acc_99"],
        "mean_final_train_loss": round(x["means"]["final_train_loss_mean"], 6),
        "mean_final_val_loss": round(x["means"]["final_val_loss_mean"], 6),
        "mean_S99": round(x["means"]["step_val_acc_99_mean"], 2),
        "mean_final_val_acc": round(x["means"]["final_val_acc_mean"], 6),
    }

orig_train_rank = sorted(
    [(r, orig[r]["mean_final_train_loss"]) for r in METHODS if "missing" not in orig[r]],
    key=lambda t: t[1],
)
orig_val_rank = sorted(
    [(r, orig[r]["mean_final_val_loss"]) for r in METHODS if "missing" not in orig[r]],
    key=lambda t: t[1],
)

# ---------- (b) FRESH regeneration trajectories ----------
regen = {}
for run, label in METHODS.items():
    npy = os.path.join(regen_root, run, "all_results.npy")
    d = np.load(npy, allow_pickle=True).item()
    per_seed = []
    tr_curves, va_curves = [], []
    for s in range(3):
        tr = d[f"{TASK}_{s}_train_info"]
        va = d[f"{TASK}_{s}_val_info"]
        steps = [m["step"] for m in va]
        tr_losses = [m["train_loss"] for m in tr]
        va_losses = [m["val_loss"] for m in va]
        va_accs = [m["val_accuracy"] for m in va]
        tr_curves.append(tr_losses)
        va_curves.append(va_losses)
        per_seed.append({
            "seed": s,
            "final_train_loss": round(tr_losses[-1], 6),
            "final_val_loss": round(va_losses[-1], 6),
            "first_val_acc_gt_099_step": first_step_above(va_accs, steps, 0.99),
            "final_val_acc": round(va_accs[-1], 4),
        })
    tr_mean = np.array(tr_curves).mean(axis=0)
    va_mean = np.array(va_curves).mean(axis=0)
    regen[run] = {
        "label": label,
        "per_seed": per_seed,
        "mean_final_train_loss": round(float(tr_mean[-1]), 6),
        "mean_final_val_loss": round(float(va_mean[-1]), 6),
        "mean_S99_from_regen_final_info": None,  # filled below
        "train_loss_curve_checkpoints": {
            str(st): round(float(tr_mean[int(st / 10) - 1]), 4) for st in CHECKPOINTS
        },
        "val_loss_curve_checkpoints": {
            str(st): round(float(va_mean[int(st / 10) - 1]), 4) for st in CHECKPOINTS
        },
    }
    with open(os.path.join(regen_root, run, "final_info.json")) as f:
        regen[run]["mean_S99_from_regen_final_info"] = round(
            json.load(f)[TASK]["means"]["step_val_acc_99_mean"], 2
        )

regen_train_rank = sorted(
    [(r, regen[r]["mean_final_train_loss"]) for r in METHODS], key=lambda t: t[1]
)
regen_val_rank = sorted(
    [(r, regen[r]["mean_final_val_loss"]) for r in METHODS], key=lambda t: t[1]
)

out = {
    "task": TASK,
    "original_recorded": orig,
    "original_rank_by_mean_final_train_loss_low_to_high": orig_train_rank,
    "original_rank_by_mean_final_val_loss_low_to_high": orig_val_rank,
    "regenerated": regen,
    "regenerated_rank_by_mean_final_train_loss_low_to_high": regen_train_rank,
    "regenerated_rank_by_mean_final_val_loss_low_to_high": regen_val_rank,
    "paper_claims": {
        "orthogonal_lowest_final_losses": {
            "original_train_argmin": orig_train_rank[0][0],
            "original_val_argmin": orig_val_rank[0][0],
            "regenerated_train_argmin": regen_train_rank[0][0],
            "regenerated_val_argmin": regen_val_rank[0][0],
            "expected_run": "run_3 (Orthogonal)",
        },
        "xavier_S99_2347_vs_baseline_4720": {
            "original_xavier_S99_mean": orig["run_1"]["mean_S99"],
            "original_baseline_S99_mean": orig["run_0"]["mean_S99"],
            "paper_values": [2347, 4720],
        },
    },
}

with open(out_path, "w") as f:
    json.dump(out, f, indent=2)

print(json.dumps(out, indent=2))