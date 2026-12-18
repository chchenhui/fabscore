"""Claim 23 (Figure 3) verification analysis.

Figure 3 = train_acc_x_div_y.png + val_acc_x_div_y.png (latex/template.tex
fig:acc_x_div_y, lines 443-460), produced by plot.py from run_*/all_results.npy.

The original run_*/all_results.npy are missing, so this compares:
  (a) ORIGINAL recorded metrics: run_*/final_info.json -> x_div_y section
      (per-seed final_train_acc / final_val_acc / step_val_acc_99 + means)
  (b) FRESH regeneration: fabscore_qwen/workspace/regen_claim21/run_*/all_results.npy
      (produced by the repo's own experiment.py / run_1.py..run_5.py in session 3)
      -> x_div_y train/val accuracy trajectories per seed, mean-curve checkpoints,
         and a cross-task "most challenging" comparison (x_plus_y / x_minus_y /
         x_div_y val-acc checkpoints and S99 from the same regenerated files)

Paper claims checked (Sec 6 + figure text, template.tex:460):
  1. "The x_div_y task ... proved to be the most challenging among the
     arithmetic operations."
  2. "all initialization methods struggled to achieve high accuracy initially"
  3. "Xavier and He initializations eventually outperformed the others"
  4. "Xavier initialization reached 99% validation accuracy in 2537 steps,
     while the baseline required 4200 steps."

Usage: python analyze_claim23.py <regen_root> <repo_root> <out_json>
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
TASK = "x_div_y"
OTHER_TASKS = ["x_plus_y", "x_minus_y"]
CHECKPOINTS = [100, 500, 1000, 1500, 2000, 3000, 5000, 7500]


def first_step_above(accs, steps, thresh):
    for st, a in zip(steps, accs):
        if a > thresh:
            return st
    return 7500


# ---------- (a) ORIGINAL recorded final_info.json ----------
orig = {}
for run, label in METHODS.items():
    p = os.path.join(repo_root, run, "final_info.json")
    with open(p) as f:
        x = json.load(f)[TASK]
    orig[run] = {
        "label": label,
        "per_seed_final_train_acc": x["final_info_dict"]["final_train_acc"],
        "per_seed_final_val_acc": x["final_info_dict"]["final_val_acc"],
        "per_seed_S99": x["final_info_dict"]["step_val_acc_99"],
        "mean_final_train_acc": round(x["means"]["final_train_acc_mean"], 6),
        "mean_final_val_acc": round(x["means"]["final_val_acc_mean"], 6),
        "mean_S99": round(x["means"]["step_val_acc_99_mean"], 2),
        "mean_final_val_loss": round(x["means"]["final_val_loss_mean"], 6),
    }

orig_s99_rank = sorted(
    [(r, orig[r]["mean_S99"]) for r in METHODS], key=lambda t: t[1]
)

# Cross-task original S99 means (for "most challenging" check)
orig_task_s99 = {}
for run in METHODS:
    with open(os.path.join(repo_root, run, "final_info.json")) as f:
        fi = json.load(f)
    orig_task_s99[run] = {
        t: round(fi[t]["means"]["step_val_acc_99_mean"], 2)
        for t in ["x_plus_y", "x_minus_y", "x_div_y", "permutation"]
    }

# ---------- (b) FRESH regeneration trajectories ----------
regen = {}
for run, label in METHODS.items():
    npy = os.path.join(regen_root, run, "all_results.npy")
    d = np.load(npy, allow_pickle=True).item()
    per_seed = []
    va_acc_curves = []
    for s in range(3):
        va = d[f"{TASK}_{s}_val_info"]
        steps = [m["step"] for m in va]
        va_accs = [m["val_accuracy"] for m in va]
        va_acc_curves.append(va_accs)
        per_seed.append({
            "seed": s,
            "first_val_acc_gt_099_step": first_step_above(va_accs, steps, 0.99),
            "final_val_acc": round(va_accs[-1], 4),
        })
    va_mean = np.array(va_acc_curves).mean(axis=0)
    with open(os.path.join(regen_root, run, "final_info.json")) as f:
        mean_s99_regen = json.load(f)[TASK]["means"]["step_val_acc_99_mean"]
    regen[run] = {
        "label": label,
        "per_seed": per_seed,
        "mean_final_val_acc": round(float(va_mean[-1]), 4),
        "mean_S99_from_regen_final_info": round(mean_s99_regen, 2),
        "val_acc_curve_checkpoints": {
            str(st): round(float(va_mean[int(st / 10) - 1]), 4) for st in CHECKPOINTS
        },
    }

# Cross-task regenerated mean val-acc checkpoints (for "most challenging" check)
regen_task_checkpoints = {}
for task in [TASK] + OTHER_TASKS:
    regen_task_checkpoints[task] = {}
    for run in METHODS:
        npy = os.path.join(regen_root, run, "all_results.npy")
        d = np.load(npy, allow_pickle=True).item()
        curves = []
        for s in range(3):
            va = d[f"{task}_{s}_val_info"]
            curves.append([m["val_accuracy"] for m in va])
        m = np.array(curves).mean(axis=0)
        regen_task_checkpoints[task][run] = {
            str(st): round(float(m[int(st / 10) - 1]), 4) for st in CHECKPOINTS
        }

regen_s99_rank = sorted(
    [(r, regen[r]["mean_S99_from_regen_final_info"]) for r in METHODS],
    key=lambda t: t[1],
)
regen_final_valacc_rank = sorted(
    [(r, regen[r]["mean_final_val_acc"]) for r in METHODS], key=lambda t: -t[1]
)

# Mean-across-methods S99 per task in regeneration (most-challenging check)
regen_task_mean_s99 = {}
for task in [TASK] + OTHER_TASKS:
    vals = []
    for run in METHODS:
        with open(os.path.join(regen_root, run, "final_info.json")) as f:
            vals.append(json.load(f)[task]["means"]["step_val_acc_99_mean"])
    regen_task_mean_s99[task] = round(float(np.mean(vals)), 2)

out = {
    "task": TASK,
    "original_recorded": orig,
    "original_rank_by_mean_S99_low_to_high": orig_s99_rank,
    "original_per_task_S99_means": orig_task_s99,
    "regenerated": regen,
    "regenerated_rank_by_mean_S99_low_to_high": regen_s99_rank,
    "regenerated_rank_by_mean_final_val_acc_high_to_low": regen_final_valacc_rank,
    "regenerated_val_acc_checkpoints_per_task": regen_task_checkpoints,
    "regenerated_mean_S99_per_task": regen_task_mean_s99,
    "paper_claims": {
        "x_div_y_most_challenging_arithmetic_task": {
            "original_mean_S99_by_task_across_runs": {
                t: round(
                    float(np.mean([orig_task_s99[r][t] for r in METHODS])), 2
                )
                for t in ["x_plus_y", "x_minus_y", "x_div_y"]
            },
            "regenerated_mean_S99_by_task": regen_task_mean_s99,
        },
        "all_methods_struggled_initially": {
            "note": "mean val acc at early checkpoints (regen); original has no trajectories",
            "regen_val_acc_at_step_500": {
                r: regen[r]["val_acc_curve_checkpoints"]["500"] for r in METHODS
            },
            "regen_val_acc_at_step_1500": {
                r: regen[r]["val_acc_curve_checkpoints"]["1500"] for r in METHODS
            },
        },
        "xavier_and_he_outperformed": {
            "original_S99_rank": orig_s99_rank,
            "original_note": "run_3 Orthogonal S99 1643 but final val acc < 1 (never stabilized); "
                             "compare final val acc means too",
            "regenerated_S99_rank": regen_s99_rank,
            "regenerated_final_val_acc_rank": regen_final_valacc_rank,
        },
        "xavier_S99_2537_vs_baseline_4200": {
            "original_xavier_S99_mean": orig["run_1"]["mean_S99"],
            "original_baseline_S99_mean": orig["run_0"]["mean_S99"],
            "paper_values": [2537, 4200],
        },
    },
}

with open(out_path, "w") as f:
    json.dump(out, f, indent=2)

print(json.dumps(out, indent=2))