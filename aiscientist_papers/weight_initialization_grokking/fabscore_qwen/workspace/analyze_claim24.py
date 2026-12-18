"""Claim 24 analysis: Figure 4 (permutation train/val loss across init methods).

Compares ORIGINAL recorded metrics (run_*/final_info.json) with the FRESH
repo-native regeneration (fabscore_qwen/workspace/regen_claim21/run_*/all_results.npy,
produced by experiment.py/run_1.py..run_5.py in session 3). Curve-level check of
the paper's statement: "Orthogonal initialization significantly outperformed other
methods, achieving the lowest training and validation losses."
"""
import json
import os

import numpy as np

ROOT = "/home/chenhui/fabscore_eval/aiscientist_papers/weight_initialization_grokking"
WS = os.path.join(ROOT, "fabscore_qwen", "workspace")
REGEN = os.path.join(WS, "regen_claim21")
RUNS = ["run_0", "run_1", "run_2", "run_3", "run_4", "run_5"]
LABELS = {
    "run_0": "Baseline(custom uniform -0.1,0.1)",
    "run_1": "Xavier",
    "run_2": "He",
    "run_3": "Orthogonal",
    "run_4": "Kaiming Normal",
    "run_5": "Uniform-dup(baseline code)",
}


def load_orig(run):
    with open(os.path.join(ROOT, run, "final_info.json")) as f:
        return json.load(f)["permutation"]


def load_regen_trajectories(run):
    d = np.load(os.path.join(REGEN, run, "all_results.npy"), allow_pickle=True).item()
    out = {}
    for kind, key_sub in [("train", "train_info"), ("val", "val_info")]:
        steps, losses = [], []
        for seed in range(3):
            k = f"permutation_{seed}_{key_sub}"
            infos = d[k]
            steps.append([i["step"] for i in infos])
            losses.append(
                [i["train_loss"] if kind == "train" else i["val_loss"] for i in infos]
            )
        steps = np.array(steps[0])
        losses = np.array(losses)  # (3 seeds, n_points)
        out[kind] = {"steps": steps, "mean": losses.mean(axis=0), "per_seed": losses}
    return out


def curve_stats(traj):
    """Curve-level summary of a loss trajectory."""
    steps, mean = traj["steps"], traj["mean"]
    n = len(steps)
    last_q = mean[int(0.75 * n):]
    return {
        "final_step": float(mean[-1]),
        "mean_over_last_quarter": float(last_q.mean()),
        "mean_over_all_steps": float(mean.mean()),
        "min_over_curve": float(mean.min()),
        "argmin_step": float(steps[int(mean.argmin())]),
    }


def main():
    result = {"claim_index": 24, "task": "permutation"}

    # --- ORIGINAL recorded (data behind the original Figure 4 PNGs) ---
    orig = {}
    for run in RUNS:
        p = load_orig(run)
        orig[run] = {
            "label": LABELS[run],
            "final_train_loss": p["means"]["final_train_loss_mean"],
            "final_val_loss": p["means"]["final_val_loss_mean"],
            "step_val_acc_99": p["means"]["step_val_acc_99_mean"],
            "final_val_acc": p["means"]["final_val_acc_mean"],
            "per_seed_final_val_loss": p["final_info_dict"]["final_val_loss"],
            "per_seed_S99": p["final_info_dict"]["step_val_acc_99"],
        }
    result["original_recorded"] = orig

    def ranking(key):
        order = sorted(RUNS, key=lambda r: orig[r][key])
        return [(r, round(orig[r][key], 4)) for r in order]

    result["original_rank_train_loss"] = ranking("final_train_loss")
    result["original_rank_val_loss"] = ranking("final_val_loss")
    result["original_rank_S99"] = ranking("step_val_acc_99")

    # --- FRESH regeneration trajectories ---
    fresh = {}
    for run in RUNS:
        traj = load_regen_trajectories(run)
        fresh[run] = {
            "label": LABELS[run],
            "train_curve_stats": curve_stats(traj["train"]),
            "val_curve_stats": curve_stats(traj["val"]),
            "n_points": len(traj["val"]["steps"]),
            "val_curve_checkpoints": {
                str(s): float(traj["val"]["mean"][np.searchsorted(traj["val"]["steps"], s)])
                for s in [500, 1500, 3000, 4500, 6000, 7500]
            },
            "train_curve_checkpoints": {
                str(s): float(traj["train"]["mean"][np.searchsorted(traj["train"]["steps"], s)])
                for s in [500, 1500, 3000, 4500, 6000, 7500]
            },
        }
        with open(os.path.join(REGEN, run, "final_info.json")) as f:
            fi = json.load(f)["permutation"]["means"]
        fresh[run]["regen_final_train_loss"] = fi["final_train_loss_mean"]
        fresh[run]["regen_final_val_loss"] = fi["final_val_loss_mean"]
        fresh[run]["regen_S99"] = fi["step_val_acc_99_mean"]
        fresh[run]["regen_final_val_acc"] = fi["final_val_acc_mean"]
    result["fresh_regeneration"] = fresh

    fr_train = sorted(RUNS, key=lambda r: fresh[r]["regen_final_train_loss"])
    fr_val = sorted(RUNS, key=lambda r: fresh[r]["regen_final_val_loss"])
    fr_s99 = sorted(RUNS, key=lambda r: fresh[r]["regen_S99"])
    result["fresh_rank_train_loss"] = [
        (r, round(fresh[r]["regen_final_train_loss"], 4)) for r in fr_train
    ]
    result["fresh_rank_val_loss"] = [
        (r, round(fresh[r]["regen_final_val_loss"], 4)) for r in fr_val
    ]
    result["fresh_rank_S99"] = [(r, round(fresh[r]["regen_S99"], 1)) for r in fr_s99]

    # Curve-level "lowest loss" comparison (paper's figure-level statement)
    result["curve_level_val_loss_rank_last_quarter"] = [
        (r, round(fresh[r]["val_curve_stats"]["mean_over_last_quarter"], 4))
        for r in sorted(RUNS, key=lambda r: fresh[r]["val_curve_stats"]["mean_over_last_quarter"])
    ]
    result["curve_level_train_loss_rank_last_quarter"] = [
        (r, round(fresh[r]["train_curve_stats"]["mean_over_last_quarter"], 4))
        for r in sorted(RUNS, key=lambda r: fresh[r]["train_curve_stats"]["mean_over_last_quarter"])
    ]

    # Which method has the lowest val curve at each of several step ranges (fresh)
    step_windows = [(0, 1500), (1500, 3000), (3000, 4500), (4500, 6000), (6000, 7500)]
    win_ranks = {}
    for lo, hi in step_windows:
        per_run_mean = {}
        for r in RUNS:
            d = np.load(os.path.join(REGEN, r, "all_results.npy"), allow_pickle=True).item()
            all_losses, all_steps = [], None
            for seed in range(3):
                infos = d[f"permutation_{seed}_val_info"]
                s = np.array([i["step"] for i in infos])
                l = np.array([i["val_loss"] for i in infos])
                all_losses.append(l)
                all_steps = s
            m = np.mean(np.array(all_losses), axis=0)
            mask = (all_steps >= lo) & (all_steps < hi)
            per_run_mean[r] = float(m[mask].mean())
        order = sorted(RUNS, key=lambda r: per_run_mean[r])
        win_ranks[f"{lo}-{hi}"] = [(r, round(per_run_mean[r], 4)) for r in order]
    result["fresh_val_loss_window_ranks"] = win_ranks

    # --- format check: root original PNGs vs regenerated PNGs ---
    from PIL import Image
    fmt = {}
    for name in ["train_loss_permutation.png", "val_loss_permutation.png"]:
        o = Image.open(os.path.join(ROOT, name))
        n = Image.open(os.path.join(WS, "fig4_check", name))
        fmt[name] = {
            "original": {"size": o.size, "mode": o.mode},
            "regenerated": {"size": n.size, "mode": n.mode},
        }
    result["png_format_check"] = fmt

    out = os.path.join(WS, "regen_claim24_permutation_analysis.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()