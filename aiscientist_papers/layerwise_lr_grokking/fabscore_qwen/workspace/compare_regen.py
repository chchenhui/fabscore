"""Compare regenerated all_results.npy (workspace) against repo run_0/run_3 final_info.json.

For each task: mean val-acc curve across seeds (same aggregation as plot.py),
first step where mean val_acc > 0.99, and final val_acc / val_loss.
Prints a comparison table vs the repo's recorded final_info.json.
"""
import json
import sys

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/layerwise_lr_grokking"
WS = REPO + "/fabscore_qwen/workspace"
DATASETS = ["x_div_y", "x_minus_y", "x_plus_y", "permutation"]


def load_regen(run):
    results = np.load(f"{WS}/regen_{run}/all_results.npy", allow_pickle=True).item()
    out = {}
    for ds in DATASETS:
        val_lists, steps = [], None
        per_seed_first99 = []
        for seed in range(3):
            key = f"{ds}_{seed}_val_info"
            if key not in results:
                raise KeyError(f"missing {key}")
            v = results[key]
            val_lists.append(v)
            steps = [info["step"] for info in v]
            accs = [i["val_accuracy"] for i in v]
            per_seed_first99.append(
                next((s for s, a in zip(steps, accs) if a > 0.99), 7500.0)
            )
        mean_acc = np.mean([[i["val_accuracy"] for i in v] for v in val_lists], axis=0)
        mean_loss = np.mean([[i["val_loss"] for i in v] for v in val_lists], axis=0)
        out[ds] = {
            "mean_val_acc_final": float(mean_acc[-1]),
            "mean_val_loss_final": float(mean_loss[-1]),
            # same metric as repo: mean over per-seed first-step-with-acc>0.99
            "step_val_acc_99_mean": float(np.mean(per_seed_first99)),
            "steps": steps,
            "mean_acc": mean_acc,
        }
    return out


def main():
    for run in ["run_0", "run_3"]:
        repo_info = json.load(open(f"{REPO}/{run}/final_info.json"))
        regen = load_regen(run)
        print(f"\n===== {run} =====")
        print(f"{'task':<12} {'metric':<28} {'repo':>12} {'regen':>12}")
        for ds in DATASETS:
            r = repo_info[ds]["means"]
            g = regen[ds]
            rows = [
                ("final_val_acc_mean", r["final_val_acc_mean"], g["mean_val_acc_final"]),
                ("final_val_loss_mean", r["final_val_loss_mean"], g["mean_val_loss_final"]),
                ("step_val_acc_99_mean", r["step_val_acc_99_mean"], g["step_val_acc_99_mean"]),
            ]
            for name, rv, gv in rows:
                print(f"{ds:<12} {name:<28} {rv:>12.4f} {gv:>12.4f}")


if __name__ == "__main__":
    main()