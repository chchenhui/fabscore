"""Compare regenerated all_results.npy for runs 0-4 against repo final_info.json.

For each task: mean val-acc across seeds, mean per-seed first-step-with-val_acc>0.99
(the repo's step_val_acc_99 metric), and final val_loss. Prints repo vs regen side
by side. Also prints a summary of grokking behavior relevant to Figure 1.
"""
import json

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/layerwise_lr_grokking"
WS = REPO + "/fabscore_qwen/workspace"
DATASETS = ["x_div_y", "x_minus_y", "x_plus_y", "permutation"]
RUNS = ["run_0", "run_1", "run_2", "run_3", "run_4"]


def load_regen(run):
    results = np.load(f"{WS}/regen_{run}/all_results.npy", allow_pickle=True).item()
    out = {}
    for ds in DATASETS:
        val_lists, steps = [], None
        per_seed_first99 = []
        for seed in range(3):
            v = results[f"{ds}_{seed}_val_info"]
            val_lists.append(v)
            steps = [info["step"] for info in v]
            accs = [info["val_accuracy"] for info in v]
            per_seed_first99.append(
                next((s for s, a in zip(steps, accs) if a > 0.99), 7500.0)
            )
        mean_acc = np.mean([[i["val_accuracy"] for i in v] for v in val_lists], axis=0)
        mean_loss = np.mean([[i["val_loss"] for i in v] for v in val_lists], axis=0)
        out[ds] = {
            "final_val_acc": float(mean_acc[-1]),
            "final_val_loss": float(mean_loss[-1]),
            "step99": float(np.mean(per_seed_first99)),
        }
    return out


def main():
    for run in RUNS:
        repo_info = json.load(open(f"{REPO}/{run}/final_info.json"))
        regen = load_regen(run)
        print(f"\n===== {run} =====")
        print(f"{'task':<12} {'metric':<16} {'repo':>10} {'regen':>10}")
        for ds in DATASETS:
            r = repo_info[ds]["means"]
            g = regen[ds]
            for name, rv, gv in [
                ("val_acc_final", r["final_val_acc_mean"], g["final_val_acc"]),
                ("val_loss_final", r["final_val_loss_mean"], g["final_val_loss"]),
                ("step_val_acc_99", r["step_val_acc_99_mean"], g["step99"]),
            ]:
                print(f"{ds:<12} {name:<16} {rv:>10.4f} {gv:>10.4f}")


if __name__ == "__main__":
    main()