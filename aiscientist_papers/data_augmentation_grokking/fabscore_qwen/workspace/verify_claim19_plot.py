"""Claim 19 verification: Figure 5 = train_acc_x_div_y.png + train_loss_x_div_y.png
('Training dynamics for division operation under different augmentation strategies').

The original run_*/all_results.npy curve data is missing from all run dirs, so this
script regenerates Figure 5 from the FRESH repo-native regeneration produced in
Session 3 (workspace/regen_div/run_1..run_5/all_results.npy, created by importing
run_1.py..run_5.py unmodified and calling mod.run(out_dir, 'x_div_y', seed)).

The plotting section is restored verbatim from the historical plot.py version
preserved in the SEARCH block of log.txt (~lines 2640-2720): figsize=(10,6),
title 'Training Accuracy/Loss Across Runs for {dataset} Dataset', mean +- sterr
over 3 seeds with fill_between, tab20 colors.

Note: the original figure included a run_0 'Baseline' curve; the run_0 script was
overwritten in place, but run_1.py's ModDivisonDataset has NO fetch_example
override, so run_1's division training is code-identical to the vanilla baseline
(established in Session 3). regen_div therefore covers run_1..run_5.
"""
import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = osp.join(REPO, "fabscore_qwen", "workspace")
REGEN = osp.join(WS, "regen_div")
DATASET = "x_div_y"

# ---- load fresh regenerated curve data (Session 3, repo-native) ----
final_results = {}
results_info = {}
runs_avail = []
for folder in sorted(os.listdir(REGEN)):
    if folder.startswith("run") and osp.isdir(osp.join(REGEN, folder)):
        runs_avail.append(folder)
        # per-seed final_info JSONs written by run_*.py during regen
        per_seed = {}
        for s in range(3):
            p = osp.join(REGEN, folder, f"final_info_{DATASET}_{s}.json")
            if osp.exists(p):
                per_seed[s] = json.load(open(p))
        final_results[folder] = per_seed
        results_dict = np.load(
            osp.join(REGEN, folder, "all_results.npy"), allow_pickle=True
        ).item()
        train_losses, train_accs, val_accs = [], [], []
        steps = None
        for k in results_dict.keys():
            if DATASET in k and "train_info" in k:
                train_losses.append([i["train_loss"] for i in results_dict[k]])
                train_accs.append([i["train_accuracy"] for i in results_dict[k]])
                steps = [i["step"] for i in results_dict[k]]
            if DATASET in k and "val_info" in k:
                val_accs.append([i["val_accuracy"] for i in results_dict[k]])
        mean_train_accs = np.mean(train_accs, axis=0)
        mean_train_losses = np.mean(train_losses, axis=0)
        sterr_train_accs = np.std(train_accs, axis=0) / np.sqrt(len(train_accs))
        sterr_train_losses = np.std(train_losses, axis=0) / np.sqrt(len(train_losses))
        results_info[folder] = {
            "step": steps,
            "train_acc": mean_train_accs,
            "train_acc_sterr": sterr_train_accs,
            "train_loss": mean_train_losses,
            "train_loss_sterr": sterr_train_losses,
            "val_acc": np.mean(val_accs, axis=0) if val_accs else None,
        }

labels = {
    "run_0": "Baseline",
    "run_1": "Operand Reversal",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}
runs = runs_avail  # run_1..run_5 (run_1 division == baseline-equivalent)
colors = [mcolors.rgb2hex(plt.get_cmap("tab20")(i)) for i in np.linspace(0, 1, len(runs))]

# ---- restored historical plotting section (log.txt SEARCH block) ----
for dataset in [DATASET]:
    plt.figure(figsize=(10, 6))
    for i, run in enumerate(runs):
        iters = results_info[run]["step"]
        mean = results_info[run]["train_loss"]
        sterr = results_info[run]["train_loss_sterr"]
        plt.plot(iters, mean, label=labels[run], color=colors[i])
        plt.fill_between(iters, mean - sterr, mean + sterr, color=colors[i], alpha=0.2)
    plt.title(f"Training Loss Across Runs for {dataset} Dataset")
    plt.xlabel("Update Steps")
    plt.ylabel("Training Loss")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(osp.join(WS, f"train_loss_{dataset}_regenerated.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    for i, run in enumerate(runs):
        iters = results_info[run]["step"]
        mean = results_info[run]["train_acc"]
        sterr = results_info[run]["train_acc_sterr"]
        plt.plot(iters, mean, label=labels[run], color=colors[i])
        plt.fill_between(iters, mean - sterr, mean + sterr, color=colors[i], alpha=0.2)
    plt.title(f"Training Accuracy Across Runs for {dataset} Dataset")
    plt.xlabel("Update Steps")
    plt.ylabel("Training Acc")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(osp.join(WS, f"train_acc_{dataset}_regenerated.png"))
    plt.close()

# ---- numeric diagnostics ----
def first_crossing(steps, curve, thresh, above=True):
    for s, c in zip(steps, curve):
        if (above and c >= thresh) or (not above and c <= thresh):
            return s
    return None

print("=== Per-run/per-seed training-dynamics diagnostics (fresh regen data) ===")
for run in runs:
    d = np.load(osp.join(REGEN, run, "all_results.npy"), allow_pickle=True).item()
    for s in range(3):
        ti = d[f"{DATASET}_{s}_train_info"]
        vi = d[f"{DATASET}_{s}_val_info"]
        steps = [i["step"] for i in ti]
        tacc = [i["train_accuracy"] for i in ti]
        tloss = [i["train_loss"] for i in ti]
        vacc = [i["val_accuracy"] for i in vi]
        t99 = first_crossing(steps, tacc, 0.99)
        l10 = first_crossing(steps, tloss, 0.1, above=False)
        v99 = first_crossing(steps, vacc, 0.99)
        fi = d[f"{DATASET}_{s}_final_info"]
        print(
            f"{run} seed{s}: train_acc99@{t99}  train_loss<0.1@{l10}  val_acc99@{v99}  "
            f"final_train_acc={fi['final_train_acc']:.4f} final_train_loss={fi['final_train_loss']:.4f}"
        )

print("\n=== Mean-curve crossings (mean over 3 seeds) ===")
for run in runs:
    ri = results_info[run]
    t99 = first_crossing(ri["step"], ri["train_acc"], 0.99)
    l10 = first_crossing(ri["step"], ri["train_loss"], 0.1, above=False)
    v99 = first_crossing(ri["step"], ri["val_acc"], 0.99)
    print(
        f"{run} ({labels[run]}): mean train_acc>=0.99 @ {t99} steps; "
        f"mean train_loss<=0.1 @ {l10} steps; mean val_acc>=0.99 @ {v99} steps"
    )

print("\n=== Recorded original anchors (run_*/final_info*.json) for comparison ===")
for run in ["run_0", "run_1", "run_2", "run_3", "run_4", "run_5"]:
    p = osp.join(REPO, run, "final_info.json")
    fi = json.load(open(p))[DATASET]
    per_seed = []
    for s in range(3):
        sp = osp.join(REPO, run, f"final_info_{DATASET}_{s}.json")
        if osp.exists(sp):
            per_seed.append(json.load(open(sp))["step_val_acc_99"])
    print(
        f"{run}: recorded step_val_acc_99 mean={fi['means']['step_val_acc_99_mean']:.1f} "
        f"per-seed={per_seed} final_train_acc_mean={fi['means']['final_train_acc_mean']:.4f} "
        f"final_train_loss_mean={fi['means']['final_train_loss_mean']:.4f}"
    )

print("\nSaved:", osp.join(WS, "train_acc_x_div_y_regenerated.png"),
      osp.join(WS, "train_loss_x_div_y_regenerated.png"))