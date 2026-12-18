"""Plot regenerated x_minus_y curves exactly like plot.py's Plot 1 (Figure 3)
and compare regenerated step_val_acc_99 values against the recorded values in
run_*/final_info.json (the original runs' outputs).

Figure 3 context: latex/template.tex:339 includes val_acc_x_minus_y.png with
caption "Validation accuracy over training steps for subtraction operation
under different augmentation strategies." Section 5.2 text (template.tex:344):
"all augmentation strategies significantly outperformed the baseline for
subtraction. The combined strategy (15%) shows the fastest grokking, with a
sharp increase in validation accuracy around 1000 steps." plot.py Plot 1
renders val_acc_{dataset}.png as mean validation accuracy vs update steps
(mean +- sterr across 3 seeds) with one labeled curve per run (labels: run_0
Baseline ... run_5 Combined (20%)). run_0's generator script was overwritten;
its curve is reconstructed by verify_claim18_baseline.py (vanilla
AbstractDataset.fetch_example, imported from run_1.py). Recorded run_0
subtraction values (step99 mean 4720, per-seed [4910, 4350, 4900]) anchor the
original Baseline curve.
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_qwen", "workspace")
DATASET = "x_minus_y"
SEEDS = [0, 1, 2]
RUNS = [0, 1, 2, 3, 4, 5]
LABELS = {
    "run_0": "Baseline (reconstructed)",
    "run_1": "Operand Reversal",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}

print("=== Recorded (original runs) vs regenerated step_val_acc_99 (x_minus_y) ===")
all_curves = {}
for run in RUNS:
    out_dir = os.path.join(WS, "regen_sub", f"run_{run}")
    results = np.load(os.path.join(out_dir, "all_results.npy"), allow_pickle=True).item()
    all_curves[f"run_{run}"] = results

    regen_steps, regen_final = [], []
    for seed in SEEDS:
        fi = results[f"{DATASET}_{seed}_final_info"]
        regen_steps.append(fi["step_val_acc_99"])
        regen_final.append(fi["final_val_acc"])
    regen_mean = float(np.mean(regen_steps)) if all(s is not None for s in regen_steps) else None

    with open(os.path.join(REPO, f"run_{run}", "final_info.json")) as f:
        recorded = json.load(f)[DATASET]
    tag = "" if run > 0 else " [reconstructed baseline; anchor only]"
    note = ""
    if run == 1:
        note = " (run_1 subtraction has NO override: code-identical to vanilla baseline)"
    print(
        f"run_{run}{tag}{note}: recorded step99_mean={recorded['means']['step_val_acc_99_mean']}, "
        f"per-seed={recorded['final_info_dict']['step_val_acc_99']} | "
        f"regenerated step99_mean={regen_mean}, per-seed={regen_steps}, "
        f"final_val_acc regen={np.mean(regen_final):.4f} vs recorded={recorded['means']['final_val_acc_mean']:.4f}"
    )

# Plot regenerated curves, mirroring plot.py Plot 1 for dataset x_minus_y
plt.figure(figsize=(12, 6))
colors = [matplotlib.colors.rgb2hex(c) for c in plt.get_cmap("tab20")(np.linspace(0, 1, len(all_curves)))]
for idx, (run, results) in enumerate(all_curves.items()):
    val_accs = []
    steps = None
    for seed in SEEDS:
        info = results[f"{DATASET}_{seed}_val_info"]
        steps = [d["step"] for d in info]
        val_accs.append([d["val_accuracy"] for d in info])
    mean = np.mean(val_accs, axis=0)
    sterr = np.std(val_accs, axis=0) / np.sqrt(len(val_accs))
    plt.plot(steps, mean, label=LABELS[run], color=colors[idx])
    plt.fill_between(steps, mean - sterr, mean + sterr, color=colors[idx], alpha=0.2)
plt.title("Regenerated: Validation Accuracy Across Runs for x_minus_y Dataset")
plt.xlabel("Update Steps")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.ylim(0, 1.05)
plt.tight_layout()
out_png = os.path.join(WS, "val_acc_x_minus_y_regenerated.png")
plt.savefig(out_png)
plt.close()
print("Saved", out_png)

# Summary statistics of regenerated curves for comparison with Figure 3's structure
print("=== Regenerated curve summary ===")
for run, results in all_curves.items():
    per_seed_cross = []
    for seed in SEEDS:
        info = results[f"{DATASET}_{seed}_val_info"]
        cross = next((d["step"] for d in info if d["val_accuracy"] > 0.99), None)
        per_seed_cross.append(cross)
    finals = [results[f"{DATASET}_{seed}_final_info"]["final_val_acc"] for seed in SEEDS]
    print(f"run_{run}: per-seed first >99% val acc = {per_seed_cross}, final_val_acc per seed = {finals}")