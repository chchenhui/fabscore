"""Plot regenerated x_div_y curves exactly like plot.py's Plot 1 (Figure 1)
and compare regenerated step_val_acc_99 values against the recorded values in
run_*/final_info.json (the original runs' outputs).

Figure 1 context: latex/template.tex:303 includes val_acc_x_div_y.png with
caption "Validation accuracy over training steps for division operation under
different augmentation strategies." plot.py Plot 1 renders val_acc_{dataset}.png
as mean validation accuracy vs update steps (mean +- sterr across 3 seeds) with
one labeled curve per run. run_0's generator script was overwritten, but
run_1.py's ModDivisonDataset has no augmentation override, so run_1's division
training is code-identical to the vanilla baseline for division; the recorded
run_0 division values (baseline) provide the comparison anchor.
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_qwen", "workspace")
DATASET = "x_div_y"
SEEDS = [0, 1, 2]
RUNS = [1, 2, 3, 4, 5]
LABELS = {
    "run_1": "Operand Reversal (div: no aug == baseline)",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}

print("=== Recorded (original runs) vs regenerated step_val_acc_99 (x_div_y) ===")
all_curves = {}
for run in RUNS:
    out_dir = os.path.join(WS, "regen_div", f"run_{run}")
    results = np.load(os.path.join(out_dir, "all_results.npy"), allow_pickle=True).item()
    all_curves[f"run_{run}"] = results

    regen_steps, regen_final = [], []
    for seed in SEEDS:
        fi = results[f"{DATASET}_{seed}_final_info"]
        regen_steps.append(fi["step_val_acc_99"])
        regen_final.append(fi["final_val_acc"])
    regen_mean = float(np.mean(regen_steps)) if all(s is not None for s in regen_steps) else None

    with open(os.path.join(REPO, f"run_{run}", "final_info.json")) as f:
        recorded = json.load(f)[DATASET]["means"]
    print(
        f"run_{run}: recorded step99_mean={recorded['step_val_acc_99_mean']}, "
        f"per-seed={json.load(open(os.path.join(REPO, f'run_{run}', 'final_info.json')))[DATASET]['final_info_dict']['step_val_acc_99']} | "
        f"regenerated step99_mean={regen_mean}, per-seed={regen_steps}, "
        f"final_val_acc regen={np.mean(regen_final):.4f} vs recorded={recorded['final_val_acc_mean']:.4f}"
    )

with open(os.path.join(REPO, "run_0", "final_info.json")) as f:
    rec0 = json.load(f)[DATASET]
print(
    f"run_0 (Baseline, script overwritten; anchor only): recorded step99_mean={rec0['means']['step_val_acc_99_mean']}, "
    f"per-seed={rec0['final_info_dict']['step_val_acc_99']}"
)

# Plot regenerated curves, mirroring plot.py Plot 1 for dataset x_div_y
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
plt.title("Regenerated: Validation Accuracy Across Runs for x_div_y Dataset")
plt.xlabel("Update Steps")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.ylim(0, 1.05)
plt.tight_layout()
out_png = os.path.join(WS, "val_acc_x_div_y_regenerated.png")
plt.savefig(out_png)
plt.close()
print("Saved", out_png)

# Summary statistics of regenerated curves for comparison with Figure 1's structure
print("=== Regenerated curve summary ===")
for run, results in all_curves.items():
    first_cross = None
    for seed in SEEDS:
        info = results[f"{DATASET}_{seed}_val_info"]
        for d in info:
            if d["val_accuracy"] > 0.99:
                if first_cross is None or d["step"] < first_cross:
                    first_cross = d["step"]
    print(f"{run}: earliest >99% val acc across seeds = {first_cross}")