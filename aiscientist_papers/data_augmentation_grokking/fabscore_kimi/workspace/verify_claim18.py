"""Claim 18 verification: regenerate x_minus_y val-accuracy curves for run_1..run_5
using the repo's own training scripts (run_i.py) and re-plot like plot.py.

Only the subtraction dataset is trained (the claim concerns Figure 3 = subtraction).
run_0 (Baseline) cannot be regenerated repo-natively because experiment.py was
overwritten in place and is now byte-identical to run_5.py; the stored
run_0/final_info.json mean (4720 steps) is used as the baseline reference.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_kimi", "workspace")

DATASET = "x_minus_y"
SEEDS = [0, 1, 2]
RUNS = [1, 2, 3, 4, 5]
LABELS = {
    "run_1": "Operand Reversal",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}

# Stored reference values from the original run dirs
print("=== Stored step_val_acc_99_mean (x_minus_y) from repo run_*/final_info.json ===")
for i in [0, 1, 2, 3, 4, 5]:
    with open(os.path.join(REPO, f"run_{i}", "final_info.json")) as f:
        fi = json.load(f)
    print(f"run_{i}: step_val_acc_99_mean={fi[DATASET]['means']['step_val_acc_99_mean']}, "
          f"final_val_acc_mean={fi[DATASET]['means']['final_val_acc_mean']:.4f}")

all_curves = {}
for i in RUNS:
    script = os.path.join(REPO, f"run_{i}.py")
    out_dir = os.path.join(WS, f"regen_minus_run_{i}")
    os.makedirs(out_dir, exist_ok=True)
    sys.argv = [script, f"--out_dir={out_dir}"]
    spec = importlib.util.spec_from_file_location(f"run_{i}_mod_minus", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    results = {}
    for seed in SEEDS:
        t0 = time.time()
        final_info, train_info, val_info = mod.run(out_dir, DATASET, seed)
        dt = time.time() - t0
        results[f"{DATASET}_{seed}_final_info"] = final_info
        results[f"{DATASET}_{seed}_train_info"] = train_info
        results[f"{DATASET}_{seed}_val_info"] = val_info
        print(f"run_{i} seed {seed}: step_val_acc_99={final_info['step_val_acc_99']}, "
              f"final_val_acc={final_info['final_val_acc']:.4f}, time={dt:.1f}s", flush=True)
    with open(os.path.join(out_dir, "all_results.npy"), "wb") as f:
        np.save(f, results)
    all_curves[f"run_{i}"] = results

# Plot regenerated curves (mirroring plot.py's Plot 1 logic, subtraction only)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(all_curves)))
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
plt.savefig(os.path.join(WS, "val_acc_x_minus_y_regenerated.png"))
print("Saved", os.path.join(WS, "val_acc_x_minus_y_regenerated.png"))
