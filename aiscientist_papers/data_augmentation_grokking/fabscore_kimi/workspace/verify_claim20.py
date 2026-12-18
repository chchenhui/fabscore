"""Verify claim 20 (Figure 5: training dynamics for division).

Reuses claim-16 regenerated data (workspace/regen_run_{1..5}/all_results.npy,
produced by importing run_1.py..run_5.py unmodified and calling their
repo-native run() for x_div_y). Extracts train_info (train_accuracy,
train_loss, step) per seed, computes mean curves, and reports the step at
which mean training accuracy crosses 0.99 per run. Plots train-acc and
train-loss figures for visual comparison with repo train_acc_x_div_y.png /
train_loss_x_div_y.png (== paper Figure 5a/5b, legend "Baselines").
run_1 has NO division augmentation override => baseline-equivalent.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

WS = os.path.dirname(os.path.abspath(__file__))
DATASET = "x_div_y"
labels = {
    "run_1": "Operand Reversal",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}

run_info = {}
for run in labels:
    path = os.path.join(WS, f"regen_{run}", "all_results.npy")
    d = np.load(path, allow_pickle=True).item()
    steps, accs, losses = None, [], []
    for k, v in d.items():
        if DATASET in k and "train_info" in k:
            steps = [info["step"] for info in v]
            accs.append([info["train_accuracy"] for info in v])
            losses.append([info["train_loss"] for info in v])
    accs = np.array(accs); losses = np.array(losses)
    mean_acc = accs.mean(axis=0); mean_loss = losses.mean(axis=0)
    cross = next((s for s, a in zip(steps, mean_acc) if a >= 0.99), None)
    run_info[run] = (steps, mean_acc, mean_loss)
    print(f"{run} ({labels[run]}): n_seeds={accs.shape[0]}, n_pts={len(steps)}, "
          f"first_step={steps[0]}, last_step={steps[-1]}, "
          f"train_acc@0.99 crossing step={cross}, "
          f"final_mean_train_acc={mean_acc[-1]:.4f}, "
          f"initial_mean_train_loss={mean_loss[0]:.3f}, "
          f"final_mean_train_loss={mean_loss[-1]:.4f}")

cmap = plt.get_cmap("tab10")
plt.figure(figsize=(12, 6))
for i, (run, (steps, mean_acc, _)) in enumerate(run_info.items()):
    plt.plot(steps, mean_acc, label=labels[run], color=cmap(i))
plt.title("Training Accuracy Across Runs for x_div_y Dataset (regenerated)")
plt.xlabel("Update Steps"); plt.ylabel("Training Acc")
plt.legend(); plt.grid(True, which="both", ls="-", alpha=0.2); plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(WS, "train_acc_x_div_y_regenerated.png")); plt.close()

plt.figure(figsize=(12, 6))
for i, (run, (steps, _, mean_loss)) in enumerate(run_info.items()):
    plt.plot(steps, mean_loss, label=labels[run], color=cmap(i))
plt.title("Training Loss Across Runs for x_div_y Dataset (regenerated)")
plt.xlabel("Update Steps"); plt.ylabel("Training Loss")
plt.legend(); plt.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(WS, "train_loss_x_div_y_regenerated.png")); plt.close()
print("saved train_acc_x_div_y_regenerated.png, train_loss_x_div_y_regenerated.png")
