"""Claim 21 verification: Figure 5(b) = train_loss_x_div_y.png ('Training loss for division').

This session REUSES the Session 3/6 repo-native regeneration artifacts (no new training runs):
  - workspace/regen_div/run_1..run_5/all_results.npy  (fresh x_div_y curve data, produced in
    Session 3 by importing run_1.py..run_5.py UNMODIFIED and calling
    mod.run(out_dir, 'x_div_y', seed); train_info carries train_loss per step)
  - workspace/train_loss_x_div_y_regenerated.png      (Figure 5(b) re-render produced in
    Session 6 from that data using the historical train-loss plotting code restored from
    log.txt ~lines 2634-2656; current plot.py loads train_loss data but renders only
    val_acc/steps/final_val_acc figures)

This script (a) confirms the reused artifacts are intact and contain the train_loss data
that Figure 5(b) plots, (b) prints the key numbers against the paper's claim context
('sharp increase in accuracy and corresponding drop in loss around 1500 steps for the
negation augmentation strategy'; latex/template.tex:398-405 + following paragraph), and
(c) re-renders the training-loss figure from the data with the restored historical code
to demonstrate the regeneration path works end-to-end in this session.
"""
import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = osp.join(REPO, "fabscore_qwen", "workspace")
REGEN = osp.join(WS, "regen_div")
DATASET = "x_div_y"


def first_crossing(steps, curve, thresh, above=True):
    for s, c in zip(steps, curve):
        if (above and c >= thresh) or (not above and c <= thresh):
            return s
    return None


print("=== Artifact integrity: Figure 5(b) images ===")
p = osp.join(WS, "train_loss_x_div_y_regenerated.png")
print(f"regenerated (Session 6): exists={osp.exists(p)} size={Image.open(p).size}")
p0 = osp.join(REPO, "train_loss_x_div_y.png")
print(f"root original:           exists={osp.exists(p0)} size={Image.open(p0).size}")

print("\n=== Reused curve data: regen_div/run_*/all_results.npy (Session 3) ===")
train_loss_curves = {}
for run in ["run_1", "run_2", "run_3", "run_4", "run_5"]:
    path = osp.join(REGEN, run, "all_results.npy")
    d = np.load(path, allow_pickle=True).item()
    print(f"{run}: keys={sorted(d.keys())}")
    losses = []
    for s in range(3):
        ti = d[f"{DATASET}_{s}_train_info"]
        steps = [i["step"] for i in ti]
        tloss = [i["train_loss"] for i in ti]
        losses.append(tloss)
        l10 = first_crossing(steps, tloss, 0.1, above=False)
        fi = d[f"{DATASET}_{s}_final_info"]
        print(
            f"  seed{s}: train_info points={len(ti)} steps {steps[0]}..{steps[-1]} "
            f"train_loss first={tloss[0]:.4f} last={tloss[-1]:.4f} "
            f"train_loss<0.1 @ {l10} steps final_train_loss={fi['final_train_loss']:.4f}"
        )
    train_loss_curves[run] = (steps, np.mean(losses, axis=0))

print("\n=== Mean train-loss curve crossings (mean over 3 seeds) ===")
for run, (steps, mean) in train_loss_curves.items():
    l10 = first_crossing(steps, mean, 0.1, above=False)
    print(f"{run}: mean train_loss<=0.1 @ {l10} steps")

print("\n=== Negation (run_2): loss drop vs paper's 'around 1500 steps' ===")
d = np.load(osp.join(REGEN, "run_2", "all_results.npy"), allow_pickle=True).item()
for s in range(3):
    vi = d[f"{DATASET}_{s}_val_info"]
    v99 = first_crossing([i["step"] for i in vi], [i["val_accuracy"] for i in vi], 0.99)
    print(f"  run_2 seed{s}: val_acc>=0.99 @ {v99} steps")
rec = json.load(open(osp.join(REPO, "run_2", "final_info.json")))[DATASET]
print(
    f"  recorded run_2 step_val_acc_99 mean={rec['means']['step_val_acc_99_mean']:.1f} "
    f"per-seed={[json.load(open(osp.join(REPO, 'run_2', f'final_info_{DATASET}_{s}.json')))['step_val_acc_99'] for s in range(3)]}"
)
print("\n=== Recorded final_train_loss means (original runs) vs regenerated ===")
for run in ["run_0", "run_1", "run_2", "run_3", "run_4", "run_5"]:
    fi = json.load(open(osp.join(REPO, run, "final_info.json")))[DATASET]["means"]
    print(
        f"{run}: recorded final_train_loss_mean={fi['final_train_loss_mean']:.4f} "
        f"final_train_acc_mean={fi['final_train_acc_mean']:.4f}"
    )

# ---- re-render Figure 5(b) from the reused data with the restored historical code ----
labels = {
    "run_1": "Operand Reversal",
    "run_2": "Negation",
    "run_3": "Combined (15%)",
    "run_4": "Combined (30%)",
    "run_5": "Combined (20%)",
}
runs = list(labels.keys())
colors = [mcolors.rgb2hex(plt.get_cmap("tab20")(i)) for i in np.linspace(0, 1, len(runs))]

plt.figure(figsize=(10, 6))
for i, run in enumerate(runs):
    steps, mean = train_loss_curves[run]
    losses = [
        [x["train_loss"] for x in np.load(osp.join(REGEN, run, "all_results.npy"), allow_pickle=True).item()[f"{DATASET}_{s}_train_info"]]
        for s in range(3)
    ]
    sterr = np.std(losses, axis=0) / np.sqrt(len(losses))
    plt.plot(steps, mean, label=labels[run], color=colors[i])
    plt.fill_between(steps, mean - sterr, mean + sterr, color=colors[i], alpha=0.2)
plt.title(f"Training Loss Across Runs for {DATASET} Dataset")
plt.xlabel("Update Steps")
plt.ylabel("Training Loss")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
out = osp.join(WS, "train_loss_x_div_y_rerender_session8.png")
plt.savefig(out)
plt.close()
print(f"\n=== Fresh re-render this session (regeneration path re-verified) ===")
print(f"saved: {out} size={Image.open(out).size}")