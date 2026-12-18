"""Claim 20 verification: Figure 5(a) = train_acc_x_div_y.png ('Training accuracy for division').

This session REUSES the Session 3/6 artifacts (no new training runs):
  - workspace/regen_div/run_1..run_5/all_results.npy  (fresh repo-native x_div_y curve
    data, produced by importing run_1.py..run_5.py unmodified and calling
    mod.run(out_dir, 'x_div_y', seed) in Session 3)
  - workspace/train_acc_x_div_y_regenerated.png        (Figure 5(a) re-rendered in
    Session 6 from that data using the historical plotting code restored from log.txt)

This script only confirms the reused artifacts are intact and contain the
train_accuracy data that Figure 5(a) plots, and prints the key numbers for the
paper's claim context ('sharp increase in accuracy ... around 1500 steps for the
negation augmentation strategy'; latex/template.tex:392-405 + following paragraph).
"""
import json
import os
import os.path as osp

from PIL import Image
import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = osp.join(REPO, "fabscore_qwen", "workspace")
REGEN = osp.join(WS, "regen_div")
DATASET = "x_div_y"


def first_crossing(steps, curve, thresh, above=True):
    for s, c in zip(steps, curve):
        if (above and c >= thresh) or (not above and c <= thresh):
            return s
    return None


print("=== Artifact integrity: regenerated Figure 5(a) image ===")
p = osp.join(WS, "train_acc_x_div_y_regenerated.png")
im = Image.open(p)
print(f"{p}: exists={osp.exists(p)} size={im.size} mtime={osp.getmtime(p):.0f}")
p0 = osp.join(REPO, "train_acc_x_div_y.png")
print(f"root original {p0}: exists={osp.exists(p0)} size={Image.open(p0).size}")

print("\n=== Reused curve data: regen_div/run_*/all_results.npy (Session 3) ===")
for run in ["run_1", "run_2", "run_3", "run_4", "run_5"]:
    path = osp.join(REGEN, run, "all_results.npy")
    d = np.load(path, allow_pickle=True).item()
    keys = sorted(d.keys())
    print(f"{run}: keys={keys}")
    for s in range(3):
        ti = d[f"{DATASET}_{s}_train_info"]
        steps = [i["step"] for i in ti]
        tacc = [i["train_accuracy"] for i in ti]
        t99 = first_crossing(steps, tacc, 0.99)
        print(
            f"  seed{s}: train_info points={len(ti)} steps {steps[0]}..{steps[-1]} "
            f"train_acc first={tacc[0]:.4f} last={tacc[-1]:.4f} "
            f"train_acc>=0.99 @ {t99} steps"
        )

print("\n=== Negation (run_2) val-acc grokking crossings vs paper's 'around 1500 steps' ===")
d = np.load(osp.join(REGEN, "run_2", "all_results.npy"), allow_pickle=True).item()
for s in range(3):
    vi = d[f"{DATASET}_{s}_val_info"]
    v99 = first_crossing([i["step"] for i in vi], [i["val_accuracy"] for i in vi], 0.99)
    print(f"  run_2 seed{s}: val_acc>=0.99 @ {v99} steps")
rec = json.load(open(osp.join(REPO, "run_2", "final_info.json")))[DATASET]
print(f"  recorded run_2 step_val_acc_99 mean={rec['means']['step_val_acc_99_mean']:.1f} "
      f"per-seed={[json.load(open(osp.join(REPO, 'run_2', f'final_info_{DATASET}_{s}.json')))['step_val_acc_99'] for s in range(3)]}")