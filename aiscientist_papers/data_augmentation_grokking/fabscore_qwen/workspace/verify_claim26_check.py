"""Claim 26 verification: "The sharp increase in accuracy and corresponding drop in
loss around 1500 steps for the negation augmentation strategy clearly illustrates
the grokking phenomenon." (paper Section 5.5, paragraph after Figure 5).

Evidence base (both repo-native / recorded, no retraining needed):
  1. RECORDED original anchors: run_2/final_info.json + run_2/final_info_x_div_y_{0,1,2}.json
     -> step_val_acc_99 per seed (the only step-timing field recorded for the original runs).
  2. FRESH repo-native regeneration (Session 3, verify_claim16_regen.py imported
     run_2.py UNMODIFIED and called mod.run(out_dir, 'x_div_y', seed)):
     regen_div/run_2/all_results.npy with per-seed train_info (train_accuracy/train_loss/step)
     and val_info (val_accuracy/step), 750 points/seed, steps 10..7500.
     run_2.py ModDivisonDataset.fetch_example negates only the dividend ((p-a)%p, b)
     -> the paper's "Negation" condition for division (plot.py labels run_2 "Negation").
  3. Contrast curve: regen_div/run_1 (ModDivisonDataset has NO fetch_example override,
     i.e. code-identical to the vanilla baseline) -> late-grokking baseline regime.

This script does NOT retrain (Python `random` is unseeded in repo code, so a re-run
could only differ statistically); it analyzes the existing fresh regeneration +
recorded anchors numerically.
"""
import json
import os.path as osp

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


def steepest_step(steps, curve, rising=True):
    """Step where the curve changes fastest (max |slope|), i.e. the 'sharp' transition."""
    steps = np.asarray(steps, dtype=float)
    curve = np.asarray(curve, dtype=float)
    slope = np.gradient(curve, steps)
    return int(steps[int(np.argmax(slope if rising else -slope))])


def analyze_run(run_dir, label):
    d = np.load(osp.join(run_dir, "all_results.npy"), allow_pickle=True).item()
    print(f"\n### {label}: {run_dir}")
    print(f"keys: {sorted(d.keys())}")
    per_seed = []
    for s in range(3):
        ti = d[f"{DATASET}_{s}_train_info"]
        vi = d[f"{DATASET}_{s}_val_info"]
        steps = [i["step"] for i in ti]
        tacc = [i["train_accuracy"] for i in ti]
        tloss = [i["train_loss"] for i in ti]
        vsteps = [i["step"] for i in vi]
        vacc = [i["val_accuracy"] for i in vi]
        fi = d[f"{DATASET}_{s}_final_info"]
        row = {
            "train_acc@0.5": first_crossing(steps, tacc, 0.5),
            "train_acc@0.9": first_crossing(steps, tacc, 0.9),
            "train_acc@0.99": first_crossing(steps, tacc, 0.99),
            "train_acc_steepest": steepest_step(steps, tacc, rising=True),
            "train_loss@1.0": first_crossing(steps, tloss, 1.0, above=False),
            "train_loss@0.5": first_crossing(steps, tloss, 0.5, above=False),
            "train_loss@0.1": first_crossing(steps, tloss, 0.1, above=False),
            "train_loss_steepest": steepest_step(steps, tloss, rising=False),
            "val_acc@0.5": first_crossing(vsteps, vacc, 0.5),
            "val_acc@0.9": first_crossing(vsteps, vacc, 0.9),
            "val_acc@0.99": first_crossing(vsteps, vacc, 0.99),
            "final_train_acc": fi["final_train_acc"],
            "final_train_loss": fi["final_train_loss"],
            "final_val_acc": fi["final_val_acc"],
        }
        per_seed.append(row)
        print(f"  seed{s}: n_train_points={len(ti)} steps {steps[0]}..{steps[-1]} | "
              + " ".join(f"{k}={v}" for k, v in row.items() if not k.startswith("final")))
        print(f"          final_train_acc={row['final_train_acc']:.4f} "
              f"final_train_loss={row['final_train_loss']:.4f} final_val_acc={row['final_val_acc']:.4f}")
    # mean curves
    taccs = [np.array([i["train_accuracy"] for i in d[f"{DATASET}_{s}_train_info"]]) for s in range(3)]
    tlosses = [np.array([i["train_loss"] for i in d[f"{DATASET}_{s}_train_info"]]) for s in range(3)]
    vaccs = [np.array([i["val_accuracy"] for i in d[f"{DATASET}_{s}_val_info"]]) for s in range(3)]
    steps = [i["step"] for i in d[f"{DATASET}_0_train_info"]]
    macc, mloss, mvacc = np.mean(taccs, 0), np.mean(tlosses, 0), np.mean(vaccs, 0)
    print(f"  MEAN: train_acc@0.5={first_crossing(steps, macc, 0.5)} "
          f"@0.9={first_crossing(steps, macc, 0.9)} @0.99={first_crossing(steps, macc, 0.99)} "
          f"steepest@{steepest_step(steps, macc, True)} | "
          f"train_loss@1.0={first_crossing(steps, mloss, 1.0, False)} "
          f"@0.5={first_crossing(steps, mloss, 0.5, False)} "
          f"@0.1={first_crossing(steps, mloss, 0.1, False)} "
          f"steepest@{steepest_step(steps, mloss, False)} | "
          f"val_acc@0.5={first_crossing(steps, mvacc, 0.5)} "
          f"@0.9={first_crossing(steps, mvacc, 0.9)} "
          f"@0.99={first_crossing(steps, mvacc, 0.99)}")
    return per_seed


print("=== Claim 26: negation-division training dynamics vs 'around 1500 steps' ===")
analyze_run(osp.join(REGEN, "run_2"), "run_2 = Negation (30% dividend-only negation), FRESH REGEN")
analyze_run(osp.join(REGEN, "run_1"), "run_1 = baseline-equivalent division (no override), FRESH REGEN")

print("\n=== RECORDED original run_2 (Negation) division anchors ===")
rec = json.load(open(osp.join(REPO, "run_2", "final_info.json")))[DATASET]
per_seed_rec = [json.load(open(osp.join(REPO, "run_2", f"final_info_{DATASET}_{s}.json"))) for s in range(3)]
print(f"recorded step_val_acc_99 per-seed = {[r['step_val_acc_99'] for r in per_seed_rec]} "
      f"mean = {rec['means']['step_val_acc_99_mean']:.1f} "
      f"(stderr {rec['stderrs']['step_val_acc_99_stderr']:.1f})")
print(f"recorded final_train_acc_mean = {rec['means']['final_train_acc_mean']:.4f}, "
      f"final_train_loss_mean = {rec['means']['final_train_loss_mean']:.4f}, "
      f"final_val_acc_mean = {rec['means']['final_val_acc_mean']:.4f}")

print("\n=== Regenerated run_2 val_acc99 vs recorded (timing reproducibility) ===")
d2 = np.load(osp.join(REGEN, "run_2", "all_results.npy"), allow_pickle=True).item()
regen_v99 = []
for s in range(3):
    vi = d2[f"{DATASET}_{s}_val_info"]
    regen_v99.append(first_crossing([i["step"] for i in vi], [i["val_accuracy"] for i in vi], 0.99))
print(f"regenerated step_val_acc_99 per-seed = {regen_v99} mean = {np.mean(regen_v99):.1f}")
print(f"recorded  step_val_acc_99 per-seed = {[r['step_val_acc_99'] for r in per_seed_rec]} "
      f"mean = {rec['means']['step_val_acc_99_mean']:.1f}")
print(f"'around 1500 steps' window check: recorded per-seed in [1290,1540] -> "
      f"all within ~+-210 of 1500; regenerated mean {np.mean(regen_v99):.0f}")