"""Claim 14 comparison: regenerated per-epoch train/val losses vs reported run.

Loads working/experiment_data.npy from the regeneration run and compares:
  1. per-epoch val_loss trajectory vs the journal-recorded stdout values
  2. per-epoch train-vs-val gap per dataset (the figure's key comparative element)
  3. final train/dev/test metrics vs Table 1 / journal metric dict
  4. regenerated cm_*.npy vs shipped cm_*.npy of the reported run
"""
import json
import os
import re
import sys

import numpy as np

WS = os.path.dirname(os.path.abspath(__file__))
SUB = "/home/chenhui/fabscore_eval/agents4sci_rej/submission_341"
REPORTED_DIR = os.path.join(
    SUB,
    "agents4science_submission/2025-09-13_11-32-42_resource_centric_ppm_agents_attempt_0/"
    "logs/0-run/experiment_results/experiment_726b2721d45c4800b9381c5d265fefcb_proc_332087",
)

# --- recorded val_loss trajectory from the reported run's journal stdout ---
RECORDED_VAL = {
    "BPI2012": [0.5594, 0.5308, 0.5333, 0.5195, 0.5221, 0.5249, 0.5073, 0.5113, 0.5105, 0.5201],
    "BPI2017": [0.4172, 0.4004, 0.3864, 0.3847, 0.3812, 0.3802, 0.3769, 0.3799, 0.3805, 0.3756],
    "ROAD":    [0.4913, 0.4561, 0.4566, 0.4482, 0.4355, 0.4334, 0.4328, 0.4334, 0.4274, 0.4329],
}
# --- recorded final scalar losses (journal metric dict) ---
RECORDED_FINAL_LOSS = {
    "BPI2012": {"train": 0.5148, "dev": 0.5073, "ts": 0.5355},
    "BPI2017": {"train": 0.3607, "dev": 0.3756, "ts": 0.3877},
    "ROAD":    {"train": 0.4662, "dev": 0.4274, "ts": 0.4833},
}
TABLE1_TEST = {  # loss, top1, top3, f1
    "BPI2012": (0.5355, 0.7569, 0.9874, 0.5872),
    "BPI2017": (0.3877, 0.8332, 0.9906, 0.5710),
    "ROAD":    (0.4833, 0.8020, 0.9936, 0.4740),
}

def main():
    npy_path = os.path.join(WS, "working", "experiment_data.npy")
    data = np.load(npy_path, allow_pickle=True).item()
    print("datasets in regenerated experiment_data:", list(data.keys()))
    out = {}
    for ds in ["BPI2012", "BPI2017", "ROAD"]:
        d = data[ds]
        train = [y for (_, y) in d["losses"]["train"]]
        val = [y for (_, y) in d["losses"]["val"]]
        rec_val = RECORDED_VAL[ds]
        print(f"\n=== {ds} ===")
        print(f"epochs: {len(train)}")
        print("train_loss per epoch:", [round(x, 4) for x in train])
        print("val_loss   per epoch:", [round(x, 4) for x in val])
        print("recorded val_loss   :", rec_val)
        diffs = [round(v - r, 4) for v, r in zip(val, rec_val)]
        print("val diff (regen - recorded):", diffs,
              "| max abs diff:", round(max(abs(x) for x in diffs), 4))
        gaps = [t - v for t, v in zip(train, val)]
        print("train-val gap per epoch:", [round(g, 4) for g in gaps])
        print(f"mean gap: {round(float(np.mean(gaps)), 4)} | "
              f"gap over epochs 3-10: {round(float(np.mean(gaps[2:])), 4)}")
        # final metrics
        fin = {k: d["metrics"][k][-1][1] for k in ("train", "val", "test")}
        print("final train loss/acc:", round(fin["train"]["loss"], 4), round(fin["train"]["acc"], 4))
        print("final val   loss/acc:", round(fin["val"]["loss"], 4), round(fin["val"]["acc"], 4))
        tl, ta, t3, f1 = fin["test"]["loss"], fin["test"]["acc"], fin["test"]["top3"], fin["test"]["macro_f1"]
        exp_loss, exp_acc, exp_top3, exp_f1 = TABLE1_TEST[ds]
        print(f"test: loss={tl:.4f} (Table1 {exp_loss}) acc={ta:.4f} (Table1 {exp_acc}) "
              f"top3={t3:.4f} (Table1 {exp_top3}) f1={f1:.4f} (Table1 {exp_f1})")
        out[ds] = {
            "train_loss": train, "val_loss": val,
            "val_diff_vs_recorded": diffs,
            "gaps": gaps, "mean_gap": float(np.mean(gaps)),
            "final": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in fin.items()},
        }
        # cm comparison
        cm_new = np.load(os.path.join(WS, "working", f"cm_{ds}.npy"))
        cm_old = np.load(os.path.join(REPORTED_DIR, f"cm_{ds}.npy"))
        same = cm_new.shape == cm_old.shape and np.array_equal(cm_new, cm_old)
        print(f"cm_{ds}.npy identical to shipped reported-run cm: {same} "
              f"(shapes {cm_new.shape} vs {cm_old.shape})")
        out[ds]["cm_identical"] = bool(same)
    # cross-dataset gap comparison (the figure's claim)
    print("\n=== CLAIM CHECK: mean train-val gap per dataset (epochs 1-10) ===")
    for ds in ["BPI2012", "BPI2017", "ROAD"]:
        print(f"{ds}: mean_gap={out[ds]['mean_gap']:.4f}")
    with open(os.path.join(WS, "claim14_comparison.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\nwrote claim14_comparison.json")

if __name__ == "__main__":
    main()