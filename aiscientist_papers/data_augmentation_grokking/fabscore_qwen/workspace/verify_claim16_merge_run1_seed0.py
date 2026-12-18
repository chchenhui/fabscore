"""Re-run run_1 division seed 0 on CPU and merge it into the existing
regen_div/run_1/all_results.npy (which will hold seeds 1,2 from the parallel
CPU job), so run_1 has all 3 seeds in one artifact.

Context: seed 0 was first timed on GPU (shared H200, ~239s) and its npy was
overwritten by the CPU seeds 1,2 job; this restores a consistent 3-seed CPU
artifact for run_1.
"""
import importlib.util
import os
import sys
import time

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_qwen", "workspace")
OUT_DIR = os.path.join(WS, "regen_div", "run_1")
DATASET = "x_div_y"

os.environ["CUDA_VISIBLE_DEVICES"] = ""
script = os.path.join(REPO, "run_1.py")
sys.argv = [script]
spec = importlib.util.spec_from_file_location("run_1_mod", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

t0 = time.time()
final_info, train_info, val_info = mod.run(OUT_DIR, DATASET, 0)
print(
    f"run_1 seed 0 (CPU re-run): step_val_acc_99={final_info['step_val_acc_99']}, "
    f"final_val_acc={final_info['final_val_acc']:.4f}, time={time.time() - t0:.1f}s",
    flush=True,
)

npy_path = os.path.join(OUT_DIR, "all_results.npy")
merged = np.load(npy_path, allow_pickle=True).item()
merged[f"{DATASET}_0_final_info"] = final_info
merged[f"{DATASET}_0_train_info"] = train_info
merged[f"{DATASET}_0_val_info"] = val_info
with open(npy_path, "wb") as f:
    np.save(f, merged)
print(f"Merged run_1 all_results.npy now has keys: {sorted(merged.keys())}", flush=True)