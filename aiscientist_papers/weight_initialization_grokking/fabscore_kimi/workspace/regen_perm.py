"""Regenerate all_results.npy for the permutation task only, for one init variant.

Usage: python regen_perm.py <module_name> <out_dir>
  module_name: one of experiment, run_1, run_2, run_3, run_4
The repo scripts train 4 datasets x 3 seeds; for claim 24 (Figure 4) we only
need permutation (3 seeds), so this driver reuses the repo's run() unchanged.
"""
import importlib
import json
import os
import sys

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/weight_initialization_grokking"
sys.path.insert(0, REPO)

module_name, out_dir = sys.argv[1], sys.argv[2]
# repo modules run argparse at import time; give them a clean argv
sys.argv = [module_name]
mod = importlib.import_module(module_name)

dataset = "permutation"
all_results = {}
final_info_list = []
for seed_offset in range(3):
    print(f"Running {dataset} with seed offset {seed_offset}", flush=True)
    final_info, train_info, val_info = mod.run(out_dir, dataset, seed_offset)
    all_results[f"{dataset}_{seed_offset}_final_info"] = final_info
    all_results[f"{dataset}_{seed_offset}_train_info"] = train_info
    all_results[f"{dataset}_{seed_offset}_val_info"] = val_info
    final_info_list.append(final_info)

final_info_dict = {k: [d[k] for d in final_info_list] for k in final_info_list[0].keys()}
means = {f"{k}_mean": float(np.mean(v)) for k, v in final_info_dict.items()}
final_infos = {dataset: {"means": means, "final_info_dict": final_info_dict}}

os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "final_info.json"), "w") as f:
    json.dump(final_infos, f, indent=2)
with open(os.path.join(out_dir, "all_results.npy"), "wb") as f:
    np.save(f, all_results)
print("SAVED", out_dir, means, flush=True)
