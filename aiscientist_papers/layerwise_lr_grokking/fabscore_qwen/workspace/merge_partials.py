"""Merge per-dataset partials into final_info.json + all_results.npy per run dir.

Reproduces the exact structure the repo training scripts produce:
- all_results.npy: dict with keys inserted dataset-major, seed-minor, and within
  each seed {final_info, train_info, val_info}.
- final_info.json: {dataset: {"means", "stderrs", "final_info_dict"}} in the
  repo's dataset order.
"""
import json
import os
import sys

import numpy as np

DATASETS = ["x_div_y", "x_minus_y", "x_plus_y", "permutation"]


def merge_run(run_dir):
    all_results = {}
    final_infos = {}
    for ds in DATASETS:
        part_path = os.path.join(run_dir, f"all_results_partial_{ds}.npy")
        info_path = os.path.join(run_dir, f"partial_{ds}_info.json")
        if not (os.path.exists(part_path) and os.path.exists(info_path)):
            print(f"MISSING partial for {ds} in {run_dir}")
            return False
        part = np.load(part_path, allow_pickle=True).item()
        # reorder keys to match repo insertion order: seed-major within dataset
        for seed in range(3):
            for suffix in ["final_info", "train_info", "val_info"]:
                key = f"{ds}_{seed}_{suffix}"
                all_results[key] = part[key]
        with open(info_path) as f:
            final_infos[ds] = json.load(f)[ds]
    out_npy = os.path.join(run_dir, "all_results.npy")
    with open(out_npy, "wb") as f:
        np.save(f, all_results)
    out_json = os.path.join(run_dir, "final_info.json")
    with open(out_json, "w") as f:
        json.dump(final_infos, f)
    print(f"MERGED {run_dir}: {len(all_results)} result keys -> {out_npy}, {out_json}")
    return True


if __name__ == "__main__":
    ok = True
    for run_dir in sys.argv[1:]:
        ok = merge_run(run_dir) and ok
    sys.exit(0 if ok else 1)