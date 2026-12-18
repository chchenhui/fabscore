"""Run one dataset x 3 seeds of a repo training script, writing partial artifacts.

This mirrors the main loop of experiment.py / run_3.py but restricted to a single
dataset so that several datasets can be trained in parallel processes. Per-seed
final_info_{dataset}_{seed}.json files are written by the repo's own run() code;
this driver additionally writes:
  - partial_{dataset}_info.json   (aggregated means/stderrs for this dataset)
  - all_results_partial_{dataset}.npy  (dict of this dataset's 3 seeds' train/val logs)
A merge step later combines the 4 partials into final_info.json + all_results.npy
in the exact format the repo scripts produce.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--train_script", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--out_dir", required=True)
a = p.parse_args()

# Feed the training script's own module-level argparse so it parses cleanly on import.
sys.argv = [a.train_script, "--out_dir", a.out_dir]
spec = importlib.util.spec_from_file_location("trainmod", a.train_script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

all_results = {}
final_info_list = []
for seed_offset in range(3):
    print(f"Running {a.dataset} with seed offset {seed_offset}", flush=True)
    final_info, train_info, val_info = mod.run(a.out_dir, a.dataset, seed_offset)
    all_results[f"{a.dataset}_{seed_offset}_final_info"] = final_info
    all_results[f"{a.dataset}_{seed_offset}_train_info"] = train_info
    all_results[f"{a.dataset}_{seed_offset}_val_info"] = val_info
    final_info_list.append(final_info)
    print(f"DONE {a.dataset} seed {seed_offset}: {final_info}", flush=True)

os.makedirs(a.out_dir, exist_ok=True)
final_info_dict = {k: [d[k] for d in final_info_list] for k in final_info_list[0].keys()}
means = {f"{k}_mean": np.mean(v) for k, v in final_info_dict.items()}
stderrs = {f"{k}_stderr": np.std(v) / len(v) for k, v in final_info_dict.items()}
partial = {
    a.dataset: {
        "means": {k: float(v) for k, v in means.items()},
        "stderrs": {k: float(v) for k, v in stderrs.items()},
        "final_info_dict": final_info_dict,
    }
}
with open(os.path.join(a.out_dir, f"partial_{a.dataset}_info.json"), "w") as f:
    json.dump(partial, f)
with open(os.path.join(a.out_dir, f"all_results_partial_{a.dataset}.npy"), "wb") as f:
    np.save(f, all_results)
print(f"PARTIAL COMPLETE {a.dataset}", flush=True)