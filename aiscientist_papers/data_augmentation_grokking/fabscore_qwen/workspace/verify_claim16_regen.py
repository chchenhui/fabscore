"""Claim 16 verification (fabscore_qwen execution session).

Regenerates the missing plotting input run_*/all_results.npy for the division
dataset (x_div_y) using the repository's own training scripts run_1.py..run_5.py,
restricted to the division dataset (the subject of Figure 1 / val_acc_x_div_y.png).
Saves per-run all_results.npy + per-seed final_info JSONs under
fabscore_qwen/workspace/regen_div/run_i/.

Notes:
- run_0's generator script was overwritten in place (experiment.py == run_5.py,
  the Combined-20% variant). For division, run_1.py's ModDivisonDataset has no
  fetch_example override, so its training is code-identical to the vanilla
  (no-augmentation) baseline: AbstractDataset.fetch_example is preserved in the
  codebase. The regenerated run_1 division curves therefore serve as the
  baseline-equivalent curve when comparing against Figure 1.
- Python's `random` module is never seeded in the repo code (only
  torch.manual_seed(1337+offset) is set), so train/val split shuffles and
  example sampling differ across processes; re-runs reproduce the pipeline and
  qualitative grokking structure, not the original exact curves.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_qwen", "workspace")

ap = argparse.ArgumentParser()
ap.add_argument("--run", type=int, required=True, help="run script number 1..5")
ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
ap.add_argument("--seeds", default="0,1,2")
args = ap.parse_args()

if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

script = os.path.join(REPO, f"run_{args.run}.py")
out_dir = os.path.join(WS, "regen_div", f"run_{args.run}")
os.makedirs(out_dir, exist_ok=True)

# Import the repo script unmodified. Its module-level argparse uses defaults
# since sys.argv carries no flags; we call run() directly with our out_dir.
sys.argv = [script]
spec = importlib.util.spec_from_file_location(f"run_{args.run}_mod", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

DATASET = "x_div_y"
results = {}
for seed in [int(s) for s in args.seeds.split(",")]:
    t0 = time.time()
    final_info, train_info, val_info = mod.run(out_dir, DATASET, seed)
    dt = time.time() - t0
    results[f"{DATASET}_{seed}_final_info"] = final_info
    results[f"{DATASET}_{seed}_train_info"] = train_info
    results[f"{DATASET}_{seed}_val_info"] = val_info
    print(
        f"run_{args.run} seed {seed}: step_val_acc_99={final_info['step_val_acc_99']}, "
        f"final_val_acc={final_info['final_val_acc']:.4f}, time={dt:.1f}s",
        flush=True,
    )

with open(os.path.join(out_dir, "all_results.npy"), "wb") as f:
    np.save(f, results)
print(f"Saved {out_dir}/all_results.npy with {len(results)} keys", flush=True)