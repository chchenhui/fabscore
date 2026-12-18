"""Claim 18 verification (fabscore_qwen execution session).

Regenerates the missing plotting input run_*/all_results.npy for the
subtraction dataset (x_minus_y) using the repository's own training scripts
run_1.py..run_5.py, restricted to the subtraction dataset (the subject of
Figure 3 / val_acc_x_minus_y.png). Saves per-run all_results.npy + per-seed
final_info JSONs under fabscore_qwen/workspace/regen_sub/run_i/.

The run_0 baseline curve is reconstructed separately by
verify_claim18_baseline.py (run_0's generator script was overwritten in place;
the vanilla no-augmentation form is preserved in AbstractDataset.fetch_example).
Note: run_1.py's ModSubtractDataset has NO fetch_example override, so run_1's
subtraction training is code-identical to the vanilla baseline (like division
in claim 16); its recorded subtraction steps (mean 5160) sit in the late
baseline regime, consistent with that.

Notes:
- Python's `random` module is never seeded in the repo code (only
  torch.manual_seed(1337+offset) is set), so train/val split shuffles and
  example sampling differ across processes; re-runs reproduce the pipeline and
  qualitative grokking structure, not the original exact curves (claim caveat).
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

REPO = "/home/chenhui/fabscore_eval/aiscientist_papers/data_augmentation_grokking"
WS = os.path.join(REPO, "fabscore_qwen", "workspace")

ap = argparse.ArgumentParser()
ap.add_argument("--run", type=int, required=True, help="run script number 1..5")
ap.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
ap.add_argument("--seeds", default="0,1,2")
args = ap.parse_args()

if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

script = os.path.join(REPO, f"run_{args.run}.py")
out_dir = os.path.join(WS, "regen_sub", f"run_{args.run}")
os.makedirs(out_dir, exist_ok=True)

# Import the repo script unmodified. Its module-level argparse uses defaults
# since sys.argv carries no flags; we call run() directly with our out_dir.
sys.argv = [script]
spec = importlib.util.spec_from_file_location(f"run_{args.run}_mod", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

DATASET = "x_minus_y"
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