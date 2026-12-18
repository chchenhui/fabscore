"""Claim 18 verification: reconstruct the no-augmentation baseline (run_0)
for the subtraction dataset (x_minus_y).

Context: run_0's generator script was overwritten in place (experiment.py is
now byte-identical to run_5.py, the Combined-20% variant), so the Baseline
curve of Figure 3 has no direct generator left. The vanilla
no-augmentation form is preserved in the repo itself: run_1.py's
AbstractDataset.fetch_example is the unmodified example generator, and
run_1.py's ModSubtractDataset has NO fetch_example override, i.e. its
subtraction training already uses exactly that vanilla form (this is why the
recorded run_1 subtraction steps, mean 5160, sit in the same late-grokking
regime as recorded run_0, mean 4720). This script imports run_1.py unmodified
and patches operation_mod_p_data so that x_minus_y uses a ModSubtractDataset
subclass whose fetch_example is verbatim the vanilla
AbstractDataset.fetch_example, reconstructing the baseline experiment with
every other hyperparameter (p=97, frac_train=0.5, batch 512, AdamW lr=1e-3,
warmup 50, 7500 updates, 3 seeds) identical to the repo code.

The recorded run_0/final_info.json (step_val_acc_99 mean 4720, per-seed
[4910, 4350, 4900]) provides the original-run anchor for comparison.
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
ap.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
ap.add_argument("--seeds", default="0,1,2")
args = ap.parse_args()

if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

script = os.path.join(REPO, "run_1.py")
out_dir = os.path.join(WS, "regen_sub", "run_0")
os.makedirs(out_dir, exist_ok=True)

sys.argv = [script]
spec = importlib.util.spec_from_file_location("run_1_mod", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class VanillaSubtractDataset(mod.ModSubtractDataset):
    """ModSubtractDataset with fetch_example verbatim from
    AbstractDataset.fetch_example in run_1.py (vanilla form, no augmentation).
    Note: run_1's ModSubtractDataset already inherits this vanilla form; the
    explicit override here only documents that equivalence defensively."""

    def fetch_example(self, idx):
        a = self.ordered_group_elements1[idx // len(self.group_elements2)]
        b = self.ordered_group_elements2[idx % len(self.group_elements2)]
        c = self.fetch_output(a, b)
        equation = self.form_equation(a, b, c)
        return self.encode(equation[:-1]), (self.vocab2idx[c] - 2), equation


_orig_operation_mod_p_data = mod.operation_mod_p_data


def _patched(operation, p, frac_train):
    if operation == "x_minus_y":
        return VanillaSubtractDataset(p=p, frac_train=frac_train)
    return _orig_operation_mod_p_data(operation, p, frac_train)


mod.operation_mod_p_data = _patched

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
        f"run_0(baseline-recon) seed {seed}: step_val_acc_99={final_info['step_val_acc_99']}, "
        f"final_val_acc={final_info['final_val_acc']:.4f}, time={dt:.1f}s",
        flush=True,
    )

with open(os.path.join(out_dir, "all_results.npy"), "wb") as f:
    np.save(f, results)
print(f"Saved {out_dir}/all_results.npy with {len(results)} keys", flush=True)