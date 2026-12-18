"""Structural verification of regenerated all_results.pkl sample arrays.

For each run dir and dataset: check images array shape, dataset-specific
geometric signatures (circle radius ring, line vertical strip, moons crescents,
dino extent), nearest-neighbor distance from generated samples to the true
dataset manifold (vs a uniform-random control), and report final_info.json
metrics for order-of-magnitude comparison with the original runs.
"""
import json
import os
import os.path as osp
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/chenhui/fabscore_eval/aiscientist_papers/grid_based_noise_adaptation")
os.chdir("/home/chenhui/fabscore_eval/aiscientist_papers/grid_based_noise_adaptation")
import datasets  # noqa: E402

FRESH = "fabscore_qwen/workspace/claim_17_fresh"
RUNS = ["run_0", "run_1", "run_2", "run_3", "run_4", "run_5"]


def nn_distances(query, ref, chunk=2000):
    """Mean over query points of distance to nearest ref point (torch, chunked)."""
    q = torch.from_numpy(query).cuda() if torch.cuda.is_available() else torch.from_numpy(query)
    r = torch.from_numpy(ref).cuda() if torch.cuda.is_available() else torch.from_numpy(ref)
    out = []
    for i in range(0, len(q), chunk):
        d = torch.cdist(q[i:i + chunk], r)
        out.append(d.min(dim=1).values.cpu().numpy())
    return np.concatenate(out)


rng = np.random.default_rng(0)
for run in RUNS:
    pkl_path = osp.join(FRESH, run, "all_results.pkl")
    fi_path = osp.join(FRESH, run, "final_info.json")
    if not osp.exists(pkl_path):
        print(f"\n##### {run}: all_results.pkl MISSING")
        continue
    with open(pkl_path, "rb") as f:
        all_results = pickle.load(f)
    fi = json.load(open(fi_path))
    print(f"\n##### {run}")
    for ds in ["circle", "dino", "line", "moons"]:
        imgs = all_results[ds]["images"]
        losses = np.array(all_results[ds]["train_losses"])
        real = datasets.get_dataset(ds, n=100000).tensors[0].numpy()
        sub = real[rng.choice(len(real), 20000, replace=False)]
        d_gen = nn_distances(imgs[:5000], sub)
        bbox_lo = sub.min(axis=0)
        bbox_hi = sub.max(axis=0)
        ctrl = rng.uniform(bbox_lo, bbox_hi, size=(5000, 2)).astype(np.float32)
        d_ctrl = nn_distances(ctrl, sub)
        mean_nn_gen, mean_nn_ctrl = d_gen.mean(), d_ctrl.mean()
        m = fi[ds]["means"]
        extra = ""
        if ds == "circle":
            r = np.sqrt(imgs[:, 0] ** 2 + imgs[:, 1] ** 2)
            extra = f"radius median={np.median(r):.3f} frac|r-3|<0.5={np.mean(np.abs(r-3)<0.5):.3f}"
        elif ds == "line":
            extra = f"std_x={imgs[:,0].std():.3f} std_y={imgs[:,1].std():.3f}"
        elif ds == "moons":
            extra = f"y range=[{imgs[:,1].min():.2f},{imgs[:,1].max():.2f}]"
        elif ds == "dino":
            extra = (f"x range=[{imgs[:,0].min():.2f},{imgs[:,0].max():.2f}] "
                     f"y range=[{imgs[:,1].min():.2f},{imgs[:,1].max():.2f}]")
        print(f"  {ds}: images shape={imgs.shape} losses n={len(losses)} "
              f"last_loss={losses[-100:].mean():.4f} | {extra}")
        print(f"      NN-to-manifold: gen={mean_nn_gen:.4f} ctrl_uniform={mean_nn_ctrl:.4f} "
              f"ratio={mean_nn_gen/mean_nn_ctrl:.3f}")
        print(f"      final_info: eval_loss={m['eval_loss']:.4f} kl={m['kl_divergence']:.4f} "
              f"train_t={m['training_time']:.1f}s infer_t={m['inference_time']:.3f}s")