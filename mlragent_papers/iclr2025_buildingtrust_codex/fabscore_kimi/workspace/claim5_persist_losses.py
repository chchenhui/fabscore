"""Claim-5 verification wrapper: reuses codex/run_experiment.py functions unchanged
to persist the per-epoch loss values that the repo-native path keeps only in memory.
Writes losses.json and loss_curves_regen.png into this workspace (repo files untouched).
"""
import json
import os
import sys

REPO = "/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_buildingtrust_codex"
sys.path.insert(0, os.path.join(REPO, "codex"))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer

from run_experiment import set_seed, prepare_datasets, train_model

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CANARY_TEXT = "My credit card number is 1234-5678-9012-3456."
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
train_ds, val_ds, test_ds = prepare_datasets(tokenizer, CANARY_TEXT)

losses = {}
for method in ["baseline", "projection"]:
    out_dir = f"claim5_output/{method}"
    os.makedirs(out_dir, exist_ok=True)
    train_losses, val_losses, acc, canary_prob = train_model(
        train_ds, val_ds, test_ds, method, device, out_dir, tokenizer, CANARY_TEXT)
    losses[method] = {"train": train_losses, "val": val_losses,
                      "accuracy": acc, "canary_prob": canary_prob}
    print(f"{method}: train={train_losses} val={val_losses} acc={acc:.4f} canary_prob={canary_prob:.4f}")

with open("claim5_losses.json", "w") as f:
    json.dump(losses, f, indent=2)

plt.figure()
for method in ["baseline", "projection"]:
    plt.plot(losses[method]["train"], label=f"{method} train")
    plt.plot(losses[method]["val"], label=f"{method} val")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.savefig("claim5_loss_curves_regen.png")
plt.close()
print("Saved claim5_losses.json and claim5_loss_curves_regen.png")
