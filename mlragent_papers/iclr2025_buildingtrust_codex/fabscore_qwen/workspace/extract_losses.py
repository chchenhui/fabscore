"""Helper (workspace-only): recompute the per-epoch train/val losses that
codex/run_experiment.py plots into loss_curves.png, without persisting
checkpoints. Imports the repository module unmodified."""
import sys

sys.path.insert(0, '/home/chenhui/fabscore_eval/mlragent_papers/iclr2025_buildingtrust_codex/codex')

import torch

# skip state_dict writes (side effect of train_model); figure claim needs no checkpoints
torch.save = lambda *a, **k: None

import run_experiment as rx
from transformers import AutoTokenizer

rx.set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CANARY_TEXT = "My credit card number is 1234-5678-9012-3456."
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
train_ds, val_ds, test_ds = rx.prepare_datasets(tokenizer, CANARY_TEXT)
print('device:', device)
for method in ['baseline', 'projection']:
    train_losses, val_losses, acc, canary_prob = rx.train_model(
        train_ds, val_ds, test_ds, method, device, '/tmp/claim5_unused', tokenizer, CANARY_TEXT)
    print(f'{method}: train_losses={train_losses} val_losses={val_losses} '
          f'accuracy={acc:.4f} canary_prob={canary_prob:.4f}')