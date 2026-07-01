"""Small shared helpers: reproducibility, device selection, plotting, JSON IO."""

from __future__ import annotations

import json
import os
import random


def set_seed(seed: int = 42):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_serializable(o):
    """Fallback for json.dump: convert numpy / torch scalars and arrays."""
    if hasattr(o, "item"):          # numpy / torch scalar
        try:
            return o.item()
        except (ValueError, TypeError):
            pass
    if hasattr(o, "tolist"):        # numpy / torch array
        return o.tolist()
    return str(o)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_serializable)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_loss_curves(train_losses, val_losses, out_path: str, title: str = ""):
    """Plot train vs. validation loss against epochs (saved separately as asked)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_losses, marker="o", label="Train loss")
    plt.plot(epochs, val_losses, marker="s", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("CRF negative log-likelihood")
    plt.title(title or "Training / Validation loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_f1_bars(labels, values, out_path: str, title: str = "F1 comparison"):
    """Bar chart comparing F1 across methods (used in Part 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels, values, color=["#4c72b0", "#dd8452", "#55a868"][: len(labels)])
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                 ha="center", va="bottom")
    plt.ylim(0, 1.0)
    plt.ylabel("micro-F1 (seqeval)")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
