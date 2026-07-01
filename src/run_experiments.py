"""
Run a grid of Neural-Network head configurations and collect a comparison
table, as required ("try to find optimal hyper-parameters ... report the
comparisons in a table").

For every config it trains a fresh model (via train.py's building blocks),
records validation and test micro/macro-F1, and writes:

    outputs/experiments/results.csv
    outputs/experiments/results.md
    outputs/experiments/<config_name>/...   (per-run curves + metrics)

Edit ``GRID`` to widen/narrow the search.  Keep epochs modest for the grid,
then re-run train.py with the winning config for more epochs.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as data_mod
import utils
from model import BertSeqLabeler
from evaluate import predict, compute_metrics
from train import run_epoch, build_loaders


# (head, hidden_dim, num_head_layers, dropout)
GRID = [
    ("mlp",    256, 1, 0.1),
    ("mlp",    512, 2, 0.2),
    ("bilstm", 128, 1, 0.1),
    ("bilstm", 256, 1, 0.1),
    ("bilstm", 256, 2, 0.2),
]


def train_one(cfg, base_args, tokenizer, label2id, id2label, labels,
              loaders, device):
    import torch
    head, hidden, nlayers, dropout = cfg
    name = f"{head}_h{hidden}_l{nlayers}_d{dropout}"
    out_dir = os.path.join(base_args.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    utils.set_seed(base_args.seed)
    train_loader, dev_loader, test_loader = loaders

    model = BertSeqLabeler(
        bert_name=base_args.bert_model, num_tags=len(labels), head_type=head,
        hidden_dim=hidden, num_head_layers=nlayers, dropout=dropout,
        num_frozen_layers=base_args.num_frozen_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_args.lr, weight_decay=base_args.weight_decay,
    )

    history = {"train_loss": [], "val_loss": []}
    best_f1, best_state = -1.0, None
    for epoch in range(1, base_args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, train=True)
        vl = run_epoch(model, dev_loader, optimizer, device, train=False)
        y_true, y_pred = predict(model, dev_loader, id2label, device)
        m = compute_metrics(y_true, y_pred)
        history["train_loss"].append(tr)
        history["val_loss"].append(vl)
        print(f"  [{name}] epoch {epoch:02d} val micro-F1 {m['micro_f1']:.4f}")
        if m["micro_f1"] > best_f1:
            best_f1 = m["micro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    utils.plot_loss_curves(history["train_loss"], history["val_loss"],
                           os.path.join(out_dir, "loss_curve.png"), title=name)

    y_true_v, y_pred_v = predict(model, dev_loader, id2label, device)
    mv = compute_metrics(y_true_v, y_pred_v)
    y_true_t, y_pred_t = predict(model, test_loader, id2label, device)
    mt = compute_metrics(y_true_t, y_pred_t)
    utils.save_json({k: v for k, v in mt.items() if k != "report_text"},
                    os.path.join(out_dir, "test_metrics.json"))

    return {
        "config": name, "head": head, "hidden_dim": hidden,
        "num_head_layers": nlayers, "dropout": dropout,
        "val_micro_f1": round(mv["micro_f1"], 4),
        "val_macro_f1": round(mv["macro_f1"], 4),
        "test_micro_f1": round(mt["micro_f1"], 4),
        "test_macro_f1": round(mt["macro_f1"], 4),
        "test_accuracy": round(mt["accuracy"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Format2/atis")
    ap.add_argument("--fmt", default="format2", choices=["format2", "format1"])
    ap.add_argument("--bert_model", default="bert-base-uncased")
    ap.add_argument("--num_frozen_layers", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="outputs/experiments")
    args = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer

    device = utils.get_device()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model, use_fast=True)
    labels = data_mod.read_slot_labels(os.path.join(args.data_dir, "slot_label.txt"))
    label2id, id2label = data_mod.build_label_maps(labels)

    train_loader, dev_loader, test_loader, _ = build_loaders(args, tokenizer, label2id)
    loaders = (train_loader, dev_loader, test_loader)

    rows = []
    for cfg in GRID:
        print(f"\n=== training config {cfg} ===")
        rows.append(train_one(cfg, args, tokenizer, label2id, id2label, labels, loaders, device))

    df = pd.DataFrame(rows).sort_values("val_micro_f1", ascending=False)
    df.to_csv(os.path.join(args.output_dir, "results.csv"), index=False)
    with open(os.path.join(args.output_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))
    print("\n===== HYPERPARAMETER COMPARISON =====")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
