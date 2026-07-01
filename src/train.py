"""
Train the BERT + (MLP|Bi-LSTM) + CRF sequence labeler on ATIS.

Example
-------
    python src/train.py --head bilstm --hidden_dim 256 --num_head_layers 1 \
        --epochs 15 --batch_size 32 --lr 3e-5 \
        --data_dir data/Format2/atis --output_dir outputs/bilstm_h256_l1

Outputs written to --output_dir:
    loss_curve.png        train vs. validation loss per epoch
    history.json          per-epoch losses + val metrics
    test_metrics.json     final seqeval report on the test split
    best_model.pt         best checkpoint (by validation micro-F1)
    label_map.json        id<->label mapping used
    args.json             the exact run configuration
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as data_mod
import utils
from model import BertSeqLabeler, count_trainable
from evaluate import predict, compute_metrics, print_metrics


def build_loaders(args, tokenizer, label2id):
    import torch  # noqa: F401
    from torch.utils.data import DataLoader

    ds = data_mod.load_dataset(args.data_dir, fmt=args.fmt)
    collate = data_mod.make_collate_fn(tokenizer.pad_token_id)

    def make(split_examples, shuffle):
        dset = data_mod.SlotFillingDataset(split_examples, tokenizer, label2id, args.max_len)
        return DataLoader(dset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)

    return (
        make(ds["train"], True),
        make(ds["dev"], False),
        make(ds["test"], False),
        ds["labels"],
    )


def run_epoch(model, loader, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total, n = 0.0, 0
    import torch
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            word_first_pos = batch["word_first_pos"].to(device)
            word_mask = batch["word_mask"].to(device)
            labels = batch["labels"].to(device)

            loss = model(input_ids, attention_mask, word_first_pos, word_mask, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0)
                optimizer.step()
            total += loss.item() * input_ids.size(0)
            n += input_ids.size(0)
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Format2/atis")
    ap.add_argument("--fmt", default="format2", choices=["format2", "format1"])
    ap.add_argument("--bert_model", default="bert-base-uncased")
    ap.add_argument("--head", default="bilstm", choices=["mlp", "bilstm"])
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_head_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--num_frozen_layers", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="outputs/run")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    utils.set_seed(args.seed)
    device = utils.get_device()
    os.makedirs(args.output_dir, exist_ok=True)
    utils.save_json(vars(args), os.path.join(args.output_dir, "args.json"))

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model, use_fast=True)
    labels = data_mod.read_slot_labels(os.path.join(args.data_dir, "slot_label.txt"))
    label2id, id2label = data_mod.build_label_maps(labels)
    utils.save_json({"label2id": label2id, "id2label": {int(k): v for k, v in id2label.items()}},
                    os.path.join(args.output_dir, "label_map.json"))

    train_loader, dev_loader, test_loader, _ = build_loaders(args, tokenizer, label2id)

    model = BertSeqLabeler(
        bert_name=args.bert_model, num_tags=len(labels), head_type=args.head,
        hidden_dim=args.hidden_dim, num_head_layers=args.num_head_layers,
        dropout=args.dropout, num_frozen_layers=args.num_frozen_layers,
    ).to(device)
    trn, tot = count_trainable(model)
    print(f"Trainable params: {trn:,} / {tot:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    history = {"train_loss": [], "val_loss": [], "val_micro_f1": [], "val_macro_f1": []}
    best_f1, best_state = -1.0, None

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, train=True)
        vl = run_epoch(model, dev_loader, optimizer, device, train=False)
        y_true, y_pred = predict(model, dev_loader, id2label, device)
        m = compute_metrics(y_true, y_pred)

        history["train_loss"].append(tr)
        history["val_loss"].append(vl)
        history["val_micro_f1"].append(m["micro_f1"])
        history["val_macro_f1"].append(m["macro_f1"])
        print(f"epoch {epoch:02d} | train {tr:.4f} | val {vl:.4f} "
              f"| val micro-F1 {m['micro_f1']:.4f} | val macro-F1 {m['macro_f1']:.4f}")

        if m["micro_f1"] > best_f1:
            best_f1 = m["micro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Save best model + curves + history
    if best_state is not None:
        torch.save(best_state, os.path.join(args.output_dir, "best_model.pt"))
        model.load_state_dict(best_state)
    utils.plot_loss_curves(
        history["train_loss"], history["val_loss"],
        os.path.join(args.output_dir, "loss_curve.png"),
        title=f"{args.head} (h={args.hidden_dim}, L={args.num_head_layers})",
    )
    utils.save_json(history, os.path.join(args.output_dir, "history.json"))

    # Final test evaluation
    y_true, y_pred = predict(model, test_loader, id2label, device)
    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics, header=f"TEST ({args.head})")
    utils.save_json(
        {k: v for k, v in metrics.items() if k != "report_dict"} | {"report_dict": metrics["report_dict"]},
        os.path.join(args.output_dir, "test_metrics.json"),
    )


if __name__ == "__main__":
    main()
