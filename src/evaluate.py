from __future__ import annotations
import torch 
from typing import List, Tuple, Dict
from seqeval.metrics import (
        classification_report, f1_score, precision_score, recall_score, accuracy_score,
    )

from seqeval.scheme import IOB2

def predict(model, loader, id2label: Dict[int, str], device,
            desc: str = "eval") -> Tuple[List[List[str]], List[List[str]]]:
    """Run the model over a loader and return (y_true, y_pred) as label strings."""
    from tqdm import tqdm
    model.eval()
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        word_first_pos = batch["word_first_pos"].to(device)
        word_mask = batch["word_mask"].to(device)
        labels = batch["labels"]

        pred_ids = model.decode(input_ids, attention_mask, word_first_pos, word_mask)

        lengths = word_mask.sum(dim=1).tolist()
        for i, n in enumerate(lengths):
            true_seq = [id2label[int(labels[i, j])] for j in range(n)]
            pred_seq = [id2label[int(t)] for t in pred_ids[i][:n]]
            y_true.append(true_seq)
            y_pred.append(pred_seq)
    return y_true, y_pred


def per_class_token_accuracy(y_true: List[List[str]],
                             y_pred: List[List[str]]) -> Dict[str, Dict]:
    """Token-level accuracy for each label (per-class ``Accuracy`` the brief asks
    for, alongside seqeval's per-class P/R/F1).

    For every tag ``c`` it reports, among tokens whose *gold* tag is ``c``, the
    fraction predicted as ``c`` — i.e. the diagonal of the row-normalized
    confusion matrix (per-class recall at the token level).  Returns a dict
    ``{tag: {"accuracy": float, "support": int}}`` sorted by tag.
    """
    from collections import defaultdict
    total: Dict[str, int] = defaultdict(int)
    correct: Dict[str, int] = defaultdict(int)
    for ts, ps in zip(y_true, y_pred):
        for t, p in zip(ts, ps):
            total[t] += 1
            if t == p:
                correct[t] += 1
    return {
        c: {"accuracy": correct[c] / total[c], "support": total[c]}
        for c in sorted(total)
    }


def compute_metrics(y_true: List[List[str]], y_pred: List[List[str]]) -> Dict:
    """Return a dict with the seqeval report, plus micro/macro F1 and accuracy."""

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2,
        output_dict=True, zero_division=0,
    )
    return {
        "report_text": report,
        "report_dict": report_dict,
        "accuracy": accuracy_score(y_true, y_pred),
        "per_class_accuracy": per_class_token_accuracy(y_true, y_pred),
        "micro_precision": precision_score(y_true, y_pred, average="micro", mode="strict", scheme=IOB2, zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", mode="strict", scheme=IOB2, zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", mode="strict", scheme=IOB2, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", mode="strict", scheme=IOB2, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", mode="strict", scheme=IOB2, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", mode="strict", scheme=IOB2, zero_division=0),
    }


def print_metrics(metrics: Dict, header: str = ""):
    if header:
        print(f"\n===== {header} =====")
    print(metrics["report_text"])
    print(f"token-level accuracy : {metrics['accuracy']:.4f}")
    print(f"micro  P/R/F1        : {metrics['micro_precision']:.4f} / "
          f"{metrics['micro_recall']:.4f} / {metrics['micro_f1']:.4f}")
    print(f"macro  P/R/F1        : {metrics['macro_precision']:.4f} / "
          f"{metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}")

    pca = metrics.get("per_class_accuracy", {})
    if pca:
        mean_acc = sum(v["accuracy"] for v in pca.values()) / len(pca)
        worst = sorted(pca.items(), key=lambda kv: kv[1]["accuracy"])[:5]
        print(f"per-class token accuracy: {len(pca)} tags | mean {mean_acc:.4f} "
              f"(full table in test_metrics.json)")
        print("  lowest: " + ", ".join(
            f"{tag}={v['accuracy']:.2f}(n={v['support']})" for tag, v in worst))
