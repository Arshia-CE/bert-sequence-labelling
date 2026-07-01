"""
Evaluation utilities for the slot-filling task.

Prediction converts CRF-decoded ids back to BIO strings, and metrics are
computed with ``seqeval`` (entity-level, strict IOB2), which is the standard
for sequence-labeling evaluation.  Per-class Precision/Recall/F1 plus micro and
macro averages are reported, and token-level Accuracy is added separately
because seqeval's report is entity-level only.
"""

from __future__ import annotations

from typing import List, Tuple, Dict


def predict(model, loader, id2label: Dict[int, str], device) -> Tuple[List[List[str]], List[List[str]]]:
    """Run the model over a loader and return (y_true, y_pred) as label strings."""
    import torch  # noqa: F401
    model.eval()
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    for batch in loader:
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


def compute_metrics(y_true: List[List[str]], y_pred: List[List[str]]) -> Dict:
    """Return a dict with the seqeval report, plus micro/macro F1 and accuracy."""
    from seqeval.metrics import (
        classification_report, f1_score, precision_score, recall_score, accuracy_score,
    )
    from seqeval.scheme import IOB2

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
