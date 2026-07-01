"""
Quick, dependency-light sanity check for the data pipeline (no torch needed).

Run:  python src/sanity_check.py --data_dir data/Format2/atis
Verifies that every split loads, token/label lengths match, every tag is covered
by slot_label.txt, and prints basic statistics used in the report.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as data_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Format2/atis")
    ap.add_argument("--fmt", default="format2", choices=["format2", "format1"])
    args = ap.parse_args()

    ds = data_mod.load_dataset(args.data_dir, fmt=args.fmt)
    label2id, _ = data_mod.build_label_maps(ds["labels"])

    print(f"labels in vocab           : {len(ds['labels'])}")
    for split in ["train", "dev", "test"]:
        ex = ds[split]
        lengths = [len(t) for t, _ in ex]
        print(f"{split:5s}: {len(ex):5d} sentences | "
              f"max len {max(lengths)} | avg len {sum(lengths)/len(lengths):.2f}")
        # coverage + alignment
        for toks, tags in ex:
            assert len(toks) == len(tags)
            for t in tags:
                assert t in label2id, f"tag {t} missing from vocab"

    print("all token/label lengths match and all tags are covered: OK")

    # tags appearing only in test (interesting for the report)
    tr = set(t for _, tags in ds["train"] for t in tags)
    te = set(t for _, tags in ds["test"] for t in tags)
    only_test = sorted(te - tr)
    print(f"tags present in test but not train ({len(only_test)}): {only_test}")

    print("\nintent distribution (test):")
    for lab, c in Counter(ds["test_intents"]).most_common():
        print(f"  {lab:16s} {c}")


if __name__ == "__main__":
    main()
