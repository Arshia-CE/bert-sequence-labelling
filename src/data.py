"""
Data loading, label vocabulary, and the Projection (tokenization + subword
alignment) layer for the ATIS sequence-labeling task.

The raw readers here are dependency-light (pure Python) so they can be used and
tested without PyTorch/Transformers installed.  The Dataset / collate helpers
that build tensors import torch lazily so the readers stay importable on their
own.

Data formats shipped with the project
--------------------------------------
Format2 (used by default) is the cleanest:
    <split>/seq.in   one whitespace-tokenized sentence per line
    <split>/seq.out  the matching BIO slot labels, one per token, space separated
    <split>/label    the intent of the sentence (one per line)
Format1 is the same corpus in the CoNLL "word,label" style with #BOS/#EOS
markers; a reader is provided for completeness.

Only the English data is used, and no extra normalization (stop-word removal,
lower-casing beyond what the tokenizer does, etc.) is performed, per the brief.
"""

from __future__ import annotations

import os
from typing import List, Tuple, Dict


# --------------------------------------------------------------------------- #
# Label vocabulary                                                            #
# --------------------------------------------------------------------------- #
def read_slot_labels(path: str) -> List[str]:
    """Read the fixed slot-label vocabulary (BIO tags), preserving file order.

    Using the provided ``slot_label.txt`` guarantees that every tag appearing in
    train/dev/test is covered, including a handful of tags that occur only in the
    test split.
    """
    labels: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            tag = line.strip()
            if tag:
                labels.append(tag)
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate labels found in slot label file.")
    return labels


def build_label_maps(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


# --------------------------------------------------------------------------- #
# Raw readers                                                                 #
# --------------------------------------------------------------------------- #
Example = Tuple[List[str], List[str]]  # (tokens, tags)


def read_format2_split(split_dir: str) -> Tuple[List[Example], List[str]]:
    """Read one Format2 split directory.

    Returns (examples, intents) where each example is (tokens, tags).
    """
    seq_in = os.path.join(split_dir, "seq.in")
    seq_out = os.path.join(split_dir, "seq.out")
    label_file = os.path.join(split_dir, "label")

    with open(seq_in, "r", encoding="utf-8") as f:
        sentences = [ln.strip().split() for ln in f if ln.strip() != ""]
    with open(seq_out, "r", encoding="utf-8") as f:
        tag_seqs = [ln.strip().split() for ln in f if ln.strip() != ""]

    intents: List[str] = []
    if os.path.exists(label_file):
        with open(label_file, "r", encoding="utf-8") as f:
            intents = [ln.strip() for ln in f if ln.strip() != ""]

    if len(sentences) != len(tag_seqs):
        raise ValueError(
            f"{split_dir}: #sentences ({len(sentences)}) != #tag lines ({len(tag_seqs)})"
        )

    examples: List[Example] = []
    for i, (toks, tags) in enumerate(zip(sentences, tag_seqs)):
        if len(toks) != len(tags):
            raise ValueError(
                f"{split_dir}: token/label length mismatch on line {i + 1}"
            )
        examples.append((toks, tags))
    return examples, intents


def read_format1(path: str) -> Tuple[List[Example], List[str]]:
    """Read the Format1 CoNLL-style file (comma separated 'word,label').

    #BOS,<intent> starts a sentence, #EOS,<idx> ends it.  Provided for
    completeness; Format2 is used by default.
    """
    examples: List[Example] = []
    intents: List[str] = []
    toks: List[str] = []
    tags: List[str] = []
    cur_intent = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            word, _, label = line.partition(",")
            if word == "#BOS":
                toks, tags, cur_intent = [], [], label
            elif word == "#EOS":
                if toks:
                    examples.append((toks, tags))
                    intents.append(cur_intent if cur_intent is not None else "")
            else:
                toks.append(word)
                tags.append(label)
    return examples, intents


def load_dataset(data_dir: str, fmt: str = "format2"):
    """Convenience loader returning train/dev/test examples, intents and labels.

    Parameters
    ----------
    data_dir : path to the ``atis`` folder of the chosen format
               (e.g. ``.../Format2/atis``).
    fmt      : "format2" (default) or "format1".
    """
    if fmt == "format2":
        train = read_format2_split(os.path.join(data_dir, "train"))
        dev = read_format2_split(os.path.join(data_dir, "dev"))
        test = read_format2_split(os.path.join(data_dir, "test"))
    elif fmt == "format1":
        train = read_format1(os.path.join(data_dir, "train.txt"))
        dev = read_format1(os.path.join(data_dir, "dev.txt"))
        test = read_format1(os.path.join(data_dir, "test.txt"))
    else:
        raise ValueError(f"Unknown format: {fmt}")

    labels = read_slot_labels(os.path.join(data_dir, "slot_label.txt"))
    return {
        "train": train[0], "train_intents": train[1],
        "dev": dev[0], "dev_intents": dev[1],
        "test": test[0], "test_intents": test[1],
        "labels": labels,
    }


# --------------------------------------------------------------------------- #
# Projection layer: WordPiece tokenization + word->subword alignment          #
# --------------------------------------------------------------------------- #
def align_example(tokenizer, tokens: List[str], tags: List[str],
                  label2id: Dict[str, int], max_len: int):
    """Tokenize one already-word-split sentence and align labels to words.

    Strategy: run BERT's sub-word tokenizer, then keep the *first* sub-word of
    each original word as that word's representative position.  The model gathers
    those positions so the CRF operates over a clean word-level sequence whose
    length matches the gold BIO labels exactly.  This avoids the ambiguity of
    scattering a single word label across several sub-words.

    Returns a dict of python lists (no torch), so it stays testable:
        input_ids, attention_mask : sub-word level
        word_first_pos            : index (into the sub-word sequence) of the
                                    first sub-word of each word
        word_labels               : label id per word
    """
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_len,
    )
    word_ids = enc.word_ids()

    word_first_pos: List[int] = []
    word_labels: List[int] = []
    seen = set()
    for pos, wid in enumerate(word_ids):
        if wid is None:            # special tokens ([CLS], [SEP], padding)
            continue
        if wid not in seen:        # first sub-word of this word
            seen.add(wid)
            word_first_pos.append(pos)
            word_labels.append(label2id[tags[wid]])

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "word_first_pos": word_first_pos,
        "word_labels": word_labels,
    }


class SlotFillingDataset:
    """A torch ``Dataset`` of aligned examples.  torch is imported lazily."""

    def __init__(self, examples: List[Example], tokenizer,
                 label2id: Dict[str, int], max_len: int = 128):
        from torch.utils.data import Dataset  # noqa: F401  (lazy import guard)
        self.examples = examples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens, tags = self.examples[idx]
        return align_example(self.tokenizer, tokens, tags,
                             self.label2id, self.max_len)


def make_collate_fn(pad_token_id: int):
    """Build a collate_fn that pads a batch of aligned examples into tensors."""
    import torch

    def collate(batch):
        max_sub = max(len(b["input_ids"]) for b in batch)
        max_word = max(len(b["word_labels"]) for b in batch)

        input_ids, attn, first_pos, labels, word_mask = [], [], [], [], []
        for b in batch:
            n_sub = len(b["input_ids"])
            n_word = len(b["word_labels"])
            pad_sub = max_sub - n_sub
            pad_word = max_word - n_word

            input_ids.append(b["input_ids"] + [pad_token_id] * pad_sub)
            attn.append(b["attention_mask"] + [0] * pad_sub)
            # padded word positions point at index 0 (a real sub-word); the CRF
            # mask makes their contribution irrelevant.
            first_pos.append(b["word_first_pos"] + [0] * pad_word)
            labels.append(b["word_labels"] + [0] * pad_word)
            word_mask.append([1] * n_word + [0] * pad_word)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "word_first_pos": torch.tensor(first_pos, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "word_mask": torch.tensor(word_mask, dtype=torch.long),
        }

    return collate
