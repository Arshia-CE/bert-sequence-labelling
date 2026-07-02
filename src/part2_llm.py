from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as data_mod
import utils
import torch
from transformers import AutoTokenizer
from model import BertSeqLabeler
from evaluate import compute_metrics


import time

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError

# 1. Stratified sampling                                                      
def stratified_sample(examples: List, intents: List[str], n: int, seed: int = 42):
    """Proportional stratified sample of ``n`` items over intent strata.

    Robust to singleton classes (unlike a plain train/test split): it allocates
    counts proportional to each stratum's frequency, repairs rounding so the
    total is exactly ``n``, then samples without replacement inside each stratum.
    Returns the list of selected indices.
    """

    rng = np.random.default_rng(seed)

    by_stratum: Dict[str, List[int]] = defaultdict(list)
    for i, lab in enumerate(intents):
        by_stratum[lab].append(i)

    total = len(intents)
    # initial proportional allocation (at least the floor)
    alloc = {s: int(len(idx) / total * n) for s, idx in by_stratum.items()}
    # distribute the remaining slots to the largest strata by fractional part
    assigned = sum(alloc.values())
    remainder = n - assigned
    frac = sorted(
        by_stratum.keys(),
        key=lambda s: (len(by_stratum[s]) / total * n) - alloc[s],
        reverse=True,
    )
    k = 0
    while remainder > 0 and frac:
        s = frac[k % len(frac)]
        if alloc[s] < len(by_stratum[s]):
            alloc[s] += 1
            remainder -= 1
        k += 1
        if k > 10000:
            break

    selected: List[int] = []
    for s, count in alloc.items():
        if count <= 0:
            continue
        idxs = by_stratum[s]
        chosen = rng.choice(idxs, size=min(count, len(idxs)), replace=False)
        selected.extend(int(x) for x in chosen)

    # top-up if rounding left us short
    if len(selected) < n:
        remaining = [i for i in range(total) if i not in set(selected)]
        extra = rng.choice(remaining, size=n - len(selected), replace=False)
        selected.extend(int(x) for x in extra)
    return sorted(selected[:n])


def rare_slot_sample(examples: List, n: int, seed: int = 42) -> List[int]:
    """Select ``n`` sentences maximizing *rare slot-type* coverage.

    Each sentence's stratum is the **rarest slot tag it contains** (by global frequency over ``examples``); sentences
    with no slot form an ``__O_only__`` stratum.  Strata are visited rarest-first
    in round-robin passes, taking one (seeded-random) sentence each pass, so the
    ``n`` picks spread across as many distinct — especially rare — slot types as
    possible.  Returns the selected indices.
    """
    rng = np.random.default_rng(seed)
    freq = Counter(t for _, tags in examples for t in tags if t != "O")

    by_stratum: Dict[str, List[int]] = defaultdict(list)
    for i, (_, tags) in enumerate(examples):
        present = [t for t in tags if t != "O"]
        key = min(present, key=lambda t: (freq[t], t)) if present else "__O_only__"
        by_stratum[key].append(i)

    for idxs in by_stratum.values():
        rng.shuffle(idxs)

    # rarest slot first; the "no slot" stratum is always visited last
    def rarity(k: str):
        return float("inf") if k == "__O_only__" else freq[k]

    order = sorted(by_stratum, key=lambda k: (rarity(k), k))

    selected: List[int] = []
    pos = {k: 0 for k in by_stratum}
    while len(selected) < n:
        progressed = False
        for k in order:
            if len(selected) >= n:
                break
            if pos[k] < len(by_stratum[k]):
                selected.append(by_stratum[k][pos[k]])
                pos[k] += 1
                progressed = True
        if not progressed:  # ran out of examples
            break
    return sorted(selected[:n])


# 2. Prompt construction                                                      
INSTRUCTION = (
    "You are a sequence-labeling system for the airline-travel (ATIS) domain.\n"
    "Assign one BIO slot tag to EACH input token, in order.\n"
    "Use B-<type> for the first token of a slot, I-<type> for continuation "
    "tokens, and O for tokens that are not part of any slot.\n"
    "You may only use tags from the allowed list below.\n"
    "Return ONLY a JSON array of strings with exactly one tag per input token, "
    "in the same order, and nothing else."
)


def _format_example(tokens: List[str], tags: List[str]) -> str:
    return (
        "Tokens: " + json.dumps(tokens, ensure_ascii=False) + "\n"
        "Tags: " + json.dumps(tags, ensure_ascii=False)
    )


def build_prompt(tokens: List[str], allowed_tags: List[str],
                 shots: List[Tuple[List[str], List[str]]] | None = None) -> str:
    """Build a single-message prompt (zero-shot if ``shots`` is None/empty)."""
    parts = [INSTRUCTION, "", "Allowed tags:", ", ".join(allowed_tags), ""]
    if shots:
        parts.append("Examples:")
        for toks, tags in shots:
            parts.append(_format_example(toks, tags))
            parts.append("")
    parts.append("Now label this sentence.")
    parts.append("Tokens: " + json.dumps(tokens, ensure_ascii=False))
    parts.append("Tags:")
    return "\n".join(parts)



# 3. Output parsing                                                           
def parse_tags(response: str, n_tokens: int, allowed: set) -> List[str]:
    """Extract a JSON array of tags and align it to ``n_tokens``.

    Falls back gracefully: unknown/malformed tags become 'O', and the sequence
    is padded/truncated to match the token count so seqeval never crashes.
    """
    tags: List[str] = []
    m = re.search(r"\[.*\]", response, flags=re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                tags = [str(t).strip() for t in arr]
        except json.JSONDecodeError:
            tags = []
    # sanitize
    tags = [t if t in allowed else "O" for t in tags]
    if len(tags) < n_tokens:
        tags += ["O"] * (n_tokens - len(tags))
    return tags[:n_tokens]


# 4. LLM call
def _retry_delay_hint(err: Exception) -> float | None:
    """Extract the server-suggested wait ('Please retry in 11.9s') if present."""
    m = re.search(r"retry in ([\d.]+)\s*s", str(err), flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def call_llm(prompt: str, model: str, base_url: str | None, temperature: float,
             max_retries: int = 6):
    client = OpenAI(base_url=base_url) if base_url else OpenAI()
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            return resp.choices[0].message.content
        except (RateLimitError, APIConnectionError, APIStatusError) as err:
            retriable = not isinstance(err, APIStatusError) or \
                isinstance(err, RateLimitError) or err.status_code >= 500
            if not retriable or attempt == max_retries:
                raise
            delay = _retry_delay_hint(err) or min(60.0, 4.0 * 2 ** attempt)
            tqdm.write(f"  transient LLM error ({type(err).__name__}); "
                       f"retrying in {delay + 1:.0f}s "
                       f"[attempt {attempt + 1}/{max_retries}]")
            time.sleep(delay + 1)


# Part-1 model inference on the same 20 samples                               
def part1_predict(run_dir: str, samples: List[Tuple[List[str], List[str]]],
                  bert_model: str, max_len: int = 128):
    """Load a trained Part-1 checkpoint and predict on the sampled sentences."""
    args = utils.load_json(os.path.join(run_dir, "args.json"))
    lm = utils.load_json(os.path.join(run_dir, "label_map.json"))
    label2id = lm["label2id"]
    id2label = {int(k): v for k, v in lm["id2label"].items()}
    labels = [id2label[i] for i in range(len(id2label))]

    device = utils.get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.get("bert_model", bert_model), use_fast=True)
    model = BertSeqLabeler(
        bert_name=args.get("bert_model", bert_model), num_tags=len(labels),
        head_type=args.get("head", "bilstm"), hidden_dim=args.get("hidden_dim", 256),
        num_head_layers=args.get("num_head_layers", 1), dropout=args.get("dropout", 0.1),
        num_frozen_layers=args.get("num_frozen_layers", 10),
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device))
    model.eval()

    collate = data_mod.make_collate_fn(tokenizer.pad_token_id)
    preds = []
    for tokens, _ in samples:
        item = data_mod.align_example(tokenizer, tokens, ["O"] * len(tokens), label2id, max_len)
        batch = collate([item])
        pred_ids = model.decode(
            batch["input_ids"].to(device), batch["attention_mask"].to(device),
            batch["word_first_pos"].to(device), batch["word_mask"].to(device),
        )[0]
        preds.append([id2label[int(t)] for t in pred_ids[: len(tokens)]])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Format2/atis")
    ap.add_argument("--fmt", default="format2", choices=["format2", "format1"])
    ap.add_argument("--n_samples", type=int, default=20)
    ap.add_argument("--n_shots", type=int, default=4)
    ap.add_argument("--stratify_by", default="intent", choices=["intent", "slot"],
                    help="'intent' = proportional over intent labels; "
                         "'slot' = rare slot-type coverage (slot-aware)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    ap.add_argument("--base_url", default=None, help="OpenAI-compatible base URL (e.g. local server)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds to pause after each LLM call (e.g. 4 keeps "
                         "2 calls/sample under a 15-requests/minute free tier)")
    ap.add_argument("--part1_run", default="outputs/run", help="Part-1 run dir with best_model.pt")
    ap.add_argument("--bert_model", default="bert-base-uncased")
    ap.add_argument("--output_dir", default="outputs/part2")
    args = ap.parse_args()

    for fname in ("best_model.pt", "args.json", "label_map.json"):
        fpath = os.path.join(args.part1_run, fname)
        if not os.path.exists(fpath):
            ap.error(
                f"Part-1 artifact missing: {fpath}. Train Part 1 first, e.g. "
                f"`python src/train.py --output_dir {args.part1_run}`."
            )

    os.makedirs(args.output_dir, exist_ok=True)
    utils.set_seed(args.seed)

    ds = data_mod.load_dataset(args.data_dir, fmt=args.fmt)
    allowed = set(ds["labels"])

    # Select the 20 test samples (intent- or slot-stratified) 
    if args.stratify_by == "slot":
        sel = rare_slot_sample(ds["test"], args.n_samples, seed=args.seed)
    else:
        sel = stratified_sample(ds["test"], ds["test_intents"], args.n_samples, seed=args.seed)
    samples = [ds["test"][i] for i in sel]
    test_slot_types = {t for _, tags in ds["test"] for t in tags if t != "O"}
    sample_slot_types = {t for _, tags in samples for t in tags if t != "O"}
    print(f"Selected {len(samples)} test samples (stratify_by={args.stratify_by}); "
          f"they cover {len(sample_slot_types)}/{len(test_slot_types)} test slot types.")

    #  Few-shot examples from TRAIN, explicitly filtered to be disjoint from the test set (some train sentences appear verbatim in test). 
    test_keys = {tuple(toks) for toks, _ in ds["test"]}
    ok = [i for i, (toks, _) in enumerate(ds["train"]) if tuple(toks) not in test_keys]
    sub_examples = [ds["train"][i] for i in ok]
    sub_intents = [ds["train_intents"][i] for i in ok]
    shot_local = stratified_sample(sub_examples, sub_intents, args.n_shots, seed=args.seed + 1)
    shots = [sub_examples[j] for j in shot_local]
    # hard guarantee: no shot sentence occurs in the test set
    assert all(tuple(toks) not in test_keys for toks, _ in shots), \
        "few-shot example leaked into the test set"
    n_excluded = len(ds["train"]) - len(ok)
    print(f"Few-shot: {len(shots)} shots from TRAIN "
          f"(excluded {n_excluded} train sentences that appear verbatim in test).")

    y_true = [tags for _, tags in samples]

    # LLM zero-shot & few-shot
    partial_path = os.path.join(args.output_dir, "predictions.partial.json")
    zero_pred, few_pred, logs = [], [], []
    for tokens, tags in tqdm(samples, desc="LLM zero+few-shot", dynamic_ncols=True):
        z_prompt = build_prompt(tokens, ds["labels"], shots=None)
        f_prompt = build_prompt(tokens, ds["labels"], shots=shots)
        z_resp = call_llm(z_prompt, args.model, args.base_url, args.temperature)
        if args.sleep > 0:
            time.sleep(args.sleep)
        f_resp = call_llm(f_prompt, args.model, args.base_url, args.temperature)
        if args.sleep > 0:
            time.sleep(args.sleep)
        z_tags = parse_tags(z_resp, len(tokens), allowed)
        f_tags = parse_tags(f_resp, len(tokens), allowed)
        zero_pred.append(z_tags)
        few_pred.append(f_tags)
        logs.append({"tokens": tokens, "gold": tags,
                     "zero_raw": z_resp, "few_raw": f_resp,
                     "zero": z_tags, "few": f_tags})
        # crash insurance: completed samples survive any later failure
        utils.save_json(logs, partial_path)
    if os.path.exists(partial_path):
        os.remove(partial_path)

    # Part-1 model on the same samples
    part1_pred = part1_predict(args.part1_run, samples, args.bert_model)

    m_zero = compute_metrics(y_true, zero_pred)
    m_few = compute_metrics(y_true, few_pred)
    m_bert = compute_metrics(y_true, part1_pred)

    summary = {
        "n_samples": len(samples),
        "selected_indices": sel,
        "bert_part1_micro_f1": round(m_bert["micro_f1"], 4),
        "llm_zero_shot_micro_f1": round(m_zero["micro_f1"], 4),
        "llm_few_shot_micro_f1": round(m_few["micro_f1"], 4),
        "prompt_zero_shot_example": build_prompt(samples[0][0], ds["labels"], None),
        "prompt_few_shot_example": build_prompt(samples[0][0], ds["labels"], shots),
    }
    utils.save_json(summary, os.path.join(args.output_dir, "summary.json"))
    utils.save_json(logs, os.path.join(args.output_dir, "predictions.json"))

    utils.plot_f1_bars(
        ["BERT+CRF (Part 1)", "LLM zero-shot", "LLM few-shot"],
        [m_bert["micro_f1"], m_zero["micro_f1"], m_few["micro_f1"]],
        os.path.join(args.output_dir, "f1_comparison.png"),
        title=f"Slot-filling micro-F1 on {len(samples)} stratified test samples",
    )

    print(f"\n===== PART 2 SUMMARY (micro-F1 on the same {len(samples)} samples) =====")
    print(f"BERT+CRF (Part 1) : {m_bert['micro_f1']:.4f}")
    print(f"LLM zero-shot     : {m_zero['micro_f1']:.4f}")
    print(f"LLM few-shot      : {m_few['micro_f1']:.4f}")


if __name__ == "__main__":
    main()
