"""
Part 2 -- Can a general-purpose LLM (no task-specific training) compete with the
BERT+CRF model of Part 1 on slot filling?

Pipeline
--------
1. Stratified-sample 20 examples from the test split (strata = intent labels).
2. Build a single-message prompt for each example:
     * zero-shot: instructions + full class list + the sentence
     * few-shot : same, plus a handful of labeled examples taken from TRAIN
                  (never from the test set)
   Each API call sends exactly ONE user message with no carry-over context.
3. Parse the model's JSON output back into a per-token BIO sequence.
4. Score zero-shot and few-shot with seqeval, run the Part-1 model on the SAME
   20 examples, and draw a bar chart comparing the three micro-F1 scores.

The LLM call uses an OpenAI-compatible endpoint (works with OpenAI, or any
local server such as vLLM / Ollama / LM Studio that exposes the same API --
set --base_url accordingly).  Provide the key via the OPENAI_API_KEY env var.

The sampler, prompt builder and parser are pure functions (no torch / no
network) so they can be unit-tested in isolation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as data_mod
import utils


# --------------------------------------------------------------------------- #
# 1. Stratified sampling                                                      #
# --------------------------------------------------------------------------- #
def stratified_sample(examples: List, intents: List[str], n: int, seed: int = 42):
    """Proportional stratified sample of ``n`` items over intent strata.

    Robust to singleton classes (unlike a plain train/test split): it allocates
    counts proportional to each stratum's frequency, repairs rounding so the
    total is exactly ``n``, then samples without replacement inside each stratum.
    Returns the list of selected indices.
    """
    import numpy as np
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


# --------------------------------------------------------------------------- #
# 2. Prompt construction                                                      #
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# 3. Output parsing                                                           #
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# 4. LLM call                                                                 #
# --------------------------------------------------------------------------- #
def call_llm(prompt: str, model: str, base_url: str | None, temperature: float):
    """One request, one user message, no conversation history."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url) if base_url else OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content


# --------------------------------------------------------------------------- #
# Part-1 model inference on the same 20 samples                               #
# --------------------------------------------------------------------------- #
def part1_predict(run_dir: str, samples: List[Tuple[List[str], List[str]]],
                  bert_model: str, max_len: int = 128):
    """Load a trained Part-1 checkpoint and predict on the sampled sentences."""
    import torch
    from transformers import AutoTokenizer
    from model import BertSeqLabeler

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


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Format2/atis")
    ap.add_argument("--fmt", default="format2", choices=["format2", "format1"])
    ap.add_argument("--n_samples", type=int, default=20)
    ap.add_argument("--n_shots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    ap.add_argument("--base_url", default=None, help="OpenAI-compatible base URL (e.g. local server)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--part1_run", default="outputs/run", help="Part-1 run dir with best_model.pt")
    ap.add_argument("--bert_model", default="bert-base-uncased")
    ap.add_argument("--output_dir", default="outputs/part2")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    utils.set_seed(args.seed)

    ds = data_mod.load_dataset(args.data_dir, fmt=args.fmt)
    allowed = set(ds["labels"])

    sel = stratified_sample(ds["test"], ds["test_intents"], args.n_samples, seed=args.seed)
    samples = [ds["test"][i] for i in sel]
    print(f"Selected {len(samples)} stratified test samples.")

    # Few-shot examples from TRAIN (guaranteed disjoint from the test set).
    rng_idx = stratified_sample(ds["train"], ds["train_intents"], args.n_shots, seed=args.seed + 1)
    shots = [ds["train"][i] for i in rng_idx]

    y_true = [tags for _, tags in samples]

    # --- LLM zero-shot & few-shot ---
    zero_pred, few_pred, logs = [], [], []
    for tokens, tags in samples:
        z_prompt = build_prompt(tokens, ds["labels"], shots=None)
        f_prompt = build_prompt(tokens, ds["labels"], shots=shots)
        z_resp = call_llm(z_prompt, args.model, args.base_url, args.temperature)
        f_resp = call_llm(f_prompt, args.model, args.base_url, args.temperature)
        z_tags = parse_tags(z_resp, len(tokens), allowed)
        f_tags = parse_tags(f_resp, len(tokens), allowed)
        zero_pred.append(z_tags)
        few_pred.append(f_tags)
        logs.append({"tokens": tokens, "gold": tags,
                     "zero_raw": z_resp, "few_raw": f_resp,
                     "zero": z_tags, "few": f_tags})

    # --- Part-1 model on the same samples ---
    from evaluate import compute_metrics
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
        title="Slot-filling micro-F1 on 20 stratified test samples",
    )

    print("\n===== PART 2 SUMMARY (micro-F1 on the same 20 samples) =====")
    print(f"BERT+CRF (Part 1) : {m_bert['micro_f1']:.4f}")
    print(f"LLM zero-shot     : {m_zero['micro_f1']:.4f}")
    print(f"LLM few-shot      : {m_few['micro_f1']:.4f}")


if __name__ == "__main__":
    main()
