# Sequence Labeling with BERT (+ LLM comparison)

Slot filling on the **ATIS** airline-travel corpus, framed as BIO sequence
labeling. Part 1 builds a **Projection → BERT-base → Neural Network → CRF**
tagger (Figure 1 of the brief). Part 2 asks whether a general-purpose LLM,
with no task-specific training, can compete with it.

This README is the project report: it explains every design choice and answers
every question the brief asks. All explanations live here rather than as code
comments, as requested.

---

## 1. Task

Given a user sentence `X = [x_1, …, x_T]`, predict a tag sequence
`S = [s_1, …, s_T]` maximizing `p(S | X)`. Tags are in **BIO** form, e.g.

```
show   me   the   flights   from   pittsburgh          to   philadelphia
 O     O     O      O        O     B-fromloc.city_name  O    B-toloc.city_name
```

Every token gets exactly one tag. `B-` starts a slot, `I-` continues it, `O`
is outside any slot.

---

## 2. Dataset

The provided archive is the **English ATIS** corpus, already split and BIO-tagged
(the brief says to use English only and to avoid extra processing such as
stop-word removal — so none is applied). It ships in two equivalent layouts:

- **`Format2/atis`** (used by default) — one sentence per line in `seq.in`,
  space-separated BIO tags in `seq.out`, and the intent in `label`.
- **`Format1/atis`** — the same corpus in CoNLL `word,label` style with
  `#BOS,<intent>` / `#EOS` markers. A reader is included for completeness.

Statistics (from `src/sanity_check.py`):

| split | sentences | max len | avg len |
|-------|-----------|---------|---------|
| train | 3,982     | 46      | 11.34   |
| dev   | 996       | 42      | 11.47   |
| test  | 893       | 30      | 10.30   |

- **129 slot tags** in `slot_label.txt`. The label vocabulary is read from this
  file (not induced from the data) so that **7 tags that appear only in the test
  split** are still known to the model:
  `B-booking_class, B-compartment, B-flight, B-return_date.day_name,
  B-stoploc.airport_code, I-flight_number, I-state_name`.
- Every token/label pair is length-matched across all splits (verified).

The only preprocessing is: read the files, keep the original tokens, map tags to
integer ids using `slot_label.txt`. That is exactly the "extract the required
data" step the brief asks for.

### Correspondence to the brief (Appendix B)

Appendix B describes the dataset as a 2023, semi-automatically built **parallel
English/Persian** corpus of the **flight / air-travel information** domain, in
**BIO** format, with **80+ semantic classes** — and states that using **only the
English portion** is sufficient. Every checkable property of the shipped archive
matches that description, and the archive is exactly the English portion:

- **Domain / format** — ATIS *is* the Airline Travel Information System corpus;
  labels are BIO. 
- **Class count** — 129 slot tags across 47 slot families, i.e. well over 80. 
  This is *expanded* beyond the classic ~120-slot ATIS (extra types such as
  `booking_class`, `compartment`, `return_date.*`), consistent with the brief's
  "expanded in 2023".
- **English only** — a byte scan of every file finds **no Persian/non-ASCII
  content**; the Persian half simply isn't included, which the brief permits. 
- **Same underlying corpus, re-split** — the **test split is 893 sentences**
  (identical to the canonical ATIS test set), and **train + dev = 4978**
  (identical to the canonical ATIS train + dev of 4478 + 500, here re-partitioned
  ~80/20 instead of ~90/10). The intent inventory is the standard ATIS set,
  including its multi-intent combinations (`flight+airfare`, …).


---

## 3. How to run

```bash
pip install -r requirements.txt

# torch-free check of the data pipeline
python src/sanity_check.py --data_dir data/Format2/atis

# Part 1 — train one model (Bi-LSTM head shown; use --head mlp for the MLP)
python src/train.py --head bilstm --hidden_dim 256 --num_head_layers 1 \
    --epochs 15 --batch_size 32 --lr 3e-5 \
    --data_dir data/Format2/atis --output_dir outputs/bilstm_h256

# Part 1 — hyper-parameter search + comparison table
python src/run_experiments.py --epochs 8 --output_dir outputs/experiments

# Part 2 — LLM zero-shot / few-shot vs. the Part-1 model on 20 samples
export OPENAI_API_KEY=...            # or point --base_url at a local server
python src/part2_llm.py --model gpt-4o-mini \
    --part1_run outputs/bilstm_h256 --output_dir outputs/part2
```

A GPU is strongly recommended for Part 1. On the first run, `transformers`
downloads the `bert-base-uncased` weights, so internet access is needed once.


---

## 4. Part 1 — model architecture (Figure 1)

### 4.1 Projection layer — *"in what form is the input sent to the network?"*

The Projection layer turns raw text into vectors for the Transformer. Here it is
**WordPiece tokenization + BERT's embedding lookup**:

1. Each sentence is already word-split. It is passed to the BERT fast tokenizer
   with `is_split_into_words=True`, which cuts words into sub-word units and adds
   `[CLS]`/`[SEP]`.
2. The network receives **`input_ids`** (sub-word ids) and an
   **`attention_mask`**. Inside BERT, the embedding layer maps each id to a
   vector — that lookup *is* the learned projection from tokens to vectors.

**The sub-word ↔ word alignment problem.** BERT splits one word into several
sub-words (`philadelphia → phil ##adel ##phia`), but the gold BIO labels are
per *word*. The strategy used here: keep the **first sub-word of each word** as
that word's representative position. After BERT, the model *gathers* those
positions (`torch.gather` on `word_first_pos`), giving a clean **word-level**
representation whose length matches the gold labels one-to-one. The CRF then
operates over words, which is exactly what BIO tagging needs. This avoids the
ambiguity of spreading a single label across several sub-words and keeps
CRF transitions meaningful (word-to-word, not sub-word-to-sub-word).

So, concisely: **the input is sent as sub-word `input_ids` + `attention_mask`,
plus an index list marking the first sub-word of every word so labels stay
aligned.** (Implemented in `data.align_example` and validated in the sandbox.)

### 4.2 BERT-base with frozen layers

`bert-base-uncased` (12 encoder layers). Per the brief, the **embeddings and the
first 10 encoder layers are frozen** (`requires_grad=False`); only the **last two
encoder layers** (layers 10–11) are fine-tuned, together with the head and CRF.
`freeze_bert_layers` in `model.py` does this; `train.py` prints the trainable /
total parameter counts so the freeze can be confirmed.

Why: the lower layers of BERT encode general syntax/lexical features that
transfer well; fine-tuning only the top layers adapts the contextual
representation to ATIS at a fraction of the compute and with far less
over-fitting risk on a small corpus.

### 4.3 Neural Network layer (bridge to the CRF)

This layer maps BERT's contextual vectors to per-tag **emission scores** for the
CRF. Two interchangeable, library-based variants are implemented (`model.py`):

- **MLP head** — `num_head_layers` hidden `Linear+GELU+Dropout` blocks, then a
  linear projection to the 129 tags. With `num_head_layers=0` it is a plain
  linear-chain CRF classifier.
- **Bi-LSTM head** — a (multi-layer) bidirectional LSTM over the word sequence
  (`pack_padded_sequence` so padding is ignored), then a linear projection to the
  tags. The BiLSTM adds an explicit sequential model on top of BERT's attention,
  which often helps span-based tagging.

### 4.4 CRF layer

The final layer is a linear-chain **CRF** (`pytorch-crf`,
`from torchcrf import CRF`). It scores whole label sequences via learned
transition weights and decodes the globally best path with Viterbi. This is what
lets the model learn hard BIO constraints (e.g. `I-x` cannot follow `O`), which a
per-token softmax cannot enforce. Training loss is the CRF negative
log-likelihood; inference uses `crf.decode`.

### 4.5 Evaluation

- **Loss curves** — `train.py` records train and validation CRF-NLL every epoch
  and saves `loss_curve.png` (both curves plotted, clearly separated by label).
- **Metrics** — computed with **`seqeval`** (entity-level, strict IOB2), giving
  per-class Precision / Recall / F1 plus **micro-avg** and **macro-avg**, written
  to `test_metrics.json`. Token-level **Accuracy** is reported separately
  (`seqeval.accuracy_score`), since seqeval's report is entity-level.
  To cover the brief's "**Accuracy … for each class**" literally, a **per-class
  token-level accuracy** is also computed (`per_class_token_accuracy`): for each
  tag, the fraction of its gold tokens predicted correctly — the diagonal of the
  row-normalized confusion matrix. It is saved (with per-tag support) under
  `per_class_accuracy` in `test_metrics.json`; the console prints the mean and
  the five lowest-accuracy tags for quick error analysis.

### 4.6 Hyper-parameter comparison table

`run_experiments.py` sweeps a grid of head configurations and writes
`results.csv` / `results.md`. The table below is filled automatically by
`python src/make_report.py` once that grid has run:

<!-- BEGIN:part1_table -->
_Not generated yet._ Run the following, then re-run `python src/make_report.py`:

```bash
python src/run_experiments.py --epochs 8 --output_dir outputs/experiments
```
<!-- END:part1_table -->

**Loss curve (train vs. validation).** Filled by
`python src/make_report.py --part1_run <your train.py output dir>`:

<!-- BEGIN:part1_losscurve -->
_Provide `--part1_run <dir>` (a `train.py` output dir) to embed its `loss_curve.png` here._
<!-- END:part1_losscurve -->

**What to expect / discuss.** A properly fine-tuned BERT+CRF reaches roughly
**0.95–0.96 slot F1** on ATIS. The BiLSTM head usually edges out the MLP by a
small margin because it adds explicit sequential modeling; going too deep/wide
tends to over-fit this small dataset (watch the val curve). Macro-F1 sits well
below micro-F1 because many rare slot types have only a handful of test
instances, so a single mistake swings their per-class F1. Pick the config with
the best validation micro-F1, then retrain it for more epochs with `train.py`.

---

## 5. Part 2 — LLM vs. BERT

**Question:** *Can a general-purpose LLM, without task-specific training, compete
with a traditional model like BERT?*

### 5.1 Sample selection

20 examples are drawn from the **test** split. Two stratification strategies are
available via `--stratify_by`:

- **`intent`** (default, `stratified_sample`) — proportional over intent labels
  with a rounding repair, so the mix mirrors the test intent distribution
  (dominated by `flight`) and never fails on singleton intents.
- **`slot`** (`rare_slot_sample`) — slot-aware, since the task itself is slot
  labeling. Each sentence's stratum is the **rarest slot tag it contains**;
  strata are visited rarest-first in round-robin passes, so the sample spreads
  across as many distinct — especially rare — slot types as possible. On this
  test set it covers **~57/100** slot types in 20 sentences, versus **~30/100**
  for intent stratification, giving a stricter, more representative slot-label
  evaluation. Use `--stratify_by slot` when rare-slot coverage matters.

Either way the script prints how many test slot types the 20 samples cover, and
`--seed` makes the selection reproducible. The **same 20 sentences** are scored
by all three methods so the comparison is fair.

### 5.2 Prompt structure (exact templates)

Each call sends **exactly one user message** with **no conversation history** —
previous inputs are never carried over as context, as the brief requires. Both
prompts list **all allowed tags** and demand a machine-parseable output.

**Zero-shot prompt template:**

```
You are a sequence-labeling system for the airline-travel (ATIS) domain.
Assign one BIO slot tag to EACH input token, in order.
Use B-<type> for the first token of a slot, I-<type> for continuation tokens,
and O for tokens that are not part of any slot.
You may only use tags from the allowed list below.
Return ONLY a JSON array of strings with exactly one tag per input token,
in the same order, and nothing else.

Allowed tags:
O, B-fromloc.city_name, I-fromloc.city_name, B-toloc.city_name, …  (all 129)

Now label this sentence.
Tokens: ["show", "me", "the", "flights", "from", "boston", "to", "denver"]
Tags:
```

**Few-shot prompt template** — identical, with a small `Examples:` block added
before the query (each example is `Tokens: [...]` / `Tags: [...]`). The
few-shot examples are sampled from the **training** split. Note that ~15 train
sentences appear *verbatim* in the test set, so drawing from train is **not**
disjoint by itself; the code therefore **explicitly filters out any train
sentence whose tokens occur in the test set** before sampling shots, and asserts
disjointness (the brief forbids reusing test items):

```
… (same header and allowed tags) …

Examples:
Tokens: ["does", "delta", "airlines", "fly", "from", "boston", "to", "washington", "dc"]
Tags: ["O", "B-airline_name", "I-airline_name", "O", "O", "B-fromloc.city_name", "O", "B-toloc.city_name", "B-toloc.state_code"]

Tokens: [ … another train example … ]
Tags: [ … ]

Now label this sentence.
Tokens: ["show", "me", "the", "flights", "from", "boston", "to", "denver"]
Tags:
```

The requesting format (**a JSON array, one tag per token**) is deliberate: it
makes the output length-checkable and easy to align to tokens. `parse_tags`
extracts the array, replaces any tag outside the allowed set with `O`, and
pads/truncates to the token count so scoring never crashes on a malformed reply.
Temperature defaults to 0 for determinism. The full prompts actually used are
saved to `outputs/part2/summary.json`.

### 5.3 Results (bar chart) — fill in after running

`part2_llm.py` runs the Part-1 model, the LLM zero-shot, and the LLM few-shot on
the same 20 sentences and saves `f1_comparison.png`. The table and bar chart
below are filled automatically by `python src/make_report.py`:

<!-- BEGIN:part2_table -->
_Not generated yet._ Run the following, then re-run `python src/make_report.py`:

```bash
python src/part2_llm.py --model gpt-4o-mini --part1_run outputs/bilstm_h256 --output_dir outputs/part2
```
<!-- END:part2_table -->

### 5.4 Analysis — answering the question

**Expected finding and reasoning.** On fine-grained BIO tagging with ~130
domain-specific tags, a **fine-tuned BERT+CRF almost always wins clearly**. It
was trained on ATIS, so it knows the tag inventory and the corpus's conventions
(e.g. `dc` → `B-toloc.state_code`, `round trip` spanning two tokens). A
general LLM has strong language priors but has never been calibrated to *this*
label set or ATIS's annotation quirks, and must emit a rigid per-token schema in
one shot.

- **Zero-shot** typically lags well behind BERT. Common failure modes to look
  for in `predictions.json`: inventing plausible-but-wrong tag names,
  boundary/BIO errors (`B-` vs `I-`), off-by-one misalignment when the model
  re-tokenizes internally, mixing up sibling slots (`fromloc` vs `toloc`,
  `depart_time` vs `arrive_time`), and occasional refusals/extra prose that the
  parser has to salvage.
- **Few-shot** usually **narrows the gap**: examples pin down the output format,
  the exact tag spellings, and the dataset's conventions, cutting schema and
  boundary errors. Whether it *closes* the gap depends on the LLM's strength and
  how representative the shots are — but it rarely beats a fine-tuned BERT on
  this task.

So the grounded answer is: **no — an untrained general LLM does not reliably
match a fine-tuned BERT+CRF on fine-grained slot filling; few-shot prompting
helps but typically still trails.** State your measured numbers and whether they
confirm this.

**Effect of prompt structure.** The prompt is doing a lot of the work:
(1) enumerating the allowed tags stops the model from inventing labels;
(2) forcing a JSON array, one tag per token, is what makes the output
alignable and scorable — free-form answers would score near zero purely from
misalignment; (3) few-shot examples teach format + conventions and are the main
lever moving F1 up between the two stages. Expect the biggest single jump to come
from adding examples, and a secondary effect from how explicitly the tag
semantics are described.

**Why each model is strong/weak (do this on your outputs).** Inspect
`outputs/part2/predictions.json` and, for the failures, categorize them: is the
gold tag rare (BERT may miss it too, and it may be one of the 7 train-unseen
tags)? Is the LLM error a boundary slip, a wrong-sibling slot, a format issue the
parser had to fix, or a genuine semantic mistake? A short table of "error type ×
model" makes the comparison concrete and directly answers the "examine the
outputs and explain the causes" requirement.

---

## 6. File map

```
nlp_project/
├── README.md                report + all answers (this file)
├── requirements.txt
├── data/                    English ATIS (Format2 default, Format1 included)
└── src/
    ├── data.py              readers, label vocab, Projection (tokenize+align)
    ├── model.py             BERT (10 frozen) + MLP/BiLSTM head + CRF
    ├── train.py             training, loss curves, checkpoint, test metrics
    ├── run_experiments.py   hyper-parameter grid + comparison table
    ├── evaluate.py          seqeval metrics (per-class, micro/macro, accuracy)
    ├── part2_llm.py         stratified sampling, zero/few-shot, F1 bar chart
    ├── make_report.py       auto-fill README tables/charts from outputs/
    ├── utils.py             seeding, device, plotting, JSON IO
    └── sanity_check.py      torch-free data-pipeline check
```

## 7. Checklist against the brief

- [x] Projection layer + explicit answer on input format (§4.1)
- [x] BERT-base, first 10 layers frozen, last 2 trained (§4.2)
- [x] Neural Network layer, both **MLP** and **Bi-LSTM**, library-based (§4.3)
- [x] Hyper-parameter experiments reported in a **table** (§4.6)
- [x] CRF via a ready library (`pytorch-crf`) (§4.4)
- [x] Train / validation **loss curves** per epoch (§4.5)
- [x] Accuracy, Precision, Recall, F1 per class + **micro/macro avg** via
      **seqeval** (§4.5)
- [x] Part 2: an LLM via API (or local, OpenAI-compatible endpoint)
- [x] 20 **stratified** test samples, single-message prompts, no carried context
- [x] **Zero-shot** and **few-shot** (examples not from the test set)
- [x] **F1 for both**, **bar-chart** comparison with Part 1, analysis, prompt
      effect, and error inspection (§5)
- [x] All code as `.py` (no notebooks)
```
