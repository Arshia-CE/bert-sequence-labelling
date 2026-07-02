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

Statistics (computed from the raw files):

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

# Part 1 — train one model (Bi-LSTM head shown; use --head mlp for the MLP)
python src/train.py --head bilstm --hidden_dim 256 --num_head_layers 1 \
    --epochs 15 --batch_size 32 --lr 3e-5 \
    --data_dir data/Format2/atis --output_dir outputs/bilstm_h256

# Part 1 — hyper-parameter search + comparison table
python src/run_experiments.py --epochs 8 --output_dir outputs/experiments

# Part 2 — LLM zero-shot / few-shot vs. the Part-1 model on 20 samples
# (any OpenAI-compatible endpoint works; shown here: Gemini free tier.
#  --sleep 4 keeps the run's 2 calls/sample under a 15-requests/minute cap.)
$env:OPENAI_API_KEY = "PASTE_YOUR_GEMINI_KEY_HERE"
python src/part2_llm.py --model gemini-3.1-flash-lite `
    --base_url https://generativelanguage.googleapis.com/v1beta/openai/ `
    --sleep 4 --stratify_by slot `
    --part1_run outputs/mlp_h256 --output_dir outputs/part2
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

`run_experiments.py` swept the head grid (8 epochs per config, seed 42;
per-config curves and metrics in `outputs/experiments/`):

| config | head | hidden | layers | dropout | val micro-F1 | val macro-F1 | test micro-F1 | test macro-F1 | test acc |
|---|---|---|---|---|---|---|---|---|---|
| **bilstm_h256_l1** | bilstm | 256 | 1 | 0.1 | **0.9797** | **0.8240** | **0.9499** | **0.7521** | **0.9793** |
| mlp_h512_l2 | mlp | 512 | 2 | 0.2 | 0.9782 | 0.8185 | 0.9449 | 0.7392 | 0.9773 |
| mlp_h256_l1 | mlp | 256 | 1 | 0.1 | 0.9767 | 0.8035 | 0.9418 | 0.7253 | 0.9764 |
| bilstm_h128_l1 | bilstm | 128 | 1 | 0.1 | 0.9742 | 0.7650 | 0.9434 | 0.7041 | 0.9773 |
| bilstm_h256_l2 | bilstm | 256 | 2 | 0.2 | 0.9720 | 0.7615 | 0.9449 | 0.6978 | 0.9774 |

**Observations.** The single-layer Bi-LSTM (256) wins on every metric: explicit
sequential modeling on top of BERT helps, exactly as §4.3 argued. Doubling the
MLP's size (512×2) closes most — but not all — of the gap to the BiLSTM. Depth
hurts more than width: the 2-layer BiLSTM has the *worst* validation micro-F1 of
the grid, a clean over-fitting signal on a ~4k-sentence corpus.

**Final models** — both heads retrained for 40 epochs with `train.py` at the
winning width (256×1):

| model | test micro-F1 | test macro-F1 | token accuracy |
|---|---|---|---|
| BERT + **Bi-LSTM** + CRF (`outputs/bilstm_h256`) | **0.9525** | **0.7692** | **0.9798** |
| BERT + **MLP** + CRF (`outputs/mlp_h256`) | 0.9480 | 0.7494 | 0.9786 |

The BiLSTM's best validation micro-F1 was **0.9817** (epoch 37). 0.9525 test
micro-F1 is squarely in the expected 0.95–0.96 band for a fine-tuned BERT+CRF on
ATIS. Macro-F1 sits well below micro because many rare slot types have only
1–10 test instances — and the 7 tags that never occur in train (§2) are
structurally impossible to predict, pinning their per-class F1 at 0.

**Loss curves (train vs. validation, final Bi-LSTM run):**

![Training / validation loss](outputs/bilstm_h256/loss_curve.png)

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

**Rate limits and reliability.** The run makes 40 API calls (20 samples ×
zero-shot + few-shot), which can exceed free-tier per-minute caps (e.g. Gemini's
15 requests/minute). Three safeguards are built in:

- **Automatic retry** — `call_llm` retries transient failures (429 rate limits,
  connection errors, 5xx) with exponential backoff, and when the provider
  suggests a wait ("Please retry in 11.9s", as Gemini does) it sleeps exactly
  that long. Hitting a per-minute cap pauses the run instead of crashing it.
- **`--sleep N`** — optional pause after every LLM call to stay *under* the cap
  proactively (`--sleep 4` ≈ 7.5 requests/minute, safely below a 15-RPM tier).
- **Partial-result saving** — after each sample, completed predictions are
  written to `predictions.partial.json`, so an unrecoverable failure (or Ctrl-C)
  never loses the calls already made; the file is removed on success.

### 5.3 Results (bar chart)

Setup actually used: **Gemini 3.1 Flash Lite** (`gemini-3.1-flash-lite`, via the
OpenAI-compatible endpoint), temperature 0, **4 few-shot examples**,
`--stratify_by slot`, `--sleep 4`. The 20 slot-stratified sentences contain
**57 distinct gold slot tags**, including **6 of the 7 train-unseen tags** — a
deliberately hard, rare-slot-heavy subset (see §5.1).

| method | micro-F1 (same 20 samples) |
|---|---|
| BERT + CRF (Part 1) | **0.7794** |
| LLM few-shot | 0.7556 |
| LLM zero-shot | 0.7424 |

![F1 comparison](outputs/part2/f1_comparison.png)

For calibration: the Part-1 model scores **≈0.95** micro-F1 on the *full*
893-sentence test set (§4.6). Its drop to 0.78 here is the subset's difficulty
— rare slots were over-sampled on purpose — not a regression.

### 5.4 Analysis — answering the question

**Measured ranking: BERT+CRF (0.7794) > LLM few-shot (0.7556) > LLM zero-shot
(0.7424).** The fine-tuned model wins, but by only **2.4 points** over few-shot
on this subset — so the honest answer to the brief's question is nuanced:

- **On the head of the distribution — no contest.** On the full test set the
  fine-tuned BERT+CRF reaches ≈0.95 micro-F1; nothing in the LLM's behaviour
  here suggests it would approach that on common slots, where BERT has thousands
  of training examples and has memorized the corpus conventions.
- **On the rare tail — surprisingly competitive.** This 20-sample subset
  deliberately over-samples rare slots (57 tag types, incl. 6 of the 7
  train-unseen tags). Exactly there, BERT's supervised advantage evaporates —
  it cannot predict tags it never saw in training — and its score falls to
  0.78, within a few points of an untrained LLM. **A general LLM cannot replace
  a fine-tuned tagger, but it degrades more gracefully where the training data
  runs out.**

**Effect of few-shot (measured).** Token-level errors dropped from **29 to 25**
(of 232 tokens), micro-F1 +1.3 points. The 4 examples mainly taught *corpus
conventions*: `sb` → `B-meal_code` (zero-shot had smeared `B-meal/I-meal_code`
across three tokens), `north carolina` → `toloc.state_name` (zero-shot folded it
into the city name), `snack` → `B-meal_description` (vs `B-meal`), `daily` →
`B-flight_days`, and it stopped the over-tagging of function words
(`stopping`, `rent`). Few-shot also *introduced* a couple of errors
(`coach`: `B-compartment` → `B-class_type`; `pm`: `I-arrive_time.end_time` →
`I-arrive_time.period_of_day`) — with only 4 shots, conventions not illustrated
by an example can drift.

**Error taxonomy (from `outputs/part2/predictions.json`).**

| error type | examples | share of LLM errors |
|---|---|---|
| **Sibling-slot confusion** | `day_name` → `depart_date.day_name`, `period_of_day` → `depart_time.period_of_day`, `airport_name` → `fromloc.airport_name`, `booking_class` → `fare_basis_code` | ≈ half — the dominant mode |
| **Annotation-convention mismatch** | tagging `ground transportation` as `transport_type` (gold: `O`); treating `monday` in a ground-service query as a flight departure date | frequent; semantically defensible, wrong by ATIS convention |
| **Rare/cryptic codes missed** | `not sa` (`B-mod`/`B-days_code`), `q` (`B-booking_class`), bare `flight` (`B-flight`) | the hard tail; near-zero surface cues, also train-unseen for BERT |
| **BIO boundary slips** | `arizona nevada` as `B-`,`B-state_name` where gold uses `B-`,`I-` | rare; some are arguably gold quirks |

Notably, the classic LLM failure modes — refusals, prose around the answer,
misaligned outputs — **did not occur**: all 40 replies parsed, all had exactly
one tag per token, and only **one** out-of-vocabulary tag (`I-meal`) was
produced across 40 calls. The LLM's errors are almost entirely *label-choice*
errors between related tags, not format errors.

**Effect of prompt structure (measured).** The two structural choices did
exactly what they were designed to do: (1) **enumerating all 129 tags**
held tag hallucination to 1 invented tag in 40 replies; (2) **forcing a JSON
array with one tag per token** produced 40/40 parseable, correctly-length
replies — alignment, historically the biggest failure source for LLM sequence
labeling, contributed zero errors. With format errors engineered away, the
remaining gap to BERT is purely about *knowledge of the annotation scheme* —
which is also why adding examples (few-shot) helped: the shots carry convention
information the tag list alone cannot.

**Strengths/weaknesses summary.** BERT+CRF is strong exactly where it was
trained (common slots, corpus quirks like `dc` → `B-toloc.state_code`) and
structurally blind where it was not (train-unseen tags: per-class F1 pinned at
0). The LLM has broad priors that transfer to rare slots it has never seen
labeled, but it keeps choosing the *plausible sibling* rather than the
*conventional* tag — a calibration problem that more/better-chosen shots reduce
but, at this scale, do not eliminate.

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
    └── utils.py             seeding, device, plotting, JSON IO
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
