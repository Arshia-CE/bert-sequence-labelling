"""
The sequence-labeling model implementing the architecture of Figure 1:

    Projection (WordPiece + embeddings)  ->  BERT-base (Transformer)
        ->  Neural Network (MLP or Bi-LSTM)  ->  CRF  ->  BIO tags

Design notes
------------
* Projection layer: BERT's own sub-word tokenizer + embedding lookup is the
  projection from text to vectors.  Tokenization/alignment lives in ``data.py``;
  here the embedding lookup happens inside ``BertModel``.  We gather the first
  sub-word of every word so the head and CRF work at the word level, matching
  the gold BIO labels one-to-one.
* BERT: ``bert-base-*`` with the embeddings and the first ``num_frozen_layers``
  (default 10) encoder layers frozen; only the last two encoder layers are
  fine-tuned.
* Neural Network: acts as the bridge between the contextual representation and
  the CRF, producing per-tag emission scores.  Two interchangeable variants are
  provided (MLP and Bi-LSTM), both configurable in depth/width.
* CRF: the ``pytorch-crf`` implementation (``from torchcrf import CRF``) models
  label transitions and returns the globally best tag sequence via Viterbi.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel
from torchcrf import CRF


# --------------------------------------------------------------------------- #
# Neural-network heads                                                        #
# --------------------------------------------------------------------------- #
class MLPHead(nn.Module):
    """A configurable multi-layer perceptron producing emission scores.

    ``num_layers`` counts the hidden layers; with 0 it degenerates to a single
    linear projection to the tag space (a plain linear-chain CRF classifier).
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int,
                 num_tags: int, dropout: float):
        super().__init__()
        layers = []
        prev = in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(prev, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            prev = hidden_dim
        layers.append(nn.Linear(prev, num_tags))
        self.net = nn.Sequential(*layers)

    def forward(self, x, lengths=None):  # lengths unused, kept for a common API
        return self.net(x)


class BiLSTMHead(nn.Module):
    """A (multi-layer) bidirectional LSTM followed by a linear tag projection."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int,
                 num_tags: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, num_tags)

    def forward(self, x, lengths):
        # Pack so padded word positions do not affect the recurrence.
        lengths_cpu = lengths.detach().cpu()
        packed = pack_padded_sequence(
            x, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.fc(self.dropout(out))


HEADS = {"mlp": MLPHead, "bilstm": BiLSTMHead}


# --------------------------------------------------------------------------- #
# Full model                                                                  #
# --------------------------------------------------------------------------- #
def freeze_bert_layers(bert, num_frozen_layers: int):
    """Freeze the embeddings and the first ``num_frozen_layers`` encoder layers."""
    for p in bert.embeddings.parameters():
        p.requires_grad = False
    for i, layer in enumerate(bert.encoder.layer):
        if i < num_frozen_layers:
            for p in layer.parameters():
                p.requires_grad = False


class BertSeqLabeler(nn.Module):
    def __init__(self, bert_name: str, num_tags: int, head_type: str = "bilstm",
                 hidden_dim: int = 256, num_head_layers: int = 1,
                 dropout: float = 0.1, num_frozen_layers: int = 10):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        freeze_bert_layers(self.bert, num_frozen_layers)

        hidden_size = self.bert.config.hidden_size
        if head_type not in HEADS:
            raise ValueError(f"Unknown head_type '{head_type}', choose from {list(HEADS)}")
        self.head = HEADS[head_type](
            in_dim=hidden_size, hidden_dim=hidden_dim,
            num_layers=num_head_layers, num_tags=num_tags, dropout=dropout,
        )
        self.crf = CRF(num_tags, batch_first=True)
        self.head_type = head_type

    def _emissions(self, input_ids, attention_mask, word_first_pos, word_mask):
        seq = self.bert(input_ids=input_ids,
                        attention_mask=attention_mask).last_hidden_state  # (B,S,H)
        H = seq.size(-1)
        idx = word_first_pos.unsqueeze(-1).expand(-1, -1, H)               # (B,W,H)
        word_rep = torch.gather(seq, 1, idx)                               # (B,W,H)
        lengths = word_mask.sum(dim=1)
        return self.head(word_rep, lengths)                               # (B,W,tags)

    def forward(self, input_ids, attention_mask, word_first_pos, word_mask,
                labels=None):
        emissions = self._emissions(input_ids, attention_mask,
                                    word_first_pos, word_mask)
        mask = word_mask.bool()
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=mask, reduction="mean")
            return loss
        return self.crf.decode(emissions, mask=mask)  # list[list[int]]

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_first_pos, word_mask):
        emissions = self._emissions(input_ids, attention_mask,
                                    word_first_pos, word_mask)
        return self.crf.decode(emissions, mask=word_mask.bool())


def count_trainable(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
