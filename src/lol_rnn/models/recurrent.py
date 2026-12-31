"""
Classifieur récurrent many-to-one : séquence -> P(victoire bleue).

    entrée (features par minute, ou tokens -> embedding)
      -> RNN / GRU / LSTM (n couches, taille cachée h, unidirectionnel)
      -> pooling sur le temps (dernier état caché, moyenne ou max ; attention en partie 7)
      -> dropout -> linéaire -> logit

Le réseau est UNIDIRECTIONNEL : à l'horizon t, il ne doit rien voir du futur de la partie.
Les séquences paddées sont « packées » (pack_padded_sequence) : le RNN ne lit jamais le
padding, et le dernier état caché est bien celui du dernier vrai pas de chaque partie.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class RecurrentClassifier(nn.Module):
    def __init__(self, input_dim: int | None = None, vocab_size: int | None = None,
                 embedding_dim: int = 32, pad_id: int = 0, cell: str = "lstm",
                 hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.2,
                 pooling: str = "last"):
        super().__init__()
        if (input_dim is None) == (vocab_size is None):
            raise ValueError("Donner soit input_dim (features continues), soit vocab_size (tokens).")
        if vocab_size is not None:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
            rnn_input = embedding_dim
        else:
            self.embedding = None
            rnn_input = input_dim
        self.rnn = CELLS[cell](rnn_input, hidden_size, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        if pooling not in ("last", "mean", "max"):
            raise ValueError(f"pooling inconnu : {pooling}")
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor):
        """Renvoie (sorties à chaque pas [B, L, H], dernier état de la dernière couche [B, H])."""
        if self.embedding is not None:
            x = self.embedding(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h_n = self.rnn(packed)
        if isinstance(h_n, tuple):  # LSTM : (h_n, c_n)
            h_n = h_n[0]
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return out, h_n[-1]

    def pool(self, out: torch.Tensor, last: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "last":
            return last
        m = mask.unsqueeze(-1)
        if self.pooling == "mean":
            return (out * m).sum(1) / m.sum(1).clamp(min=1)
        return out.masked_fill(~m, float("-inf")).max(1).values  # max

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out, last = self.encode(x, lengths)
        z = self.pool(out, last, mask)
        return self.head(self.dropout(z)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
