"""Medusa heads: small extra layers that guess tokens further ahead.

See docs/medusa_v1.md (§1). Each head corrects the target's hidden state, then uses
the target's own output layer:

    head_m(h) = lm_head(h + SiLU(W_m h + b_m))
"""

import torch
from torch import nn
from torch.nn import functional as F


class MedusaHeads(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(hidden_size, hidden_size) for _ in range(num_heads))
        # Starting at zero, every head first gives the same answer as the original one.
        for layer in self.layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def scores(self, m, hidden, lm_head):
        """Scores of head m (m = 1 ... num_heads)."""
        return lm_head(hidden + F.silu(self.layers[m - 1](hidden)))

    def forward(self, hidden, lm_head):
        """Scores of every head, stacked on the first dimension: [num_heads, ..., vocab]."""
        return torch.stack([self.scores(m + 1, hidden, lm_head) for m in range(len(self.layers))])
