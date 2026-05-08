"""Probe architectures for tool-calling prediction from hidden states.

Three probe types:
- LinearProbe: single linear layer (baseline, most interpretable)
- MLPProbe: 2-layer MLP with dropout (more capacity)
- AttentionProbe: attention-weighted pooling + MLP (for multi-token input)
"""

import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    """Single linear layer probe. Most interpretable baseline."""

    def __init__(self, input_dim: int, num_labels: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MLPProbe(nn.Module):
    """2-layer MLP probe with GELU and dropout."""

    def __init__(
        self, input_dim: int, num_labels: int, hidden_dim: int = 256, dropout: float = 0.1
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionProbe(nn.Module):
    """Attention-weighted pooling over token positions, then MLP.

    For use when we have per-token hidden states (not just last-token).
    Learns which token positions are most informative for tool prediction.
    """

    def __init__(
        self, input_dim: int, num_labels: int, hidden_dim: int = 256, dropout: float = 0.1
    ):
        super().__init__()
        self.attention = nn.Linear(input_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_dim) or (batch, hidden_dim)
            mask: (batch, seq_len) boolean mask, True = valid token
        """
        if x.dim() == 2:
            return self.classifier(x)

        # Attention pooling over sequence
        attn_scores = self.attention(x).squeeze(-1)  # (batch, seq_len)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch, seq_len)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)
        return self.classifier(pooled)


def build_probe(
    probe_type: str,
    input_dim: int,
    num_labels: int,
    hidden_dim: int = 256,
    dropout: float = 0.1,
) -> nn.Module:
    """Factory function for probe models."""
    if probe_type == "linear":
        return LinearProbe(input_dim, num_labels)
    elif probe_type == "mlp":
        return MLPProbe(input_dim, num_labels, hidden_dim, dropout)
    elif probe_type == "attention":
        return AttentionProbe(input_dim, num_labels, hidden_dim, dropout)
    else:
        raise ValueError(f"Unknown probe type: {probe_type}")
