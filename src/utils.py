"""Shared utilities — masking and config loading.

Paper: "Attention Is All You Need" (Vaswani et al., 2017). arxiv 1706.03762.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML config. No implicit magic — just a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_padding_mask(
    token_ids: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """Build a padding mask (broadcastable over heads and query positions).

    §3.2.3 — masked positions are excluded by setting their softmax input to −∞.
    This utility returns a boolean tensor where True = *attend to* and
    False = *mask out*.

    Args:
        token_ids: (batch, seq_len) — token id tensor.
        pad_id: id of the padding token.

    Returns:
        (batch, 1, 1, seq_len) boolean tensor — True where position is NOT pad.
    """
    # (batch, seq_len) -> (batch, 1, 1, seq_len)
    return (token_ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Causal mask for decoder self-attention.

    §3.2.3 — "masking out (setting to −∞) all values in the input of the
    softmax which correspond to illegal connections."

    We implement this as a boolean attend-mask: True = allowed, False = masked.
    Lower-triangular = allowed. Shape (1, 1, seq_len, seq_len) for broadcasting
    with scores of shape (batch, n_heads, seq_q, seq_k).
    """
    # torch.tril returns lower triangle (including diagonal) = allowed positions.
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)


def combine_masks(
    pad_mask: Optional[torch.Tensor],
    causal_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """AND two broadcast-compatible boolean masks; either may be None.

    A position is allowed if it is allowed by BOTH the padding mask and
    the causal mask. Returns None if both inputs are None.
    """
    if pad_mask is None and causal_mask is None:
        return None
    if pad_mask is None:
        return causal_mask
    if causal_mask is None:
        return pad_mask
    return pad_mask & causal_mask
