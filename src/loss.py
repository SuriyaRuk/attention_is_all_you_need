"""Label-smoothed cross-entropy loss.

§5.4 — "we employed label smoothing of value ε_ls = 0.1 [Szegedy et al., 2016].
This hurts perplexity, as the model learns to be more unsure, but improves
accuracy and BLEU score."

The paper does not give a closed-form equation in §5.4; the standard reading
of Szegedy et al. (uniform smoothing over vocabulary, referenced as [36] in
the paper) is:

    q_smooth(k | target=y) = (1 - ε) · 1[k = y] + ε / (K - 1) for k ≠ y
                           = (1 - ε)                           for k = y

i.e. the ε mass is spread uniformly over the (K-1) non-target classes.

    Loss = -Σ_k q_smooth(k) · log p_θ(k | x, y_<t)

Equivalently (and equivalent to tensor2tensor's implementation):

    Loss = (1 - ε) · NLL(target)
         + ε · mean_over_vocab_excluding_target(-log p_θ)

Padding positions are masked out of the loss.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothedCrossEntropy(nn.Module):
    """§5.4 — cross-entropy with uniform label smoothing (ε_ls = 0.1)."""

    def __init__(self, vocab_size: int, smoothing: float = 0.1, pad_id: int = 0) -> None:
        super().__init__()
        if not 0.0 <= smoothing < 1.0:
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.pad_id = pad_id

    def forward(
        self,
        logits: torch.Tensor,   # (batch, tgt_len, vocab_size)
        target: torch.Tensor,   # (batch, tgt_len)
    ) -> torch.Tensor:
        """Returns a scalar loss — mean over non-padding target tokens."""
        if logits.shape[:2] != target.shape:
            raise ValueError(
                f"logits/target shape mismatch: {logits.shape[:2]} vs {target.shape}"
            )
        vocab = logits.size(-1)
        # Flatten to (N, vocab) and (N,) for easier masking.
        logits_flat = logits.reshape(-1, vocab)            # (N, vocab)
        target_flat = target.reshape(-1)                   # (N,)

        # log-softmax for numerical stability: log p_θ
        log_probs = F.log_softmax(logits_flat, dim=-1)     # (N, vocab)

        # Construct the smoothed target distribution.
        # (1 - ε) on the true class, ε / (K - 1) on all others.
        with torch.no_grad():
            smooth = torch.full_like(log_probs, self.smoothing / (vocab - 1))
            smooth.scatter_(1, target_flat.unsqueeze(1), 1.0 - self.smoothing)
            # Zero out padding rows — they contribute nothing.
            pad_rows = target_flat == self.pad_id
            smooth[pad_rows] = 0.0

        # Negative cross-entropy with the smoothed target:
        #   loss_i = -Σ_k q_smooth(k) · log p_θ(k)
        loss_per_token = -(smooth * log_probs).sum(dim=-1)  # (N,)

        # Divide by the number of non-padding tokens (standard per-token loss).
        n_non_pad = (~pad_rows).sum().clamp_min(1)
        return loss_per_token.sum() / n_non_pad
