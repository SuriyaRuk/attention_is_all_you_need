"""Evaluation helpers.

§6.1 reports BLEU on WMT 2014. The paper does not fix a BLEU implementation
(see audit: implementation-level detail is [UNSPECIFIED]). For reproducible
numbers use `sacrebleu`. We provide:

  - `greedy_decode`: single-example, reference-quality greedy decoding.
  - `compute_bleu`:  thin wrapper around `sacrebleu.corpus_bleu` if installed.

Beam search with length penalty α = 0.6 and max_len = src_len + 50 (§6.1) is
noted in REPRODUCTION_NOTES.md but is out of scope for this minimal scaffold.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from src.model import Transformer
from src.utils import combine_masks, make_causal_mask, make_padding_mask


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src_tokens: torch.Tensor,   # (1, src_len) or (batch, src_len)
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
) -> torch.Tensor:
    """Greedy autoregressive decoding.

    Not a replacement for the paper's beam search (§6.1 — beam=4, α=0.6),
    but sufficient to sanity-check encode/decode integration.

    Returns: (batch, out_len) — decoded token ids including the final EOS
    if hit; no post-hoc BOS stripping.
    """
    model.eval()
    device = src_tokens.device
    batch_size = src_tokens.size(0)

    src_mask = make_padding_mask(src_tokens, pad_id)
    memory = model.encode(src_tokens, src_mask)

    # Start each sequence with BOS.
    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        tgt_pad_mask = make_padding_mask(ys, pad_id)
        tgt_causal = make_causal_mask(ys.size(1), device=device)
        tgt_mask = combine_masks(tgt_pad_mask, tgt_causal)

        hidden = model.decode(ys, memory, tgt_mask, src_mask)  # (B, t, d_model)
        logits = model.output_proj(hidden[:, -1:, :])          # (B, 1, vocab)
        next_token = logits.argmax(dim=-1)                     # (B, 1)

        # If a sequence already hit EOS, keep padding with pad_id.
        next_token = torch.where(finished.unsqueeze(-1), torch.full_like(next_token, pad_id), next_token)
        ys = torch.cat([ys, next_token], dim=1)
        finished = finished | (next_token.squeeze(-1) == eos_id)

        if finished.all():
            break

    return ys


def compute_bleu(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Compute corpus BLEU via `sacrebleu`.

    §6.1 reports BLEU but does not specify the tokenization scheme used; for
    reproducible results prefer `sacrebleu` with its default tokenization.
    """
    try:
        import sacrebleu  # type: ignore
    except ImportError as e:
        raise ImportError(
            "sacrebleu is not installed. `pip install sacrebleu` for BLEU."
        ) from e
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length.")
    # sacrebleu expects list of refs-per-system-hyp; one ref here.
    result = sacrebleu.corpus_bleu(list(hypotheses), [list(references)])
    return float(result.score)
