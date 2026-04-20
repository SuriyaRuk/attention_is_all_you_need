"""Transformer model — "Attention Is All You Need" (Vaswani et al., 2017).

Paper: https://arxiv.org/abs/1706.03762
Implements: encoder-decoder Transformer built from multi-head scaled
dot-product attention and position-wise feed-forward networks.

Section references:
  §3.1 — Encoder/Decoder stacks (N = 6). "LayerNorm(x + Sublayer(x))" (post-norm).
  §3.2.1, Eq. 1 — Scaled dot-product attention: softmax(QK^T / √d_k) V.
  §3.2.2, Eq. 2 — Multi-head attention, h = 8, d_k = d_v = d_model / h = 64.
  §3.2.3 — Three uses of attention; causal mask for decoder self-attention.
  §3.3, Eq. 3 — FFN(x) = max(0, xW_1 + b_1)W_2 + b_2. d_ff = 2048.
  §3.4 — Share embedding ↔ output projection weights; scale embeddings by √d_model.
  §3.5, Eq. 4 — Sinusoidal positional encoding.
  §5.4 — Residual dropout.

Paper-faithful defaults are the BASE model from Table 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Transformer configuration.

    Defaults = base model from Table 3.
    """

    # §3.1, Table 3 — "d_model = 512"
    d_model: int = 512
    # §3.2.2, Table 3 — "h = 8"
    n_heads: int = 8
    # §3.3, Table 3 — "d_ff = 2048"
    d_ff: int = 2048
    # §3.1, Table 3 — "N = 6"
    n_layers: int = 6
    # §5.4 — "P_drop = 0.1"
    dropout: float = 0.1
    # [FROM_OFFICIAL_CODE] tensor2tensor applies dropout on attention weights
    # after softmax; paper §5.4 only describes residual dropout.
    attention_dropout: float = 0.1
    # §5.1 — BPE shared vocab ~37000 tokens (EN-DE). Override per dataset.
    vocab_size: int = 37000
    # [UNSPECIFIED] — not in paper. Using a common bound.
    max_len: int = 5000
    # §3.1 — paper uses post-norm. "pre" = modern variant (not in paper).
    norm_position: str = "post"
    # §3.5 — {"sinusoidal", "learned"}. Paper uses sinusoidal.
    positional_encoding: str = "sinusoidal"
    # [UNSPECIFIED] LayerNorm epsilon — not in paper.
    layernorm_eps: float = 1.0e-6
    # §3.4
    tie_embeddings: bool = True
    scale_embeddings: bool = True
    # [UNSPECIFIED] — using PyTorch defaults.
    linear_bias: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.norm_position not in {"post", "pre"}:
            raise ValueError(f"norm_position must be 'post' or 'pre', got {self.norm_position}")
        if self.positional_encoding not in {"sinusoidal", "learned"}:
            raise ValueError(
                f"positional_encoding must be 'sinusoidal' or 'learned', got {self.positional_encoding}"
            )

    @property
    def d_k(self) -> int:
        """§3.2.2 — d_k = d_v = d_model / h."""
        return self.d_model // self.n_heads


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """§3.2.2 — Multi-head attention (Eq. 2), built on scaled dot-product (Eq. 1).

    "Instead of performing a single attention function with d_model-dimensional
    keys, values, and queries, we found it beneficial to linearly project the
    queries, keys, and values h times with different, learned linear projections
    to d_k, d_k, and d_v dimensions, respectively." (§3.2.2)

    "Attention(Q, K, V) = softmax(QK^T / √d_k) V" (§3.2.1, Eq. 1).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_k

        bias = config.linear_bias
        # §3.2.2 — W_i^Q, W_i^K, W_i^V projections are folded into a single
        # (d_model, d_model) Linear and then split into h heads. Mathematically
        # equivalent to h separate (d_model, d_k) projections.
        self.W_q = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.W_k = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.W_v = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.W_o = nn.Linear(self.d_model, self.d_model, bias=bias)

        # [FROM_OFFICIAL_CODE] attention-weight dropout; see config comment.
        self.attn_dropout = nn.Dropout(config.attention_dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query: (batch, seq_q, d_model)
            key:   (batch, seq_k, d_model)
            value: (batch, seq_k, d_model)
            mask:  broadcastable boolean tensor, True = attend, False = mask.
                   Typical shapes: (batch, 1, 1, seq_k) for padding,
                   (1, 1, seq_q, seq_k) for causal, or combined.

        Returns:
            (batch, seq_q, d_model)
        """
        batch_size, seq_q, _ = query.shape
        seq_k = key.size(1)

        # Project: (batch, seq, d_model) -> (batch, seq, d_model)
        q = self.W_q(query)
        k = self.W_k(key)
        v = self.W_v(value)

        # Split heads: (batch, seq, d_model) -> (batch, n_heads, seq, d_k)
        q = q.view(batch_size, seq_q, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_k, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_k, self.n_heads, self.d_k).transpose(1, 2)

        # §3.2.1, Eq. 1 — scores = QK^T / √d_k
        # (batch, n_heads, seq_q, d_k) @ (batch, n_heads, d_k, seq_k)
        # -> (batch, n_heads, seq_q, seq_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # §3.2.3 — "setting to −∞ all values in the input of the softmax
            # which correspond to illegal connections."
            # mask: True = attend, so we fill False positions with -inf.
            scores = scores.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # (batch, n_heads, seq_q, seq_k)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values:
        # (batch, n_heads, seq_q, seq_k) @ (batch, n_heads, seq_k, d_k)
        # -> (batch, n_heads, seq_q, d_k)
        context = torch.matmul(attn_weights, v)

        # Concat heads: (batch, n_heads, seq_q, d_k) -> (batch, seq_q, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_q, self.d_model)

        # §3.2.2, Eq. 2 — final output projection W^O.
        return self.W_o(context)  # (batch, seq_q, d_model)


class PositionwiseFeedForward(nn.Module):
    """§3.3, Eq. 3 — FFN(x) = max(0, xW_1 + b_1) W_2 + b_2.

    "Applied to each position separately and identically." ReLU is specified
    explicitly by the max(0, ·) in Eq. 3.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        bias = config.linear_bias
        # (d_model -> d_ff -> d_model). §3.3 — "d_ff = 2048"
        self.linear1 = nn.Linear(config.d_model, config.d_ff, bias=bias)
        self.linear2 = nn.Linear(config.d_ff, config.d_model, bias=bias)
        # §5.4 — residual dropout is applied by the parent block after the
        # sublayer. Inside the FFN there is a dropout between the two linears
        # in the tensor2tensor code; this is [FROM_OFFICIAL_CODE].
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) -> (batch, seq, d_ff)
        h = F.relu(self.linear1(x))
        h = self.dropout(h)
        # (batch, seq, d_ff) -> (batch, seq, d_model)
        return self.linear2(h)


class SinusoidalPositionalEncoding(nn.Module):
    """§3.5, Eq. 4 — fixed sinusoidal positional encoding.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    "The wavelengths form a geometric progression from 2π to 10000·2π."
    """

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        # Precompute PE once; register as a non-learnable buffer so it moves
        # with .to(device) / .cuda() but is not treated as a parameter.
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # div_term = exp(-ln(10000) · 2i / d_model) = 10000^(-2i / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class LearnedPositionalEmbedding(nn.Module):
    """§3.5 — "learned positional embeddings" variant (Table 3 row E).

    The paper used sinusoidal; this is provided for completeness.
    """

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        positions = torch.arange(x.size(1), device=x.device)  # (seq_len,)
        return x + self.embedding(positions)  # broadcast over batch


class TokenEmbedding(nn.Module):
    """§3.4 — token embedding with the √d_model scale.

    "We use learned embeddings to convert the input tokens and output tokens
    to vectors of dimension d_model." "In the embedding layers, we multiply
    those weights by √d_model."
    """

    def __init__(self, vocab_size: int, d_model: int, scale: bool) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Store the scale as a scalar tensor to keep dtype/device alignment.
        self.scale = math.sqrt(d_model) if scale else 1.0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len) -> (batch, seq_len, d_model)
        return self.embedding(token_ids) * self.scale


# ---------------------------------------------------------------------------
# Encoder / Decoder layers (post-norm as in §3.1)
# ---------------------------------------------------------------------------


class EncoderLayer(nn.Module):
    """§3.1 — encoder sub-layer.

    "Each layer has two sub-layers. The first is a multi-head self-attention
    mechanism, and the second is a simple, position-wise fully connected
    feed-forward network. We employ a residual connection around each of the
    two sub-layers, followed by layer normalization."
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(config)
        self.ffn = PositionwiseFeedForward(config)
        self.norm1 = nn.LayerNorm(config.d_model, eps=config.layernorm_eps)
        self.norm2 = nn.LayerNorm(config.d_model, eps=config.layernorm_eps)
        # §5.4 — residual dropout: "dropout to the output of each sub-layer,
        # before it is added to the sub-layer input and normalized."
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.norm_position = config.norm_position

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, src_len, d_model)
            src_mask: source padding mask — broadcastable, True=attend.
        """
        if self.norm_position == "post":
            # §3.1 — LayerNorm(x + dropout(Sublayer(x)))  (post-norm, paper-faithful)
            attn_out = self.self_attn(x, x, x, src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            ffn_out = self.ffn(x)
            x = self.norm2(x + self.dropout2(ffn_out))
        else:
            # Pre-norm variant — not in the paper, provided as a toggle.
            a = self.norm1(x)
            x = x + self.dropout1(self.self_attn(a, a, a, src_mask))
            b = self.norm2(x)
            x = x + self.dropout2(self.ffn(b))
        return x


class DecoderLayer(nn.Module):
    """§3.1 — decoder sub-layer, three sub-layers.

    "In addition to the two sub-layers in each encoder layer, the decoder
    inserts a third sub-layer, which performs multi-head attention over the
    output of the encoder stack. ... the self-attention sub-layer in the
    decoder stack [is] modified to prevent positions from attending to
    subsequent positions." (§3.1, §3.2.3)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(config)   # masked self-attention
        self.cross_attn = MultiHeadAttention(config)  # encoder-decoder attention
        self.ffn = PositionwiseFeedForward(config)
        self.norm1 = nn.LayerNorm(config.d_model, eps=config.layernorm_eps)
        self.norm2 = nn.LayerNorm(config.d_model, eps=config.layernorm_eps)
        self.norm3 = nn.LayerNorm(config.d_model, eps=config.layernorm_eps)
        # §5.4 — residual dropout on each sub-layer output.
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)
        self.norm_position = config.norm_position

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, tgt_len, d_model) — decoder input so far.
            memory: (batch, src_len, d_model) — encoder output.
            tgt_mask: causal + padding mask for the decoder side.
            memory_mask: source padding mask for cross-attention.
        """
        if self.norm_position == "post":
            # 1. Masked self-attention sub-layer.
            sa = self.self_attn(x, x, x, tgt_mask)
            x = self.norm1(x + self.dropout1(sa))
            # 2. Encoder-decoder attention sub-layer — Q from decoder, K/V from memory.
            ca = self.cross_attn(x, memory, memory, memory_mask)
            x = self.norm2(x + self.dropout2(ca))
            # 3. FFN sub-layer.
            ff = self.ffn(x)
            x = self.norm3(x + self.dropout3(ff))
        else:
            a = self.norm1(x)
            x = x + self.dropout1(self.self_attn(a, a, a, tgt_mask))
            b = self.norm2(x)
            x = x + self.dropout2(self.cross_attn(b, memory, memory, memory_mask))
            c = self.norm3(x)
            x = x + self.dropout3(self.ffn(c))
        return x


# ---------------------------------------------------------------------------
# Stacks and full Transformer
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """§3.1 — stack of N=6 encoder layers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    """§3.1 — stack of N=6 decoder layers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return x


class Transformer(nn.Module):
    """§3 — full encoder-decoder Transformer.

    Pipeline:
        src_tokens -> embed + PE -> encoder -> memory
        tgt_tokens -> embed + PE -> decoder(memory) -> output_proj -> logits

    §3.4 — input embedding, output embedding, and pre-softmax linear share
    the same weight matrix when `tie_embeddings = True`.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        # §3.4 — token embeddings for source and target.
        # When tie_embeddings=True, we share a SINGLE embedding matrix between
        # the two input embedding layers and the output projection, as
        # described in §3.4. This requires a shared source+target vocabulary
        # (§5.1 EN-DE uses a shared BPE vocab).
        self.src_tok_emb = TokenEmbedding(config.vocab_size, config.d_model, config.scale_embeddings)
        if config.tie_embeddings:
            # Share the nn.Embedding module (same weight).
            self.tgt_tok_emb = self.src_tok_emb
        else:
            self.tgt_tok_emb = TokenEmbedding(
                config.vocab_size, config.d_model, config.scale_embeddings
            )

        # §3.5 — positional encoding added to the input embeddings at the
        # bottom of encoder and decoder stacks.
        if config.positional_encoding == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(config.d_model, config.max_len)
        else:
            self.pos_enc = LearnedPositionalEmbedding(config.max_len, config.d_model)

        # §5.4 — dropout applied to sums of embeddings and positional encodings.
        self.embedding_dropout = nn.Dropout(config.dropout)

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        # §3.4 — pre-softmax linear projection. If tie_embeddings, weights are
        # shared with the (source==target) token embedding matrix.
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            # Tie: output_proj.weight IS the embedding weight.
            self.output_proj.weight = self.src_tok_emb.embedding.weight

    # -- embedding helpers ----------------------------------------------------

    def _embed(self, tokens: torch.Tensor, is_source: bool) -> torch.Tensor:
        # (batch, seq_len) -> (batch, seq_len, d_model)
        emb = (self.src_tok_emb if is_source else self.tgt_tok_emb)(tokens)
        emb = self.pos_enc(emb)
        return self.embedding_dropout(emb)

    # -- top-level pieces -----------------------------------------------------

    def encode(
        self,
        src_tokens: torch.Tensor,
        src_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """src_tokens: (batch, src_len) -> memory: (batch, src_len, d_model)."""
        x = self._embed(src_tokens, is_source=True)
        return self.encoder(x, src_mask)

    def decode(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """tgt_tokens: (batch, tgt_len) -> hidden: (batch, tgt_len, d_model)."""
        x = self._embed(tgt_tokens, is_source=False)
        return self.decoder(x, memory, tgt_mask, memory_mask)

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full forward pass for training / scoring.

        Args:
            src_tokens: (batch, src_len) — source token IDs.
            tgt_tokens: (batch, tgt_len) — target token IDs (teacher forcing).
            src_mask: (batch, 1, 1, src_len) boolean — True=attend.
            tgt_mask: (batch, 1, tgt_len, tgt_len) boolean — causal ∧ padding.
            memory_mask: (batch, 1, 1, src_len) boolean — src padding mask
                         used by cross-attention.

        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        memory = self.encode(src_tokens, src_mask)
        hidden = self.decode(tgt_tokens, memory, tgt_mask, memory_mask)
        logits = self.output_proj(hidden)  # (batch, tgt_len, vocab_size)
        return logits

    # -- sizing ---------------------------------------------------------------

    def num_parameters(self) -> int:
        """Count parameters. Useful to verify against the paper's ~65M (base).

        Note: the exact paper number depends on vocab size and whether tying
        is counted once or twice; §6.1 reports ~65M for base and ~213M for big
        (EN-DE). Your number will match if vocab_size and tying match.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
