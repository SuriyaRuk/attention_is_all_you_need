# Reproduction Notes: Attention Is All You Need

> This document records every implementation choice, whether it was specified by the paper,
> and what alternatives exist. If you're reproducing this paper, **read this first.**

---

## Paper

- **Title:** Attention Is All You Need
- **Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin
- **Year:** 2017 (NeurIPS)
- **ArXiv:** https://arxiv.org/abs/1706.03762
- **Official code (authors'):** https://github.com/tensorflow/tensor2tensor (TensorFlow)
- **Canonical PyTorch reference (community):** http://nlp.seas.harvard.edu/2018/04/03/attention.html

---

## What this implements

The full Transformer encoder-decoder architecture (§3) — multi-head scaled dot-product attention, position-wise feed-forward networks, sinusoidal positional encoding, weight-tied embeddings with √d_model scaling — together with the training-side components needed to run it: label-smoothed cross-entropy (§5.4), Adam with (β_1, β_2, ε) = (0.9, 0.98, 10⁻⁹), and the inverse-square-root LR schedule with 4000-step warmup (§5.3, Eq. 5). Defaults follow the **base model** hyperparameters in Table 3.

---

## Verified against

- [x] Paper equations: Eq. 1 (scaled dot-product), Eq. 2 (multi-head), Eq. 3 (FFN), Eq. 4 (positional encoding), Eq. 5 (LR schedule).
- [x] Paper Table 3 base hyperparameters (d_model=512, d_ff=2048, h=8, N=6, P_drop=0.1, ε_ls=0.1).
- [x] Consistency with Harvard NLP's "Annotated Transformer" PyTorch walkthrough.
- [ ] Official TensorFlow code (tensor2tensor) — referenced for one specific item (attention-weight dropout); not line-by-line matched.
- [ ] End-to-end WMT 2014 BLEU reproduction — out of scope for this minimal scaffold.

---

## Unspecified choices

Every implementation choice that the paper does not explicitly specify.

| Component | Our Choice | Alternatives | Paper Quote (if partial) | Section |
|-----------|-----------|--------------|--------------------------|---------|
| LayerNorm epsilon | 1e-6 | 1e-5 (PyTorch default), 1e-8 | — | — |
| Linear layer bias | `bias=True` (PyTorch default) | `bias=False` (modern transformers) | — | — |
| Weight initialization | PyTorch defaults | Xavier uniform (common for transformers); N(0, 0.02) | — | — |
| Attention-weight dropout | `p=0.1` ([FROM_OFFICIAL_CODE]) | Skip entirely | Paper §5.4 only mentions "residual dropout" | §5.4 |
| Max sequence length (PE buffer) | 5000 | Any sufficient bound | — | — |
| Weight decay | 0.0 | 0.01 (modern default) | — | — |
| Gradient clipping | None | clip-by-norm 1.0 | — | — |
| Mixed precision | FP32 | FP16/BF16 (not available in 2017) | — | — |
| Random seed | Not fixed (call `torch.manual_seed` yourself) | Any | — | — |
| BPE/word-piece toolkit | User-provided (sentencepiece, subword-nmt) | — | "byte-pair encoding" | §5.1 |
| BLEU implementation | sacrebleu | multi-bleu.perl, NLTK | "BLEU" | §6.1 |
| BOS / EOS placement in target sequences | BOS prepended to `tgt_in`, EOS appended to `tgt_out` | Other conventions | — | — |
| Checkpoint averaging | Not implemented | Avg last 5 (base) / 20 (big) | "averaging the last 5 / 20 checkpoints" | §6.1 |
| Beam search | Not implemented (greedy decode only) | Beam size 4, α=0.6 | "beam size of 4 and length penalty α = 0.6" | §6.1 |

---

## Known deviations

| Deviation | Paper says | We do | Reason |
|-----------|-----------|-------|--------|
| Batching | ~25000 src + 25000 tgt tokens per batch (§5.1) | Sentence-count batching in the demo | Token-count batching adds complexity that is orthogonal to the architectural contribution. Skeleton lets users plug it in. |
| Training scale | 8×P100, 100k steps (base) | Single-device, not driven to convergence | Out of scope for a minimal scaffold. |
| Full WMT pipeline | WMT 2014 EN-DE / EN-FR | Random-token demo batch in `train.py` | Dataset downloading/tokenization is orthogonal to the architecture and left to the user. |
| Pre-norm option | Paper specifies post-norm: `LayerNorm(x + Sublayer(x))` | Default is post-norm; a `norm_position: "pre"` toggle exists | Pre-norm is not in the paper but is the dominant modern variant; we expose it explicitly. |

---

## Expected results

What the paper reports (§6.1) for main results:

| Metric | Paper's number | Dataset | Conditions |
|--------|---------------|---------|------------|
| BLEU | 27.3 | WMT 2014 EN-DE, newstest2014 | Transformer (base), single model, beam 4, α=0.6 |
| BLEU | 28.4 | WMT 2014 EN-DE, newstest2014 | Transformer (big), single model |
| BLEU | 38.1 | WMT 2014 EN-FR, newstest2014 | Transformer (base), single model |
| BLEU | 41.8 | WMT 2014 EN-FR, newstest2014 | Transformer (big), single model |
| Parameters | ~65M | — | Base model |
| Parameters | ~213M | — | Big model |

**Note:** Reproducing the exact numbers requires: correct tokenizer / vocabulary, token-count batching, 100k / 300k steps, checkpoint averaging (5 / 20), beam search (4, α=0.6), and the specific WMT 2014 preprocessing. Small deviations are normal; large gaps usually indicate an unspecified choice was resolved incorrectly.

---

## Debugging tips

Common failure modes when reproducing this paper:

1. **Scaling by √d_model instead of √d_k in attention**: The scale in Eq. 1 is `1/√d_k` where `d_k = d_model/h`. This is the single most common bug; check the `MultiHeadAttention` forward pass.
2. **Forgetting to scale embeddings by √d_model** (§3.4): Symptoms are slow training and lower BLEU. Without the scale, the embedding magnitudes are much smaller than the positional encodings, which reduces effective signal.
3. **Missing √d_model scale AND sinusoidal PE together**: Produces an odd-looking loss curve (loss barely moves in early steps) — the PE dominates the token signal.
4. **Using lower-case `nn.CrossEntropyLoss` without label smoothing**: Label smoothing (§5.4, ε_ls=0.1) is not in PyTorch's default `CrossEntropyLoss` until 1.10+; if you omit it you'll see slightly lower BLEU even with otherwise correct code. Our `LabelSmoothedCrossEntropy` handles this explicitly.
5. **Post-norm + no warmup = divergence**: The paper's post-norm Transformer *requires* the warmup schedule (§5.3, Eq. 5). If you drop warmup or set `warmup_steps` too small, training diverges. Pre-norm does not need warmup but is not what the paper used.
6. **Causal mask off-by-one**: The decoder self-attention causal mask should be **lower-triangular including the diagonal** (a position attends to itself and earlier). Off-by-one either leaks the current target token or excludes the current position entirely.
7. **Attention-weight dropout placement**: If included, it goes on the softmax weights *before* the V matmul. Placing it after `W_o` is effectively just residual dropout twice.
8. **Weight tying + output bias**: If you tie embeddings (§3.4), the pre-softmax linear should have `bias=False`. A learned bias partially undoes the tying.

---

## Scope decisions

### Implemented
- Full Transformer architecture (encoder, decoder, multi-head attention, FFN, sinusoidal PE) — core contribution (§3).
- Label-smoothed cross-entropy — §5.4.
- Adam optimizer + inverse-sqrt warmup LR schedule — §5.3.
- Padding and causal masks — §3.2.3.
- Minimal single-step training example — to demonstrate the architecture (per type-(a) scope rules).
- Greedy decoding — to verify encode/decode integration.

### Intentionally excluded
- **Beam search with length penalty** (§6.1): Inference technique; the paper's contribution is the architecture, not the decoder.
- **Baseline models** (RNN / CNN from §6.1 Table 2): Out of scope per scope_enforcement guardrail.
- **Ablation variants** (Table 3 rows A–E): We implement the "base" config; ablations are not the contribution.
- **Distributed / multi-GPU training** (§5.2): Environment detail, not contribution.
- **Checkpoint averaging** (§6.1): Post-hoc utility.
- **WMT 2014 data pipeline**: Dataset download/preprocessing is orthogonal to the architecture.

### Needed for full reproduction (not included)
- WMT 2014 EN-DE / EN-FR parallel corpus with standard splits.
- Shared BPE / word-piece tokenizer (~37k / ~32k vocab) — use sentencepiece or subword-nmt.
- Token-count batching (§5.1 — approx. 25000 source + 25000 target tokens per batch).
- 100k / 300k training steps on 8 GPUs (§5.2).
- Checkpoint averaging (last 5 / last 20).
- Beam search decoder with beam=4, length penalty α=0.6, max_len = src_len + 50 (§6.1).

---

## References

Papers referenced by this implementation:
- **[30] Press & Wolf (2017)** "Using the Output Embedding to Improve Language Models" — source for weight tying mentioned in §3.4.
- **[36] Szegedy et al. (2016)** "Rethinking the Inception Architecture for Computer Vision" — source for label smoothing mentioned in §5.4.
- **Ba, Kiros, Hinton (2016)** "Layer Normalization" — source for LayerNorm used in §3.1.
