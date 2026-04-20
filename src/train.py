"""Minimal training example.

For a type-(a) "new architecture" paper, scope rules say training support
should be a minimal forward+backward example — NOT a full pipeline. This
file sets up:

    - Model / loss / optimizer from the paper-specified hyperparameters.
    - A single training step on random tokens (no dataset required).

To train on real WMT data, replace the random-batch block with a DataLoader
built from `src.data.ParallelCorpus` + `build_collate_fn`, and loop until
`total_steps` is reached. That scaffolding is intentionally omitted here;
see REPRODUCTION_NOTES.md for why.
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.loss import LabelSmoothedCrossEntropy
from src.model import ModelConfig, Transformer
from src.schedule import NoamLR, build_adam
from src.utils import combine_masks, load_config, make_causal_mask, make_padding_mask


def build_model(cfg: dict) -> Transformer:
    m = cfg["model"]
    config = ModelConfig(
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        d_ff=m["d_ff"],
        n_layers=m["n_layers"],
        dropout=m["dropout"],
        attention_dropout=m["attention_dropout"],
        vocab_size=m["vocab_size"],
        max_len=m["max_len"],
        norm_position=m["norm_position"],
        positional_encoding=m["positional_encoding"],
        layernorm_eps=m["layernorm_eps"],
        tie_embeddings=m["tie_embeddings"],
        scale_embeddings=m["scale_embeddings"],
        linear_bias=m["linear_bias"],
    )
    return Transformer(config)


def one_training_step(
    model: Transformer,
    criterion: LabelSmoothedCrossEntropy,
    optimizer: torch.optim.Optimizer,
    scheduler: NoamLR,
    src: torch.Tensor,      # (B, src_len)
    tgt_in: torch.Tensor,   # (B, tgt_len)
    tgt_out: torch.Tensor,  # (B, tgt_len)
    pad_id: int,
) -> float:
    """Run one teacher-forced training step; return the scalar loss value."""
    device = next(model.parameters()).device

    # Build masks. §3.2.3 — mask pads and (for decoder) future positions.
    src_mask = make_padding_mask(src, pad_id)           # (B, 1, 1, src_len)
    tgt_pad_mask = make_padding_mask(tgt_in, pad_id)    # (B, 1, 1, tgt_len)
    tgt_causal = make_causal_mask(tgt_in.size(1), device=device)  # (1, 1, L, L)
    tgt_mask = combine_masks(tgt_pad_mask, tgt_causal)  # broadcastable to (B, 1, L, L)
    memory_mask = src_mask

    optimizer.zero_grad(set_to_none=True)
    logits = model(src, tgt_in, src_mask=src_mask, tgt_mask=tgt_mask, memory_mask=memory_mask)
    loss = criterion(logits, tgt_out)
    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.item()


def main() -> None:
    """Demo: build the base Transformer and run one step on random tokens."""
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")

    torch.manual_seed(0)
    device = torch.device(cfg["training"]["device"])

    model = build_model(cfg).to(device)
    criterion = LabelSmoothedCrossEntropy(
        vocab_size=cfg["model"]["vocab_size"],
        smoothing=cfg["training"]["label_smoothing"],   # §5.4 — 0.1
        pad_id=cfg["data"]["pad_id"],
    ).to(device)
    optimizer = build_adam(
        model,
        betas=tuple(cfg["optim"]["adam_betas"]),        # §5.3 — (0.9, 0.98)
        eps=cfg["optim"]["adam_eps"],                   # §5.3 — 1e-9
    )
    scheduler = NoamLR(
        optimizer,
        d_model=cfg["model"]["d_model"],
        warmup_steps=cfg["optim"]["warmup_steps"],      # §5.3 — 4000
    )

    # Random tokens — stand-in for a real batch. Shape follows config's
    # sentence-count batching (NOT the §5.1 token-count batching).
    B = cfg["training"]["batch_size_sentences"]
    vocab = cfg["model"]["vocab_size"]
    pad_id = cfg["data"]["pad_id"]
    src_len, tgt_len = 20, 22
    src = torch.randint(low=4, high=vocab, size=(B, src_len), device=device)
    tgt_in = torch.randint(low=4, high=vocab, size=(B, tgt_len), device=device)
    tgt_out = torch.randint(low=4, high=vocab, size=(B, tgt_len), device=device)

    loss_val = one_training_step(model, criterion, optimizer, scheduler, src, tgt_in, tgt_out, pad_id)
    print(f"one training step — loss = {loss_val:.4f}, next lr = {scheduler.current_lr:.2e}")
    print(f"parameters: {model.num_parameters():,}")


if __name__ == "__main__":
    main()
