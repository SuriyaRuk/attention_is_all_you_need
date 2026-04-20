"""Dataset SKELETON for WMT-style parallel corpora.

§5.1 describes training on WMT 2014 EN-DE (~4.5M pairs, ~37k shared BPE
tokens) and EN-FR (36M, ~32k word-pieces). The paper does not specify which
BPE/word-piece toolchain. This file does NOT download or tokenize data —
it is an interface scaffold. Plug in your own tokenizer (e.g. sentencepiece).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class ParallelExample:
    """One source-target pair of already-tokenized integer sequences.

    Does NOT include BOS / EOS — add those in `collate_fn` based on your
    training convention (§5 does not fix a specific BOS/EOS placement).
    """
    src_ids: List[int]
    tgt_ids: List[int]


class ParallelCorpus(Dataset):
    """Minimal Dataset for parallel text.

    Expected usage:
        1. You tokenize your data separately (sentencepiece, subword-nmt, ...).
        2. Write one tokenized sequence per line as space-separated integers.
        3. Point `src_path` and `tgt_path` at the matching files.

    No data is downloaded; no real preprocessing is performed.
    """

    def __init__(self, src_path: str | Path, tgt_path: str | Path) -> None:
        super().__init__()
        self.src_lines = self._read_int_lines(src_path)
        self.tgt_lines = self._read_int_lines(tgt_path)
        if len(self.src_lines) != len(self.tgt_lines):
            raise ValueError(
                f"src/tgt line count mismatch: {len(self.src_lines)} vs {len(self.tgt_lines)}"
            )

    @staticmethod
    def _read_int_lines(path: str | Path) -> List[List[int]]:
        out: List[List[int]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out.append([int(tok) for tok in line.split()])
        return out

    def __len__(self) -> int:
        return len(self.src_lines)

    def __getitem__(self, idx: int) -> ParallelExample:
        return ParallelExample(src_ids=self.src_lines[idx], tgt_ids=self.tgt_lines[idx])


def build_collate_fn(
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> Callable[[Sequence[ParallelExample]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a `collate_fn` for DataLoader.

    Returns a callable that packs a list of `ParallelExample` into:
        src:      (batch, src_len)          — padded src ids.
        tgt_in:   (batch, tgt_len)          — BOS + tgt_ids,        right-padded.
        tgt_out:  (batch, tgt_len)          — tgt_ids + EOS,        right-padded.

    The (tgt_in, tgt_out) shift-by-one convention is standard teacher forcing.
    The paper does not prescribe BOS / EOS placement explicitly (§5.1); this
    is an [UNSPECIFIED] implementation choice — users may deviate.
    """

    def _pad(seqs: List[List[int]], pad: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_len), pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    def collate(batch: Sequence[ParallelExample]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_list = [ex.src_ids for ex in batch]
        tgt_in_list = [[bos_id] + ex.tgt_ids for ex in batch]
        tgt_out_list = [ex.tgt_ids + [eos_id] for ex in batch]

        src = _pad(src_list, pad_id)
        tgt_in = _pad(tgt_in_list, pad_id)
        tgt_out = _pad(tgt_out_list, pad_id)
        return src, tgt_in, tgt_out

    return collate
