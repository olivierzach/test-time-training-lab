from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer


@dataclass
class TokenizedStream:
    input_ids: np.ndarray


def load_tokenizer(name: str):
    # We use GPT-2 tokenizer by default. Its built-in model_max_length is often 1024,
    # but here we're training our own small model, so we disable that warning.
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    tok.model_max_length = 10**9
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_wikitext(config: str, split: str = "train") -> list[str]:
    ds = load_dataset("wikitext", config, split=split)
    # Keep non-empty lines
    return [t for t in ds["text"] if isinstance(t, str) and t.strip()]


def tokenize_texts(tokenizer, texts: list[str]) -> TokenizedStream:
    enc = tokenizer("\n\n".join(texts), return_tensors=None)
    ids = np.array(enc["input_ids"], dtype=np.int64)
    return TokenizedStream(input_ids=ids)


def iter_blocks(
    ids: np.ndarray,
    block_size: int,
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator,
) -> Iterator[torch.Tensor]:
    """Random blocks for next-token LM.

    Returns input_ids shaped (B, block_size+1) so you can do x = [:, :-1], y = [:, 1:].
    """

    n = len(ids)
    assert n > block_size + 1

    while True:
        starts = rng.integers(0, n - (block_size + 1), size=(batch_size,))
        batch = np.stack([ids[s : s + block_size + 1] for s in starts], axis=0)
        yield torch.from_numpy(batch).to(device)
