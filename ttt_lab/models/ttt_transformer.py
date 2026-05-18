from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones((T, T), device=device, dtype=torch.bool))


class LocalCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float, window: int):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.window = window

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B,T,3C)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)  # (B,H,T,D)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B,H,T,T)

        # Causal + optional local window
        mask = causal_mask(T, x.device)
        if self.window and self.window > 0 and self.window < T:
            idx = torch.arange(T, device=x.device)
            local = (idx[None, :] - idx[:, None]) >= -(self.window - 1)
            mask = mask & local

        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)

        y = att @ v  # (B,H,T,D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FastWeightsLinear(nn.Module):
    """Fast-weights memory module updated online in chunks.

    This is deliberately simple: a single matrix W per batch element.

    Update objectives:
      - dot: L = -<v, Wk>  => W <- W + lr * v k^T
      - l2:  L = 0.5||Wk - v||^2  => SGD step

    Usage:
      - Given token embeddings x, we project to (k,v) and update W on chunk tokens.
      - For each token we read out y = W q.

    This is a *tooling scaffold*; you can swap this for an MLP fast-weight module later.
    """

    def __init__(self, d_model: int, lr: float = 0.25, objective: str = "dot"):
        super().__init__()
        self.d = d_model
        self.lr = lr
        assert objective in {"dot", "l2"}
        self.objective = objective

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def init_state(self, B: int, device, dtype) -> torch.Tensor:
        return torch.zeros((B, self.d, self.d), device=device, dtype=dtype)

    def update_state(self, W: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Update W using a *chunk* of (k,v).

        k,v: (B, S, D)
        W: (B, D, D)
        """
        B, S, D = k.shape
        assert D == self.d

        if self.objective == "dot":
            # W <- W + lr * sum_s v_s k_s^T
            # batch outer products: (B,S,D)T x (B,S,D) -> (B,D,D)
            delta = torch.einsum("bsd,bse->bde", v, k)
            return W + self.lr * delta

        # L2 objective: do one SGD step on 0.5||Wk - v||^2 aggregated across S
        # grad = sum_s (Wk_s - v_s) k_s^T
        v_hat = torch.einsum("bde,bsd->bse", W, k)
        resid = v_hat - v
        grad = torch.einsum("bsd,bse->bde", resid, k)
        return W - self.lr * grad

    def forward(self, x: torch.Tensor, ttt_chunk: int) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        W = self.init_state(B, x.device, x.dtype)
        out = torch.empty_like(x)

        # Process left-to-right in chunks.
        for s in range(0, T, ttt_chunk):
            e = min(T, s + ttt_chunk)
            # Readout for this chunk using current W
            q_chunk = q[:, s:e, :]
            y = torch.einsum("bde,bsd->bse", W, q_chunk)
            out[:, s:e, :] = y

            # Update W using (k,v) from this chunk
            W = self.update_state(W, k[:, s:e, :], v[:, s:e, :])

        return self.out_proj(out)


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float, window: int, use_fast_weights: bool, ttt_lr: float, ttt_objective: str):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = LocalCausalSelfAttention(d_model, n_head, dropout, window)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

        self.use_fast_weights = use_fast_weights
        self.ln_fw = nn.LayerNorm(d_model)
        self.fw = FastWeightsLinear(d_model, lr=ttt_lr, objective=ttt_objective) if use_fast_weights else None

    def forward(self, x: torch.Tensor, ttt_chunk: int) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        if self.use_fast_weights and self.fw is not None:
            x = x + self.fw(self.ln_fw(x), ttt_chunk=ttt_chunk)
        x = x + self.mlp(self.ln2(x))
        return x


@dataclass
class TTTTransformerConfig:
    vocab_size: int
    block_size: int
    d_model: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1
    window: int = 256
    use_fast_weights: bool = True
    ttt_lr: float = 0.25
    ttt_objective: str = "dot"


class TTTTransformer(nn.Module):
    def __init__(self, cfg: TTTTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.block_size, cfg.d_model))
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                Block(
                    d_model=cfg.d_model,
                    n_head=cfg.n_head,
                    dropout=cfg.dropout,
                    window=cfg.window,
                    use_fast_weights=cfg.use_fast_weights,
                    ttt_lr=cfg.ttt_lr,
                    ttt_objective=cfg.ttt_objective,
                )
                for _ in range(cfg.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, idx: torch.Tensor, ttt_chunk: int) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.cfg.block_size
        x = self.tok_emb(idx) + self.pos_emb[:, :T, :]
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x, ttt_chunk=ttt_chunk)
        x = self.ln_f(x)
        return self.head(x)
