from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from rich.console import Console
from transformers import get_cosine_schedule_with_warmup

from ttt_lab.config import TrainConfig
from ttt_lab.data import iter_blocks, load_tokenizer, load_wikitext, tokenize_texts
from ttt_lab.models.ttt_transformer import TTTTransformer, TTTTransformerConfig


def set_seed(seed: int) -> np.random.Generator:
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--out", type=str, default=None, help="output dir (overrides config)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--no-fast-weights", action="store_true")
    p.add_argument("--ttt-chunk", type=int, default=None)
    p.add_argument("--ttt-lr", type=float, default=None)
    p.add_argument("--ttt-objective", type=str, choices=["dot", "l2"], default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)

    return p.parse_args()


@torch.no_grad()
def eval_loss(model, ids: np.ndarray, block_size: int, batch_size: int, device, ttt_chunk: int) -> float:
    model.eval()
    rng = np.random.default_rng(1234)
    it = iter_blocks(ids, block_size=block_size, batch_size=batch_size, device=device, rng=rng)
    losses = []
    for _ in range(50):
        batch = next(it)
        x = batch[:, :-1]
        y = batch[:, 1:]
        logits = model(x, ttt_chunk=ttt_chunk)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    console = Console()
    args = parse_args()

    cfg = TrainConfig()
    if args.out is not None:
        cfg.out_dir = args.out
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.block_size is not None:
        cfg.block_size = args.block_size
    if args.window is not None:
        cfg.window = args.window
    if args.no_fast_weights:
        cfg.use_fast_weights = False
    if args.ttt_chunk is not None:
        cfg.ttt_chunk = args.ttt_chunk
    if args.ttt_lr is not None:
        cfg.ttt_lr = args.ttt_lr
    if args.ttt_objective is not None:
        cfg.ttt_objective = args.ttt_objective
    if args.lr is not None:
        cfg.lr = args.lr
    if args.seed is not None:
        cfg.seed = args.seed

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(gradient_accumulation_steps=cfg.grad_accum)
    device = accelerator.device

    rng = set_seed(cfg.seed)

    console.print(f"Loading tokenizer {cfg.tokenizer}...")
    tok = load_tokenizer(cfg.tokenizer)

    console.print("Loading dataset...")
    train_texts = load_wikitext(cfg.dataset_config, split="train")
    val_texts = load_wikitext(cfg.dataset_config, split="validation")

    train_stream = tokenize_texts(tok, train_texts)
    val_stream = tokenize_texts(tok, val_texts)

    model_cfg = TTTTransformerConfig(
        vocab_size=tok.vocab_size,
        block_size=cfg.block_size,
        d_model=cfg.d_model,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
        window=cfg.window,
        use_fast_weights=cfg.use_fast_weights,
        ttt_lr=cfg.ttt_lr,
        ttt_objective=cfg.ttt_objective,
    )
    model = TTTTransformer(model_cfg)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=cfg.max_steps,
    )

    model, opt, sched = accelerator.prepare(model, opt, sched)

    # Save config
    if accelerator.is_main_process:
        (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train_it = iter_blocks(
        train_stream.input_ids,
        block_size=cfg.block_size,
        batch_size=cfg.batch_size,
        device=device,
        rng=rng,
    )

    console.print("Training...")
    for step in range(1, cfg.max_steps + 1):
        batch = next(train_it)
        x = batch[:, :-1]
        y = batch[:, 1:]

        with accelerator.accumulate(model):
            logits = model(x, ttt_chunk=cfg.ttt_chunk)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            accelerator.backward(loss)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if accelerator.is_main_process and step % cfg.log_every == 0:
            ppl = math.exp(min(20, loss.item()))
            console.print(
                {
                    "step": step,
                    "loss": float(loss.item()),
                    "ppl": float(ppl),
                    "lr": float(sched.get_last_lr()[0]),
                    "ttt": bool(cfg.use_fast_weights),
                    "ttt_chunk": cfg.ttt_chunk,
                    "window": cfg.window,
                }
            )

        if accelerator.is_main_process and step % cfg.eval_every == 0:
            raw_model = accelerator.unwrap_model(model)
            vloss = eval_loss(
                raw_model,
                val_stream.input_ids,
                block_size=cfg.block_size,
                batch_size=min(16, cfg.batch_size),
                device=device,
                ttt_chunk=cfg.ttt_chunk,
            )
            console.print({"step": step, "val_loss": vloss, "val_ppl": float(math.exp(min(20, vloss)))})

        if accelerator.is_main_process and step % cfg.save_every == 0:
            raw_model = accelerator.unwrap_model(model)
            ckpt = {
                "model": raw_model.state_dict(),
                "model_cfg": asdict(model_cfg),
                "tokenizer": cfg.tokenizer,
                "step": step,
            }
            torch.save(ckpt, out_dir / f"ckpt_step{step}.pt")

    if accelerator.is_main_process:
        console.print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
