from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    # Data
    dataset: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    text_field: str = "text"

    # Tokenization
    tokenizer: str = "gpt2"  # HF tokenizer name
    block_size: int = 256

    # Optimization
    lr: float = 3e-4
    weight_decay: float = 0.1
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 2000
    warmup_steps: int = 100

    # Model
    d_model: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1

    # Local attention / context
    window: int = 256  # local causal window (0 => full causal attention)

    # Fast-weights / TTT
    use_fast_weights: bool = True
    ttt_chunk: int = 256  # update fast weights every N tokens
    ttt_lr: float = 0.25
    ttt_objective: str = "dot"  # dot | l2

    # Runtime
    seed: int = 0
    device: str = "auto"
    log_every: int = 20
    eval_every: int = 200
    save_every: int = 500
    out_dir: str = "runs/ttt"
