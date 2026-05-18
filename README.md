# test-time-training-lab

A small **learning repo** for *test-time training / fast-weights* ideas (in the spirit of the talk you linked: https://www.youtube.com/watch?v=m5WMfwg8Ay8).

## What this repo is

- Minimal, hackable PyTorch code that demonstrates the core equivalence:
  - certain “RNN / linear attention” updates are **one step of gradient descent** on an *online objective* (fast weights).
- A place to add experiments incrementally:
  - different online losses (dot-product vs L2),
  - different optimizers (SGD vs momentum/Adam/MuON-style),
  - chunked updates vs per-token updates,
  - local window attention + long-memory module.

## Quickstart

### 1) Create env

Using `uv` (recommended):

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or plain pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run the demo

```bash
python -m ttt_lab.demos.fast_weights_linear_attention
```

This demo:
- builds a toy K/V sequence,
- updates a fast-weight matrix with an online objective,
- shows the match between the closed-form “rank-1 update” and a gradient step.

## Repo layout

- `ttt_lab/`
  - `fast_weights/` core modules
  - `demos/` runnable scripts
- `notes/` short markdown notes you can expand as you learn

## Training (real, not toy)

There is a small-but-real training harness that lets you compare:
- a local-window Transformer baseline (no fast weights), vs
- the same model augmented with a **fast-weights / test-time-training (TTT)** module updated online in **chunks**.

Run (example):

```bash
python -m ttt_lab.train --out runs/wikitext2_ttt --max-steps 2000 --batch-size 16 --block-size 256 --window 256 --ttt-chunk 256 --ttt-lr 0.25 --ttt-objective dot
```

Baseline (no fast weights):

```bash
python -m ttt_lab.train --out runs/wikitext2_base --max-steps 2000 --batch-size 16 --block-size 256 --window 256 --no-fast-weights
```

Notes:
- This uses **WikiText-2** via HuggingFace `datasets` and a GPT-2 tokenizer.
- You can sweep `--window` and `--ttt-chunk` to explore the local-vs-memory tradeoff.

## Next steps (suggested)

1. Add per-position loss curves ("does loss keep dropping with position?")
2. Swap the fast-weight module from linear `W` to an MLP (3-layer GLU) + better optimizers.
3. Add a retrieval benchmark (e.g. ruler-style synthetic) for controlled evaluation.

---

If you tell me what you want this to become (toy demos vs a real training harness), I’ll extend the scaffold accordingly (configs, logging, Hydra, tests, etc.).
