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

## Next steps (suggested)

1. Add a **chunked** updater (update W every B tokens) and compare to per-token.
2. Add a tiny **language modeling** toy task (character-level) and measure per-position loss curves.
3. Add an MLP fast-weight module (3-layer GLU style) and compare to linear.

---

If you tell me what you want this to become (toy demos vs a real training harness), I’ll extend the scaffold accordingly (configs, logging, Hydra, tests, etc.).
