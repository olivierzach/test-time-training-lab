# Video notes (m5WMfwg8Ay8): Long context modeling through test-time training

Key idea: reinterpret certain RNN / linear-attention updates as **online optimization** of a **fast-weight** module.

## Fast weights view

- Maintain a fast parameter/state `W_t` (e.g. a linear layer, MLP, etc.).
- At each step (token, or chunk), do:
  1) **update** `W` by one (or a few) gradient steps on an online objective
  2) **read out** by a forward pass through `W` for queries

### Linear attention as SGD

For a linear fast weight matrix `W` and key/value vectors `k, v`:

- Prediction: `v_hat = W k`
- Online objective: `L = - <v, v_hat> = - v^T W k`
- Gradient: `∂L/∂W = - v k^T`
- SGD update: `W <- W + lr * v k^T`

This is exactly the rank-1 update used in unnormalized linear attention.

## Why chunked updates?

The talk argues chunking (mini-batching the test-time update) can improve GPU utilization:

- matrix-matrix ops are what tensor cores want
- higher arithmetic intensity
- more parallelism along the sequence-length dimension

Tradeoff: you sacrifice per-token recurrence depth for parallelism; this can hurt domains with strong token-level causality (language).

## Where to go next in this repo

- Implement chunked updates + compare to per-token.
- Add a small character-level LM to reproduce the "per-position loss" curves.
- Try different optimizers for the fast-weight updates.
