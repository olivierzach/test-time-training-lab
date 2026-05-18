from __future__ import annotations

import torch
from rich.console import Console

from ttt_lab.fast_weights.linear_fast_weight import LinearFastWeight


def main() -> None:
    console = Console()
    torch.manual_seed(0)

    d_k = 8
    d_v = 8
    T = 5

    fw = LinearFastWeight(d_k=d_k, d_v=d_v, lr=1.0)
    W0 = fw.init(dtype=torch.float32)

    # Toy K/V sequence
    K = torch.randn(T, d_k)
    V = torch.randn(T, d_v)

    # Show equivalence: rank-1 update == SGD on dot-product loss
    W = W0.clone()
    console.rule("Dot-product objective (rank-1 update)")
    for t in range(T):
        k = K[t]
        v = V[t]

        v_hat_before = fw.predict(W, k)
        loss = fw.dot_product_loss(v_hat_before, v)

        W_next = fw.sgd_step_dot_product(W, k, v)

        # Compare to explicit rank-1 update
        W_rank1 = W + torch.outer(v, k)
        max_diff = (W_next - W_rank1).abs().max().item()

        console.print(
            {
                "t": t,
                "loss": float(loss.item()),
                "max_diff_sgd_vs_rank1": max_diff,
            }
        )
        W = W_next

    console.rule("Decode: query with a new key")
    q = torch.randn(d_k)
    out = fw.predict(W, q)
    console.print({"q_norm": float(q.norm().item()), "out_norm": float(out.norm().item())})

    console.rule("L2 objective (more standard regression-style)")
    W = W0.clone()
    fw2 = LinearFastWeight(d_k=d_k, d_v=d_v, lr=0.1)
    for t in range(T):
        k = K[t]
        v = V[t]
        v_hat_before = fw2.predict(W, k)
        l2 = 0.5 * (v_hat_before - v).pow(2).sum()
        W = fw2.sgd_step_l2(W, k, v)
        console.print({"t": t, "l2": float(l2.item())})


if __name__ == "__main__":
    main()
