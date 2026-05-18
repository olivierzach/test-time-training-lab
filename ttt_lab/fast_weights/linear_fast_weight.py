from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LinearFastWeight:
    """A minimal fast-weight memory: a single linear map W (d_k -> d_v).

    You can interpret this as the "state" of a linear-attention-like RNN.

    We use an online objective that trains W so that W k_t ~= v_t.
    """

    d_k: int
    d_v: int
    lr: float = 1.0

    def init(self, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((self.d_v, self.d_k), device=device, dtype=dtype)

    def predict(self, W: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Forward pass: v_hat = W k."""
        return W @ k

    def dot_product_loss(self, v_hat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Online loss used in the talk: L = - <v, v_hat>.

        NOTE: This is *not* a squared error; it's an alignment objective.
        """
        return -(v * v_hat).sum()

    def sgd_step_dot_product(self, W: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """One SGD step on L = -<v, Wk> w.r.t. W.

        dL/dW = - v k^T
        W <- W - lr * dL/dW = W + lr * v k^T

        This matches the classic rank-1 update used in (unnormalized) linear attention.
        """
        return W + self.lr * torch.outer(v, k)

    def sgd_step_l2(self, W: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """One SGD step on L = 0.5 ||Wk - v||^2.

        dL/dW = (Wk - v) k^T
        """
        v_hat = self.predict(W, k)
        grad = torch.outer((v_hat - v), k)
        return W - self.lr * grad
