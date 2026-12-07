"""RMSNorm layer.

Normalize the input by the root mean square of the elements (and an epsilon for stability).

RMSNorm(x) = x * g / sqrt(E[x^2] + eps)."""

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """RMSNorm layer."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """Apply the RMSNorm layer to the input tensor.

        Args:
            x (Tensor): The input tensor with shape (batch_size, seq_len, d_model)
        Returns:
            Tensor: The output tensor with shape (batch_size, seq_len, d_model)
        """
        xf = x.float()  # upcast for sensitive compute
        norm = torch.sqrt(self.eps + torch.mean(xf**2, dim=-1, keepdim=True))
        return (xf * self.weight / norm).to(x.dtype)
