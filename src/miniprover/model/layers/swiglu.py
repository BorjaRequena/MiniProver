"""SwiGLU: the point-wise MLP.

SwiGLU(x) = (SiLU(xW_gate) * xW_up)W_down."""

import torch.nn.functional as F
from torch import Tensor, nn


class SwiGLU(nn.Module):
    """SwiGLU feed-forward layer."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SwiGLU layer to the input tensor.

        Args:
            x (Tensor): The input tensor with shape (batch_size, seq_len, d_model)
        Returns:
            Tensor: The output tensor with shape (batch_size, seq_len, d_model)
        """
        gate = F.silu(self.w_gate(x))
        return self.w_down(gate * self.w_up(x))
