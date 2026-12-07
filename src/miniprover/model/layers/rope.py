"""Rotary positional embedding layer.

Divide the space into 2D sub-spaces that are rotated at different angular speeds.
The angular speeds theta_i are defined as theta_i = base ** (-2i / d_head).
Inputs are rotated according to their position by an angle position * theta_i.
"""

import torch
from torch import Tensor, nn


class RoPE(nn.Module):
    """Rotary positional embedding layer."""

    def __init__(self, base: float = 10_000.0) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: Tensor, input_pos: Tensor | None = None) -> Tensor:
        """Apply the RoPE embedding to the input tensor (typically Q or K).

        It pairs consecutive dimensions as (i, i+1), not head halves (i, i+d_head/2).

        Args:
            x (Tensor): The input tensor with shape (batch_size, n_heads, seq_len, d_head)
            input_pos (Tensor, optional): The position of each element in the sequence
                with shape (batch_size, seq_len) or (seq_len,)
        Returns:
            Tensor: The output tensor with shape (batch_size, n_heads, seq_len, d_head)
        """
        x_complex = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))

        input_pos = torch.arange(x.shape[-2], device=x.device) if input_pos is None else input_pos
        freq_cis = self._compute_freq_cis(x.shape[-1], input_pos)  # [batch_size, seq_len, d_head/2]

        x_complex = x_complex * freq_cis.unsqueeze(-3)  # [batch_size, n_heads, seq_len, d_head/2]
        return torch.view_as_real(x_complex).flatten(-2).to(x.dtype)

    def _compute_freq_cis(self, d_head: int, positions: Tensor) -> Tensor:
        """Pre compute the rotation angles for all positions and frequencies."""
        exponents = torch.arange(0, d_head, step=2, device=positions.device).float() / d_head
        freqs = self.base ** (-exponents)
        # Angles can have shape(seq_len, d_head/2) or (batch_size, seq_len, d_head/2)
        angles = positions[..., None] * freqs
        freq_cis = torch.polar(torch.ones_like(angles), angles)  # exp(i·angle)
        return freq_cis
