"""
models/convlstm.py
ConvLSTM cell and multi-layer ConvLSTM module.

Used to process a sequence of spatial feature maps over time so the model can
learn how fire spreads across successive hourly snapshots.

Architecture:
    Input:  (batch, time_steps, channels, H, W)
    Output: last hidden state (batch, hidden_channels, H, W)
            or all hidden states (batch, time_steps, hidden_channels, H, W)

Reference:
    Shi et al. (2015) "Convolutional LSTM Network: A Machine Learning
    Approach for Precipitation Nowcasting"
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell.

    Replaces all FC operations in a standard LSTM with convolutions,
    preserving spatial structure across time steps.

    Args:
        input_dim:    Number of channels in the input tensor.
        hidden_dim:   Number of channels in the hidden/cell states.
        kernel_size:  Convolutional kernel size (same padding is used).
        bias:         Whether to add bias to convolutions.
    """

    def __init__(
        self,
        input_dim:   int,
        hidden_dim:  int,
        kernel_size: int = 3,
        bias:        bool = True,
    ):
        super().__init__()
        self.hidden_dim  = hidden_dim
        padding = kernel_size // 2

        # Fused convolution: input + hidden → all four gates in one pass
        # Output channels: 4 × hidden_dim  (i, f, o, g)
        self.conv = nn.Conv2d(
            in_channels  = input_dim + hidden_dim,
            out_channels = 4 * hidden_dim,
            kernel_size  = kernel_size,
            padding      = padding,
            bias         = bias,
        )
        nn.init.xavier_uniform_(self.conv.weight)

    # ------------------------------------------------------------------
    def forward(
        self,
        x:     torch.Tensor,               # (B, C_in, H, W)
        state: tuple[torch.Tensor, torch.Tensor],   # (h, c)  each (B, hidden, H, W)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state

        combined = torch.cat([x, h], dim=1)   # (B, C_in + hidden, H, W)
        gates    = self.conv(combined)         # (B, 4*hidden, H, W)

        i, f, o, g = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)

        return h_new, c_new

    # ------------------------------------------------------------------
    def init_hidden(
        self, batch_size: int, height: int, width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        return zeros, zeros.clone()


# ─────────────────────────────────────────────────────────────────────────────


class ConvLSTM(nn.Module):
    """
    Multi-layer ConvLSTM module.

    Processes a temporal sequence of spatial feature maps.

    Args:
        input_dim:         Channels in the input sequence.
        hidden_dims:       List of hidden channel counts per layer.
        kernel_size:       Kernel size (shared across all layers).
        return_all_layers: If True, return all layers' outputs.
                           If False (default), return only the last layer.
    """

    def __init__(
        self,
        input_dim:         int,
        hidden_dims:       list[int],
        kernel_size:       int = 3,
        return_all_layers: bool = False,
    ):
        super().__init__()
        self.hidden_dims       = hidden_dims
        self.return_all_layers = return_all_layers
        n_layers = len(hidden_dims)

        cells = []
        for i in range(n_layers):
            in_dim = input_dim if i == 0 else hidden_dims[i - 1]
            cells.append(ConvLSTMCell(in_dim, hidden_dims[i], kernel_size))
        self.cells = nn.ModuleList(cells)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,                              # (B, T, C, H, W)
        hidden_state: list | None = None,
    ) -> tuple[torch.Tensor, list[tuple]]:
        """
        Args:
            x:            Input sequence (B, T, C, H, W).
            hidden_state: Optional list of (h, c) for each layer.

        Returns:
            last_output:  Final hidden state of the last layer  (B, hidden_dim[-1], H, W)
                          OR all-layer outputs if return_all_layers=True.
            layer_states: List of final (h, c) states per layer.
        """
        B, T, C, H, W = x.shape
        device = x.device

        if hidden_state is None:
            hidden_state = [
                cell.init_hidden(B, H, W, device)
                for cell in self.cells
            ]

        layer_outputs = []   # accumulates (T, B, hidden, H, W) per layer

        current_input = x    # (B, T, C, H, W)

        for layer_idx, cell in enumerate(self.cells):
            h, c = hidden_state[layer_idx]
            step_outputs = []

            for t in range(T):
                h, c = cell(current_input[:, t], (h, c))
                step_outputs.append(h)             # (B, hidden, H, W)

            # Stack along time dim → (B, T, hidden, H, W)
            layer_out = torch.stack(step_outputs, dim=1)
            layer_outputs.append(layer_out)
            current_input = layer_out              # feed into next layer
            hidden_state[layer_idx] = (h, c)

        if self.return_all_layers:
            return layer_outputs, hidden_state

        # Default: return only the last time step of the last layer
        last_output = layer_outputs[-1][:, -1]    # (B, hidden_dim[-1], H, W)
        return last_output, hidden_state
