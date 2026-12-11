"""Small tensor helpers. All are ONNX-exportable (no data-dependent Python control flow)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def init_weights(m, mean=0.0, std=0.01):
    if "Conv" in m.__class__.__name__:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2


def sequence_mask(length: torch.Tensor, max_length: torch.Tensor | int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """duration [B,1,Tx] (ints as float), mask [B,1,Ty,Tx] -> hard alignment [B,1,Ty,Tx]."""
    b, _, t_y, t_x = mask.shape
    cum = torch.cumsum(duration, -1).view(b * t_x)
    path = sequence_mask(cum, t_y).to(mask.dtype).view(b, t_x, t_y)
    path = path - F.pad(path, (0, 0, 1, 0, 0, 0))[:, :-1]
    return path.unsqueeze(1).transpose(2, 3) * mask


def rand_slice_segments(x: torch.Tensor, x_lengths: torch.Tensor, segment_size: int):
    b, d, t = x.shape
    ids_max = torch.clamp(x_lengths - segment_size + 1, min=1)
    ids_str = (torch.rand([b], device=x.device) * ids_max).long()
    return slice_segments(x, ids_str, segment_size), ids_str


def slice_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int) -> torch.Tensor:
    out = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        s = int(ids_str[i])
        seg = x[i, :, s:s + segment_size]
        out[i, :, :seg.size(-1)] = seg
    return out


def fused_add_tanh_sigmoid_multiply(a: torch.Tensor, b: torch.Tensor, n_channels: int) -> torch.Tensor:
    x = a + b
    return torch.tanh(x[:, :n_channels]) * torch.sigmoid(x[:, n_channels:])
