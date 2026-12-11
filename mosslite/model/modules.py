"""Building blocks for the student (VITS-family, written for this project;
design follows VITS, Kim et al. 2021, and iSTFTNet / MB-iSTFT-VITS)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils import parametrize

from .commons import fused_add_tanh_sigmoid_multiply, get_padding, init_weights

LRELU_SLOPE = 0.1


def remove_wn(module: nn.Module) -> None:
    for m in module.modules():
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight")


class LayerNorm(nn.Module):
    """Channel LayerNorm for [B, C, T]."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


# ------------------------------------------------------------ transformer
class MultiHeadAttention(nn.Module):
    """Self-attention with windowed relative position embeddings (VITS style)."""

    def __init__(self, channels: int, n_heads: int, p_dropout: float = 0.0, window_size: int = 4):
        super().__init__()
        assert channels % n_heads == 0
        self.n_heads, self.k = n_heads, channels // n_heads
        self.window_size = window_size
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(p_dropout)
        rel_std = self.k ** -0.5
        self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k) * rel_std)
        self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k) * rel_std)
        for c in (self.conv_q, self.conv_k, self.conv_v):
            nn.init.xavier_uniform_(c.weight)

    def _rel_emb(self, emb, length):
        pad = torch.clamp(length - (self.window_size + 1), min=0)
        start = torch.clamp((self.window_size + 1) - length, min=0)
        padded = F.pad(emb, (0, 0, pad, pad))
        return padded[:, start:start + 2 * length - 1]

    @staticmethod
    def _rel_to_abs(x):
        b, h, l, _ = x.size()
        x = F.pad(x, (0, 1))
        x = x.view(b, h, l * 2 * l)
        x = F.pad(x, (0, l - 1))
        return x.view(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1:]

    @staticmethod
    def _abs_to_rel(x):
        b, h, l, _ = x.size()
        x = F.pad(x, (0, l - 1))
        x = x.view(b, h, l * l + l * (l - 1))
        x = F.pad(x, (l, 0))
        return x.view(b, h, l, 2 * l)[:, :, :, 1:]

    def forward(self, x, attn_mask):
        b, d, t = x.shape
        q = self.conv_q(x).view(b, self.n_heads, self.k, t).transpose(2, 3)
        k = self.conv_k(x).view(b, self.n_heads, self.k, t).transpose(2, 3)
        v = self.conv_v(x).view(b, self.n_heads, self.k, t).transpose(2, 3)
        q = q / math.sqrt(self.k)
        scores = torch.matmul(q, k.transpose(-2, -1))
        rel_k = self._rel_emb(self.emb_rel_k, torch.tensor(t) if not torch.is_tensor(t) else t)
        scores = scores + self._rel_to_abs(torch.matmul(q, rel_k.unsqueeze(0).transpose(-2, -1)))
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        p = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(p, v)
        rel_v = self._rel_emb(self.emb_rel_v, torch.tensor(t) if not torch.is_tensor(t) else t)
        out = out + torch.matmul(self._abs_to_rel(p), rel_v.unsqueeze(0))
        out = out.transpose(2, 3).contiguous().view(b, d, t)
        return self.conv_o(out)


class FFN(nn.Module):
    def __init__(self, in_c, out_c, filter_c, kernel_size, p_dropout=0.0):
        super().__init__()
        self.conv_1 = nn.Conv1d(in_c, filter_c, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_c, out_c, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = torch.relu(self.conv_1(x * x_mask))
        return self.conv_2(self.drop(x) * x_mask) * x_mask


class Encoder(nn.Module):
    def __init__(self, hidden, filter_c, n_heads, n_layers, kernel_size=3, p_dropout=0.1):
        super().__init__()
        self.attn = nn.ModuleList([MultiHeadAttention(hidden, n_heads, p_dropout) for _ in range(n_layers)])
        self.norm1 = nn.ModuleList([LayerNorm(hidden) for _ in range(n_layers)])
        self.ffn = nn.ModuleList([FFN(hidden, hidden, filter_c, kernel_size, p_dropout) for _ in range(n_layers)])
        self.norm2 = nn.ModuleList([LayerNorm(hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for a, n1, f, n2 in zip(self.attn, self.norm1, self.ffn, self.norm2):
            x = n1(x + self.drop(a(x, attn_mask)))
            x = n2(x + self.drop(f(x, x_mask)))
        return x * x_mask


# -------------------------------------------------------------- WaveNet
class WN(nn.Module):
    def __init__(self, hidden, kernel_size, dilation_rate, n_layers, gin_channels=0, p_dropout=0.0):
        super().__init__()
        self.hidden, self.n_layers = hidden, n_layers
        self.in_layers, self.res_skip = nn.ModuleList(), nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)
        self.cond = weight_norm(nn.Conv1d(gin_channels, 2 * hidden * n_layers, 1)) if gin_channels else None
        for i in range(n_layers):
            d = dilation_rate ** i
            self.in_layers.append(weight_norm(nn.Conv1d(hidden, 2 * hidden, kernel_size, dilation=d,
                                                        padding=(kernel_size * d - d) // 2)))
            out = 2 * hidden if i < n_layers - 1 else hidden
            self.res_skip.append(weight_norm(nn.Conv1d(hidden, out, 1)))

    def forward(self, x, x_mask, g=None):
        output = torch.zeros_like(x)
        if g is not None and self.cond is not None:
            g = self.cond(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            g_l = g[:, i * 2 * self.hidden:(i + 1) * 2 * self.hidden] if g is not None else torch.zeros_like(x_in)
            acts = self.drop(fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden))
            rs = self.res_skip[i](acts)
            if i < self.n_layers - 1:
                x = (x + rs[:, :self.hidden]) * x_mask
                output = output + rs[:, self.hidden:]
            else:
                output = output + rs
        return output * x_mask


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels, hidden, kernel_size, dilation_rate, n_layers, gin_channels=0):
        super().__init__()
        self.half = channels // 2
        self.pre = nn.Conv1d(self.half, hidden, 1)
        self.enc = WN(hidden, kernel_size, dilation_rate, n_layers, gin_channels)
        self.post = nn.Conv1d(hidden, self.half, 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = x[:, :self.half], x[:, self.half:]
        m = self.post(self.enc(self.pre(x0) * x_mask, x_mask, g)) * x_mask
        if not reverse:
            return torch.cat([x0, m + x1 * x_mask], 1)
        return torch.cat([x0, (x1 - m) * x_mask], 1)


class Flip(nn.Module):
    def forward(self, x, *args, **kwargs):
        return torch.flip(x, [1])


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels, hidden, kernel_size, dilation_rate, n_layers, n_flows=4, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(ResidualCouplingLayer(channels, hidden, kernel_size, dilation_rate, n_layers,
                                                    gin_channels))
            self.flows.append(Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        flows = self.flows if not reverse else reversed(self.flows)
        for f in flows:
            x = f(x, x_mask, g=g, reverse=reverse)
        return x


# ------------------------------------------------------------ generator
class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d,
                                                           padding=get_padding(kernel_size, d))) for d in dilation])
        self.convs2 = nn.ModuleList([weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1,
                                                           padding=get_padding(kernel_size, 1))) for _ in dilation])
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c2(F.leaky_relu(c1(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE))
            x = xt + x
        return x


class ConvISTFT(nn.Module):
    """Inverse STFT as a fixed ConvTranspose1d, so the graph exports to ONNX
    (opset 17 has STFT but no ISTFT) and runs on ORT Web/Mobile."""

    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        n_bins = n_fft // 2 + 1
        win = torch.hann_window(n_fft, periodic=True)
        t = torch.arange(n_fft).float()
        k = torch.arange(n_bins).float()
        ang = 2 * math.pi * k[:, None] * t[None, :] / n_fft          # [bins, n_fft]
        scale = torch.full((n_bins, 1), 2.0)
        scale[0] = 1.0
        if n_fft % 2 == 0:
            scale[-1] = 1.0
        real = (scale * torch.cos(ang)) * win / n_fft
        imag = (-scale * torch.sin(ang)) * win / n_fft
        self.register_buffer("basis", torch.cat([real, imag], 0).unsqueeze(1))  # [2*bins, 1, n_fft]
        # Steady-state overlap-add normaliser: sum_k w^2[n + k*hop] (constant for
        # Hann when hop divides n_fft). Edges are trimmed by the centre padding.
        assert n_fft % hop == 0, "hop must divide n_fft"
        wsq = win ** 2
        self.register_buffer("win_norm", (1.0 / wsq.view(-1, hop).sum(0).mean()).reshape(1))

    def forward(self, mag, phase):
        real, imag = mag * torch.cos(phase), mag * torch.sin(phase)
        y = F.conv_transpose1d(torch.cat([real, imag], 1), self.basis, stride=self.hop)
        pad = self.n_fft // 2
        return y[:, :, pad:-pad] * self.win_norm


class Generator(nn.Module):
    """HiFi-GAN style upsampler with an iSTFT head (iSTFTNet). Upsampling
    total * istft_hop == frame hop."""

    def __init__(self, in_c, up_init_c, up_rates, up_kernels, rb_kernels, rb_dilations,
                 istft_n_fft=16, istft_hop=4, gin_channels=0):
        super().__init__()
        self.pre = nn.Conv1d(in_c, up_init_c, 7, 1, padding=3)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        ch = up_init_c
        for u, k in zip(up_rates, up_kernels):
            self.ups.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, k, u, padding=(k - u) // 2)))
            ch //= 2
            for rk, rd in zip(rb_kernels, rb_dilations):
                self.resblocks.append(ResBlock(ch, rk, rd))
        self.n_rb = len(rb_kernels)
        self.ups.apply(init_weights)
        self.n_bins = istft_n_fft // 2 + 1
        self.post = weight_norm(nn.Conv1d(ch, 2 * self.n_bins, 7, 1, padding=3))
        self.post.apply(init_weights)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.istft = ConvISTFT(istft_n_fft, istft_hop)
        self.cond = nn.Conv1d(gin_channels, up_init_c, 1) if gin_channels else None

    def forward(self, x, g=None):
        x = self.pre(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(g)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            xs = 0
            for j in range(self.n_rb):
                xs = xs + self.resblocks[i * self.n_rb + j](x)
            x = xs / self.n_rb
        x = self.reflection_pad(F.leaky_relu(x))
        x = self.post(x)
        mag = torch.exp(x[:, :self.n_bins].clamp(max=10.0))
        phase = math.pi * torch.sin(x[:, self.n_bins:])
        return self.istft(mag, phase)
