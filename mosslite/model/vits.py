"""Student synthesizer: graphemes + per-token language ids -> 24 kHz waveform.

Preset voices only: a small table of learned speaker embeddings (n_speakers),
no reference encoder, so the model cannot clone arbitrary voices.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from . import commons
from .mas import maximum_path
from .modules import Encoder, Generator, LayerNorm, ResidualCouplingBlock, WN, remove_wn


@dataclass
class ModelConfig:
    n_symbols: int = 158
    n_langs: int = 3
    spec_channels: int = 513          # n_fft 1024 linear spectrogram
    inter_channels: int = 192
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 2
    n_layers: int = 6
    kernel_size: int = 3
    p_dropout: float = 0.1
    dp_filter: int = 256
    flow_layers: int = 4
    n_flows: int = 4
    post_layers: int = 16
    up_init_c: int = 512
    up_rates: list = field(default_factory=lambda: [8, 8])
    up_kernels: list = field(default_factory=lambda: [16, 16])
    rb_kernels: list = field(default_factory=lambda: [3, 7, 11])
    rb_dilations: list = field(default_factory=lambda: [[1, 3, 5], [1, 3, 5], [1, 3, 5]])
    istft_n_fft: int = 16
    istft_hop: int = 4
    segment_frames: int = 32
    n_speakers: int = 1               # >1 -> speaker embedding table + conditioning
    gin_channels: int = 256           # speaker embedding size (unused when n_speakers == 1)
    speakers: list = field(default_factory=list)  # names, index = speaker_id

    @property
    def gin(self) -> int:
        return self.gin_channels if self.n_speakers > 1 else 0

    def to_dict(self):
        return asdict(self)


class TextEncoder(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.hidden = c.hidden_channels
        self.emb = nn.Embedding(c.n_symbols, c.hidden_channels)
        self.lang = nn.Embedding(c.n_langs, c.hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, c.hidden_channels ** -0.5)
        nn.init.normal_(self.lang.weight, 0.0, c.hidden_channels ** -0.5)
        self.encoder = Encoder(c.hidden_channels, c.filter_channels, c.n_heads, c.n_layers,
                               c.kernel_size, c.p_dropout)
        self.proj = nn.Conv1d(c.hidden_channels, c.inter_channels * 2, 1)
        self.inter = c.inter_channels

    def forward(self, x, langs, x_lengths):
        h = (self.emb(x) + self.lang(langs)) * math.sqrt(self.hidden)
        h = h.transpose(1, 2)
        x_mask = commons.sequence_mask(x_lengths, x.size(1)).unsqueeze(1).to(h.dtype)
        h = self.encoder(h, x_mask)
        stats = self.proj(h) * x_mask
        m, logs = stats[:, :self.inter], stats[:, self.inter:]
        return h, m, logs, x_mask


class DurationPredictor(nn.Module):
    def __init__(self, in_c, filter_c, kernel_size=3, p_dropout=0.5, gin_channels=0):
        super().__init__()
        self.cond = nn.Conv1d(gin_channels, in_c, 1) if gin_channels else None
        self.c1 = nn.Conv1d(in_c, filter_c, kernel_size, padding=kernel_size // 2)
        self.n1 = LayerNorm(filter_c)
        self.c2 = nn.Conv1d(filter_c, filter_c, kernel_size, padding=kernel_size // 2)
        self.n2 = LayerNorm(filter_c)
        self.proj = nn.Conv1d(filter_c, 1, 1)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x, x_mask, g=None):
        if g is not None and self.cond is not None:
            x = x + self.cond(g)
        x = self.drop(self.n1(torch.relu(self.c1(x * x_mask))))
        x = self.drop(self.n2(torch.relu(self.c2(x * x_mask))))
        return self.proj(x * x_mask) * x_mask


class PosteriorEncoder(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.pre = nn.Conv1d(c.spec_channels, c.hidden_channels, 1)
        self.enc = WN(c.hidden_channels, 5, 1, c.post_layers, gin_channels=c.gin)
        self.proj = nn.Conv1d(c.hidden_channels, c.inter_channels * 2, 1)
        self.inter = c.inter_channels

    def forward(self, y, y_lengths, g=None):
        y_mask = commons.sequence_mask(y_lengths, y.size(2)).unsqueeze(1).to(y.dtype)
        h = self.enc(self.pre(y) * y_mask, y_mask, g=g)
        stats = self.proj(h) * y_mask
        m, logs = stats[:, :self.inter], stats[:, self.inter:]
        z = (m + torch.randn_like(m) * torch.exp(logs)) * y_mask
        return z, m, logs, y_mask


class Synthesizer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        self.enc_p = TextEncoder(c)
        self.dp = DurationPredictor(c.hidden_channels, c.dp_filter, gin_channels=c.gin)
        self.enc_q = PosteriorEncoder(c)
        self.flow = ResidualCouplingBlock(c.inter_channels, c.hidden_channels, 5, 1, c.flow_layers, c.n_flows,
                                          gin_channels=c.gin)
        self.dec = Generator(c.inter_channels, c.up_init_c, c.up_rates, c.up_kernels, c.rb_kernels,
                             c.rb_dilations, c.istft_n_fft, c.istft_hop, gin_channels=c.gin)
        self.emb_g = nn.Embedding(c.n_speakers, c.gin_channels) if c.gin else None

    def speaker(self, sid):
        """[B] speaker ids -> [B, gin, 1] conditioning (None for single-speaker)."""
        if self.emb_g is None:
            return None
        return self.emb_g(sid).unsqueeze(-1)

    @property
    def hop_length(self) -> int:
        return int(math.prod(self.cfg.up_rates)) * self.cfg.istft_hop

    # ------------------------------------------------------------- train
    def forward(self, x, x_lengths, langs, spec, spec_lengths, sid=None):
        g = self.speaker(sid) if sid is not None else None
        h, m_p, logs_p, x_mask = self.enc_p(x, langs, x_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(spec, spec_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)

        with torch.no_grad():
            s_p_sq_r = torch.exp(-2 * logs_p)
            nc1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
            nc2 = torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r)
            nc3 = torch.matmul(z_p.transpose(1, 2), m_p * s_p_sq_r)
            nc4 = torch.sum(-0.5 * (m_p ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = nc1 + nc2 + nc3 + nc4
            attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
            attn = maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach()

        w = attn.sum(2)
        logw_ = torch.log(w + 1e-6) * x_mask
        logw = self.dp(h.detach(), x_mask, g=g.detach() if g is not None else None)
        l_dur = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(z, spec_lengths, self.cfg.segment_frames)
        o = self.dec(z_slice, g=g)
        return o, l_dur.sum(), attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    # --------------------------------------------------------- inference
    def infer(self, x, x_lengths, langs, noise_scale=0.667, length_scale=1.0, max_frames: int | None = None,
              sid=None):
        g = self.speaker(sid) if sid is not None else None
        h, m_p, logs_p, x_mask = self.enc_p(x, langs, x_lengths)
        logw = self.dp(h, x_mask, g=g)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        if max_frames is not None:
            y_lengths = torch.clamp_max(y_lengths, max_frames)
        y_mask = commons.sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        return self.dec(z * y_mask, g=g), y_mask

    def prepare_for_export(self):
        remove_wn(self)
        self.eval()
        return self


class OnnxWrapper(nn.Module):
    """ONNX graph:  input_ids [1,T] int64, lang_ids [1,T] int64,
    scales [2] float32 = (noise_scale, length_scale),
    speaker_id [1] int64 (only when n_speakers > 1)  ->  audio [1, S] float32.
    'speed' = 1/length_scale. Pitch shift is done after synthesis by the runtime."""

    def __init__(self, model: Synthesizer):
        super().__init__()
        self.m = model
        self.m.enc_q = None  # training-only, drop from graph and weights

    def forward(self, input_ids, lang_ids, scales, speaker_id=None):
        x_lengths = torch.full((input_ids.size(0),), input_ids.size(1), dtype=torch.long)
        audio, _ = self.m.infer(input_ids, x_lengths, lang_ids, noise_scale=scales[0], length_scale=scales[1],
                                sid=speaker_id)
        return audio.squeeze(1)


def count_params(m: nn.Module, skip_prefixes=("enc_q",)) -> int:
    return sum(p.numel() for n, p in m.named_parameters() if not n.startswith(skip_prefixes))
