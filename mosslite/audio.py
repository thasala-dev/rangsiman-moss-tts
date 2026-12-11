"""Audio features. 24 kHz mono, hop 256 (93.75 frames/s)."""
from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 24000
N_FFT = 1024
HOP = 256
WIN = 1024
N_MELS = 80
FMIN, FMAX = 0.0, 12000.0


def load_wav(path: str, sr: int = SR) -> np.ndarray:
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)                                   # stereo teacher output -> mono
    if file_sr != sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr, res_type="soxr_hq")
    peak = np.abs(wav).max()
    if peak > 0.99:
        wav = wav / peak * 0.95
    return wav


@lru_cache(maxsize=8)
def _mel_basis(device: str) -> torch.Tensor:
    m = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return torch.from_numpy(m).float().to(device)


def _stft_mag(y: torch.Tensor) -> torch.Tensor:
    """y [B, S] -> |STFT| [B, N_FFT//2+1, frames], reflect-padded so frames = S // HOP."""
    pad = (N_FFT - HOP) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    win = torch.hann_window(WIN, device=y.device)
    spec = torch.stft(y, N_FFT, HOP, WIN, window=win, center=False, return_complex=True)
    return torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-9)


def linear_spec(y: torch.Tensor) -> torch.Tensor:
    return _stft_mag(y)


def mel_spec(y: torch.Tensor) -> torch.Tensor:
    mag = _stft_mag(y)
    mel = torch.matmul(_mel_basis(str(y.device)), mag)
    return torch.log(torch.clamp(mel, min=1e-5))


def spec_to_mel(spec: torch.Tensor) -> torch.Tensor:
    mel = torch.matmul(_mel_basis(str(spec.device)), spec)
    return torch.log(torch.clamp(mel, min=1e-5))
