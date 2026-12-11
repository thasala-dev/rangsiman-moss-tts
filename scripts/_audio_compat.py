"""torchaudio>=2.9 routes torchaudio.load through torchcodec (needs FFmpeg libs).
The MOSS processors call torchaudio.load for reference audio, so replace it with
a soundfile-based loader with the same (wav[C,T], sr) contract."""
import soundfile as sf
import torch
import torchaudio


def _load(path, *args, **kwargs):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(wav.T.copy()), sr


torchaudio.load = _load
