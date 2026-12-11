"""Sanity check on the GPU: codec encode->decode of a voice reference must stay
intelligible (on Apple MPS it did not). Prints Whisper's transcript."""
import sys
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _audio_compat  # noqa: F401,E402

p = AutoProcessor.from_pretrained(str(ROOT / "models/MOSS-TTS-Local-Transformer-v1.5"), trust_remote_code=True,
                                  codec_path=str(ROOT / "models/MOSS-Audio-Tokenizer-v2"))
p.audio_tokenizer = p.audio_tokenizer.to("cuda")
ref = ROOT / "voices/selected/rin.wav"
codes = p.encode_audios_from_path([str(ref)])
wav = p.decode_audio_codes(codes)[0].float().cpu().numpy()
wav = wav.T if wav.ndim == 2 else wav
out = ROOT / "data/codec_roundtrip_cuda.wav"
out.parent.mkdir(exist_ok=True)
sf.write(out, wav, int(p.model_config.sampling_rate))
from faster_whisper import WhisperModel  # noqa: E402
segs, _ = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8").transcribe(str(out), language="en")
print("codec roundtrip on CUDA ->", "".join(s.text for s in segs).strip())
print("expected: Hello, and welcome. Today I will guide you through a few simple steps ...")
