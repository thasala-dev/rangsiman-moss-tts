"""Dataset: JSONL filelist, one utterance per line:
    {"wav": "path.wav", "text": "...", "lang": "th", "speaker": "f_soft"}   (speaker optional)
Paths are relative to the filelist's directory unless absolute.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from . import audio as A
from .frontend.frontend import TextFrontend


class TTSDataset(Dataset):
    def __init__(self, filelist: str, frontend: TextFrontend | None = None, max_seconds: float = 15.0,
                 cache_dir: str | None = None, speakers: list[str] | None = None):
        root = Path(filelist).resolve().parent
        self.fe = frontend or TextFrontend()
        self.resample_text = self.fe.g2p_dropout > 0  # new grapheme/phone mix every time an item is read
        self.items = []
        for line in Path(filelist).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            wav = Path(r["wav"])
            r["wav"] = str(wav if wav.is_absolute() else root / wav)
            out = self.fe(r["text"], r["lang"])
            r["ids"], r["langs"] = out.ids, out.langs
            self.items.append(r)
        # speaker table: given (resume / fixed order) or sorted names found in the filelist
        self.speakers = list(speakers) if speakers else sorted({r.get("speaker", "default") for r in self.items})
        sp_index = {n: i for i, n in enumerate(self.speakers)}
        for r in self.items:
            r["sid"] = sp_index[r.get("speaker", "default")]
        self.max_samples = int(max_seconds * A.SR)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.items)

    def _audio(self, path: str):
        cache = self.cache_dir / (Path(path).stem + ".pt") if self.cache_dir else None
        if cache and cache.exists():
            return torch.load(cache)
        wav = torch.from_numpy(A.load_wav(path))[: self.max_samples]
        wav = wav[: (wav.numel() // A.HOP) * A.HOP]
        spec = A.linear_spec(wav.unsqueeze(0))[0]
        if cache:
            torch.save((wav, spec), cache)
        return wav, spec

    def __getitem__(self, i):
        r = self.items[i]
        wav, spec = self._audio(r["wav"])
        ids, langs = r["ids"], r["langs"]
        if self.resample_text:
            out = self.fe(r["text"], r["lang"])
            ids, langs = out.ids, out.langs
        return (torch.tensor(ids), torch.tensor(langs), spec, wav, r["sid"])


def collate(batch):
    batch = sorted(batch, key=lambda b: b[2].size(1), reverse=True)
    B = len(batch)
    tx = max(b[0].numel() for b in batch)
    ty = max(b[2].size(1) for b in batch)
    ids = torch.zeros(B, tx, dtype=torch.long)
    langs = torch.zeros(B, tx, dtype=torch.long)
    spec = torch.zeros(B, batch[0][2].size(0), ty)
    wav = torch.zeros(B, 1, ty * 256)
    x_len, y_len = torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.long)
    sid = torch.tensor([b[4] for b in batch], dtype=torch.long)
    for i, (x, l, s, w, _) in enumerate(batch):
        ids[i, :x.numel()] = x
        langs[i, :l.numel()] = l
        spec[i, :, :s.size(1)] = s
        wav[i, 0, :w.numel()] = w
        x_len[i], y_len[i] = x.numel(), s.size(1)
    return ids, x_len, langs, spec, y_len, wav, sid


class BucketSampler(torch.utils.data.Sampler):
    """Batches of similar length to limit padding."""

    def __init__(self, ds: TTSDataset, batch_size: int, seed: int = 0):
        self.ds, self.bs, self.seed, self.epoch = ds, batch_size, seed, 0
        self.lengths = [len(r["ids"]) for r in ds.items]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        idx = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.random())
        batches = [idx[i:i + self.bs] for i in range(0, len(idx), self.bs)]
        rng.shuffle(batches)
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs
