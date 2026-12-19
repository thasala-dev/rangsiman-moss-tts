"""Text -> (symbol ids, language ids) for the student model.

    fe = TextFrontend()
    ids, langs = fe("สวัสดีทุกคน วันนี้คุยเรื่อง AI", language="th")
"""
from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import symbols as S
from .normalize import Run, normalize

_EN_KEEP = re.compile(r"[a-z' ,.!?;:\-]")
_AR_KEEP = re.compile(r"[ء-غف-ْٰ ,.!?;:\-]")
_TH_KEEP = re.compile(r"[ก-ฺเ-๎ ,.!?;:\-]")


def _thai_words(text: str) -> list[str]:
    from pythainlp.tokenize import word_tokenize  # training/reference only; JS uses maximal matching
    return word_tokenize(text, engine="newmm", keep_whitespace=True)


@dataclass
class FrontendOutput:
    ids: list[int]
    langs: list[int]
    runs: list[Run] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(S.SYMBOLS[i] if i > S.EOS_ID else "" for i in self.ids)


TH_LEXICON = Path(__file__).resolve().parents[2] / "assets" / "frontend" / "th_lexicon.tsv"


@lru_cache(maxsize=1)
def load_th_lexicon(path: str = str(TH_LEXICON)) -> dict[str, list[str]]:
    """word -> phone symbols (see symbols.ipa_to_phones)."""
    lex: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w, _, ipa = line.partition("\t")
        phones = S.ipa_to_phones(ipa)
        if w and phones:
            lex[w] = phones
    return lex


class TextFrontend:
    """lexicon: normalizer abbreviation overrides. th_g2p: feed Thai words found in the pronunciation
    lexicon as phones (checkpoints with n_symbols > symbols.N_SYMBOLS_V1); g2p_dropout: training-time
    chance to keep a known word as graphemes, so the model still reads unknown words at runtime."""

    def __init__(self, lexicon: dict[str, str] | None = None, th_g2p: bool = False, g2p_dropout: float = 0.0,
                 seed: int | None = None, th_lexicon_path: str | None = None):
        self.lexicon = lexicon or {}
        self.th_lex = load_th_lexicon(th_lexicon_path or str(TH_LEXICON)) if th_g2p else {}
        self.g2p_dropout = g2p_dropout
        self.rng = random.Random(seed) if seed is not None else random  # DataLoader reseeds `random` per worker

    def _th_word(self, word: str) -> list[str]:
        phones = self.th_lex.get(word)
        if phones and not (self.g2p_dropout and self.rng.random() < self.g2p_dropout):
            return phones
        return list(word)

    # -- per-language grapheme streams
    def _th(self, text: str) -> list[str]:
        out: list[str] = []
        prev_word = ""
        for w in _thai_words(text):
            if w.isspace():
                out.append(S.SPACE)
                continue
            if w.strip() == "ๆ":              # mai yamok: repeat previous word
                w = prev_word
            elif "ๆ" in w:                    # "อื่นๆ" kept as one token by newmm
                base = w.replace("ๆ", "").strip()
                w = base + S.WB + base
            chars = [c for c in w if _TH_KEEP.match(c) or c == S.WB]
            if not chars:
                continue
            if out and out[-1] not in (S.SPACE, S.WB) and chars[0] not in S.PUNCT:
                out.append(S.WB)
            if self.th_lex:
                parts = "".join(chars).split(S.WB)
                for j, part in enumerate(parts):
                    if j:
                        out.append(S.WB)
                    out.extend(self._th_word(part) if part else [])
            else:
                out.extend(chars)
            if any("ก" <= c <= "๎" for c in chars):
                prev_word = "".join(chars)
        return out

    @staticmethod
    def _en(text: str) -> list[str]:
        text = unicodedata.normalize("NFKD", text.lower())
        return [c for c in text if _EN_KEEP.match(c)]

    @staticmethod
    def _ar(text: str) -> list[str]:
        return [c for c in text if _AR_KEEP.match(c)]

    def __call__(self, text: str, language: str = "th") -> FrontendOutput:
        if language not in S.LANG2ID:
            raise ValueError(f"language must be one of {S.LANGS}")
        runs = normalize(text, primary=language, lexicon=self.lexicon)
        syms: list[tuple[str, str]] = []
        for r in runs:
            chars = {"th": self._th, "en": self._en, "ar": self._ar}[r.lang](r.text)
            if syms and chars and syms[-1][0] != S.SPACE and chars[0] != S.SPACE:
                syms.append((S.SPACE, r.lang))   # script switch is a pause opportunity
            syms.extend((c, r.lang) for c in chars)
        # collapse repeated spaces, trim, drop space before punctuation
        cleaned: list[tuple[str, str]] = []
        for c, l in syms:
            if c == S.SPACE and (not cleaned or cleaned[-1][0] == S.SPACE):
                continue
            if c in S.PUNCT and cleaned and cleaned[-1][0] == S.SPACE:
                cleaned.pop()
            cleaned.append((c, l))
        while cleaned and cleaned[-1][0] == S.SPACE:
            cleaned.pop()
        lid = S.LANG2ID[language]
        ids = [S.BOS_ID] + [S.SYM2ID[c] for c, _ in cleaned] + [S.EOS_ID]
        langs = [lid] + [S.LANG2ID[l] for _, l in cleaned] + [lid]
        return FrontendOutput(ids, langs, runs)
