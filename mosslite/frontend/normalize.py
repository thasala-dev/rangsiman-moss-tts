"""Text normalization + script/language segmentation.

Pipeline (mirrors docs/PHASE1_RESEARCH.md section 7):
    raw text
      -> clean (unicode, digits, punctuation)
      -> user pronunciation lexicon (surface -> respelling, may switch script)
      -> abbreviations
      -> segment into language runs by script (th / en / ar)
      -> per-run verbalization (dates, times, phones, currency, %, ranges, numbers, acronyms)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import numbers as num

DATA = json.loads((Path(__file__).resolve().parents[2] / "assets" / "frontend"
                   / "abbreviations.json").read_text(encoding="utf-8"))


@dataclass
class Run:
    lang: str
    text: str


# ------------------------------------------------------------- cleaning
_DIGIT_MAP = {**{chr(0x0E50 + i): str(i) for i in range(10)},   # Thai
              **{chr(0x0660 + i): str(i) for i in range(10)},   # Arabic-Indic
              **{chr(0x06F0 + i): str(i) for i in range(10)}}   # Persian
_PUNCT_MAP = {"،": ",", "؛": ";", "؟": "?", "…": ".", "“": '"', "”": '"', "‘": "'", "’": "'",
              "–": "-", "—": " - ", "٫": ".", "٬": ",", "ـ": "", "ٱ": "ا", "ی": "ي", "ک": "ك",
              "​": "", "‌": "", "‍": "", "﻿": ""}
_QURANIC_MARKS = re.compile(r"[ؐ-ؚۖ-ۭ]")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(_DIGIT_MAP.get(c, _PUNCT_MAP.get(c, c)) for c in text)
    text = _QURANIC_MARKS.sub("", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 1,299 -> 1299
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------------- lexicon/abbr
def _replace_table(text: str, table: dict[str, str]) -> str:
    if not table:
        return text
    keys = sorted(table, key=len, reverse=True)
    pat = re.compile("|".join(re.escape(k) for k in keys))
    return pat.sub(lambda m: table[m.group(0)], text)


def apply_lexicon(text: str, lexicon: dict[str, str] | None) -> str:
    """User pronunciation dictionary. Keys match whole words for Latin, raw
    substrings for Thai/Arabic (no word spaces in Thai)."""
    if not lexicon:
        return text
    for k in sorted(lexicon, key=len, reverse=True):
        if re.fullmatch(r"[A-Za-z0-9 .'\-]+", k):
            text = re.sub(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", lexicon[k], text,
                          flags=re.IGNORECASE)
        else:
            text = text.replace(k, lexicon[k])
    return text


def expand_abbreviations(text: str) -> str:
    th = DATA["th"]["anywhere"]
    # Single-letter Thai abbreviations (จ. ต. ถ. ซ.) must not be glued to a
    # preceding Thai word, or "เสร็จ." would become "เสร็จังหวัด".
    short = {k: v for k, v in th.items() if len(k) <= 2}
    text = _replace_table(text, {k: v for k, v in th.items() if len(k) > 2})
    for k in short:
        text = re.sub(rf"(?<![฀-๿]){re.escape(k)}", short[k], text)
    text = _replace_table(text, DATA["ar"]["anywhere"])
    for k in sorted(DATA["en"]["anywhere"], key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z]){re.escape(k)}", DATA["en"]["anywhere"][k], text)
    return text


# ----------------------------------------------------------- segmenting
def script_of(ch: str) -> str | None:
    o = ord(ch)
    if 0x0E00 <= o <= 0x0E7F:
        return "th"
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
        return "ar"
    if ch.isascii() and ch.isalpha():
        return "en"
    if ch.isalpha():  # accented Latin etc.
        base = unicodedata.normalize("NFKD", ch)[0]
        return "en" if base.isascii() and base.isalpha() else None
    return None  # neutral: digits, punctuation, spaces, symbols


def segment(text: str, primary: str) -> list[Run]:
    """Split into runs of one script. Neutral characters (digits, symbols,
    spaces) join their neighbour's run; when the neighbours disagree the
    request's primary language wins."""
    labels = [script_of(c) for c in text]
    n = len(labels)
    resolved = list(labels)
    i = 0
    while i < n:
        if labels[i] is not None:
            i += 1
            continue
        j = i
        while j < n and labels[j] is None:
            j += 1
        prev_l = labels[i - 1] if i > 0 else None
        next_l = labels[j] if j < n else None
        span = text[i:j]
        if prev_l and next_l and prev_l != next_l:
            if span.strip() == "":
                fill = prev_l
            else:
                # digits between two scripts: primary language if it is a neighbour
                fill = primary if primary in (prev_l, next_l) else prev_l
        else:
            fill = prev_l or next_l or primary
        for k in range(i, j):
            resolved[k] = fill
        i = j
    runs: list[Run] = []
    for ch, lab in zip(text, resolved):
        if runs and runs[-1].lang == lab:
            runs[-1].text += ch
        else:
            runs.append(Run(lab, ch))
    # Leading/trailing spaces belong to neither language: keep them in place but
    # strip runs that are only whitespace into the previous run.
    merged: list[Run] = []
    for r in runs:
        if merged and r.text.strip() == "":
            merged[-1].text += r.text
        else:
            merged.append(r)
    return merged


# ---------------------------------------------------------- verbalizing
_MONTHS = {"th": DATA["th_months"], "en": DATA["en_months"], "ar": DATA["ar_months"]}


def _date(lang: str, d: int, m: int, y: int) -> str:
    if not (1 <= m <= 12 and 1 <= d <= 31):
        raise ValueError
    month = _MONTHS[lang][m - 1]
    if lang == "th":
        return f"{num.th_int(d)} {month} {num.th_int(y)}"
    if lang == "en":
        return f"{month} {num.en_ordinal(d)}, {num.en_year(y)}"
    return f"{num.ar_int(d)} {month} {num.ar_int(y)}"


def _time(lang: str, h: int, m: int) -> str:
    if lang == "th":
        return f"{num.th_int(h)}นาฬิกา" + (f"{num.th_int(m)}นาที" if m else "")
    if lang == "en":
        return f"{num.en_int(h)} " + ("o'clock" if m == 0 else
                                       ("oh " + num.en_int(m)) if m < 10 else num.en_int(m))
    return f"الساعة {num.ar_int(h)}" + (f" و{num.ar_int(m)} دقيقة" if m else "")


def _digits(lang: str, s: str) -> str:
    sep = "" if lang == "th" else " "
    return sep.join(num.number(c, lang) for c in s if c.isdigit())


def _sp(lang: str) -> str:
    return "" if lang == "th" else " "


def verbalize(run: Run) -> str:
    lang, t = run.lang, run.text
    sp = _sp(lang)
    after = DATA[lang]["after_number"]
    unit_alt = "|".join(re.escape(k) for k in sorted(after, key=len, reverse=True))

    # Phone numbers: 0xx-xxx-xxxx, 0x-xxx-xxxx, 0xxxxxxxxx
    t = re.sub(r"(?<!\d)0\d{1,2}-\d{3}-\d{3,4}(?!\d)|(?<!\d)0\d{8,9}(?!\d)",
               lambda m: " " + _digits(lang, m.group(0)) + " ", t)

    # Dates d/m/yyyy or d-m-yyyy (day-first, as used in TH/AR and most of the world)
    def date_sub(m):
        try:
            return _date(lang, int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return m.group(0)
    t = re.sub(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\d)", date_sub, t)

    # Thai house/document numbers 276/17 -> สองร้อยเจ็ดสิบหกทับสิบเจ็ด (dates were handled above)
    slash = {"th": "ทับ", "en": " slash ", "ar": " على "}[lang]
    t = re.sub(r"(?<![\d/])(\d+)/(\d+)(?![\d/])",
               lambda m: f"{num.number(m.group(1), lang)}{slash}{num.number(m.group(2), lang)}", t)

    # Times 14:30 / 14.30 น.
    t = re.sub(r"(?<!\d)(\d{1,2})[:.](\d{2})\s*น\.", lambda m: _time("th", int(m.group(1)), int(m.group(2))), t)
    t = re.sub(r"(?<![\d.])(\d{1,2}):(\d{2})(?![\d:])",
               lambda m: _time(lang, int(m.group(1)), int(m.group(2)))
               if int(m.group(1)) < 24 and int(m.group(2)) < 60 else m.group(0), t)

    # Currency prefix: $5, ฿1299
    for sym, names in DATA["currency_prefix"].items():
        t = re.sub(rf"{re.escape(sym)}\s?(\d+(?:\.\d+)?)",
                   lambda m: f" {num.number(m.group(1), lang)}{sp}{names[lang]} ", t)

    # English ordinals 1st 2nd 3rd 4th
    if lang == "en":
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: num.en_ordinal(int(m.group(1))), t)

    # Ranges 1-5 -> 1 to 5
    to = {"th": "ถึง", "en": " to ", "ar": " إلى "}[lang]
    t = re.sub(r"(?<![\d.])(\d+(?:\.\d+)?)\s?-\s?(\d+(?:\.\d+)?)(?![\d.])",
               lambda m: f"{num.number(m.group(1), lang)}{to}{num.number(m.group(2), lang)}", t)

    # Number + unit
    if unit_alt:
        t = re.sub(rf"(-?\d+(?:\.\d+)?)\s?({unit_alt})(?![A-Za-z฀-๿؀-ۿ])",
                   lambda m: f"{num.number(m.group(1), lang)}{sp}{after[m.group(2)]}", t)

    # English years read as years when they look like years
    if lang == "en":
        t = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b", lambda m: num.en_year(int(m.group(1))), t)

    # Remaining numbers
    t = re.sub(r"-?\d+(?:\.\d+)?", lambda m: (" " if lang != "th" else "")
               + num.number(m.group(0), lang) + (" " if lang != "th" else ""), t)

    if lang == "en":
        t = _en_acronyms(t)
    return re.sub(r"\s+", " ", t)


_LETTERS = DATA["en_letter_names"]
_AS_WORDS = set(DATA["en_acronyms_as_words"])


def _en_acronyms(t: str) -> str:
    def sub(m):
        w = m.group(0)
        if w in _AS_WORDS:
            return w
        if len(w) <= 4 or not re.search(r"[AEIOU]", w):
            return " ".join(_LETTERS[c.lower()] for c in w)
        return w
    # all-caps tokens of 2+ letters (also plural "GPUs")
    t = re.sub(r"\b[A-Z]{2,}(?=s\b)", lambda m: sub(m) + "'", t)
    return re.sub(r"\b[A-Z]{2,}\b", sub, t)


def normalize(text: str, primary: str = "th", lexicon: dict[str, str] | None = None) -> list[Run]:
    text = clean(text)
    text = apply_lexicon(text, lexicon)
    text = expand_abbreviations(text)
    runs = segment(text, primary)
    out = []
    for r in runs:
        v = verbalize(r)
        if v.strip():
            out.append(Run(r.lang, v))
    return out
