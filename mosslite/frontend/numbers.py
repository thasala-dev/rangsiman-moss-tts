"""Number verbalization for Thai, English and Arabic (no external deps, so the
logic ports directly to JS/Kotlin/Swift)."""
from __future__ import annotations

# ----------------------------------------------------------------- Thai
_TH_DIGIT = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
_TH_POS = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"]


def _th_below_million(n: int) -> str:
    """0 < n < 1_000_000, with the เอ็ด / ยี่ / สิบ rules."""
    digits = [int(d) for d in str(n)][::-1]
    out = []
    for pos in range(len(digits) - 1, -1, -1):
        d = digits[pos]
        if d == 0:
            continue
        if pos == 1:
            word = {1: "", 2: "ยี่"}.get(d, _TH_DIGIT[d]) + "สิบ"
        elif pos == 0 and d == 1 and len(digits) > 1 and any(digits[1:]):
            word = "เอ็ด"
        else:
            word = _TH_DIGIT[d] + _TH_POS[pos]
        out.append(word)
    return "".join(out)


def th_int(n: int) -> str:
    if n < 0:
        return "ลบ" + th_int(-n)
    if n == 0:
        return _TH_DIGIT[0]
    parts = []
    while n:
        parts.append(n % 1_000_000)
        n //= 1_000_000
    words = ""
    for i in range(len(parts) - 1, -1, -1):
        if parts[i]:
            words += _th_below_million(parts[i])
        if i:
            words += "ล้าน"
    return words


def th_digits(s: str) -> str:
    return "".join(_TH_DIGIT[int(c)] for c in s if c.isdigit())


def th_number(s: str) -> str:
    """'1,299' / '-3.25' / '0.5' -> Thai words."""
    s = s.replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if "." in s:
        a, b = s.split(".", 1)
        w = th_int(int(a or "0")) + "จุด" + th_digits(b)
    else:
        w = th_int(int(s))
    return ("ลบ" if neg else "") + w


# -------------------------------------------------------------- English
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_SCALE = ["", "thousand", "million", "billion", "trillion"]


def _en_below_thousand(n: int) -> str:
    out = []
    if n >= 100:
        out.append(_EN_ONES[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        out.append(_EN_TENS[n // 10] + ("-" + _EN_ONES[n % 10] if n % 10 else ""))
    elif n:
        out.append(_EN_ONES[n])
    return " ".join(out)


def en_int(n: int) -> str:
    if n < 0:
        return "minus " + en_int(-n)
    if n == 0:
        return "zero"
    parts, i = [], 0
    while n:
        n, r = divmod(n, 1000)
        if r:
            parts.append(_en_below_thousand(r) + (" " + _EN_SCALE[i] if i else ""))
        i += 1
    return " ".join(reversed(parts))


def en_year(n: int) -> str:
    if 1100 <= n <= 1999 or 2010 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return en_int(hi) + " hundred"
        return en_int(hi) + " " + (("oh " + en_int(lo)) if lo < 10 else en_int(lo))
    return en_int(n)


_EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}


def en_ordinal(n: int) -> str:
    w = en_int(n)
    head, sep, last = w.rpartition(" ") if "-" not in w.split(" ")[-1] else w.rpartition("-")
    if last in _EN_ORD:
        last = _EN_ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return head + sep + last


def en_number(s: str) -> str:
    s = s.replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if "." in s:
        a, b = s.split(".", 1)
        w = en_int(int(a or "0")) + " point " + " ".join(_EN_ONES[int(c)] for c in b)
    else:
        w = en_int(int(s))
    return ("minus " if neg else "") + w


# --------------------------------------------------------------- Arabic
# Masculine counted-noun forms, MSA reading style. Good enough for TTS;
# gender agreement with a following noun is not modelled.
_AR_ONES = ["صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة"]
_AR_TEENS = {11: "أحد عشر", 12: "اثنا عشر"}
_AR_TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
_AR_HUND = ["", "مائة", "مئتان", "ثلاثمائة", "أربعمائة", "خمسمائة", "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة"]


def _ar_below_thousand(n: int) -> str:
    out = []
    h, r = divmod(n, 100)
    if h:
        out.append(_AR_HUND[h])
    if r:
        if r <= 10:
            out.append(_AR_ONES[r])
        elif r < 20:
            out.append(_AR_TEENS.get(r, _AR_ONES[r - 10] + " عشر"))
        else:
            t, o = divmod(r, 10)
            out.append((_AR_ONES[o] + " و" if o else "") + _AR_TENS[t])
    return " و".join(out)


def _ar_scale(n: int, one: str, two: str, plural: str) -> str:
    if n == 1:
        return one
    if n == 2:
        return two
    if 3 <= n <= 10:
        return _ar_below_thousand(n) + " " + plural
    return _ar_below_thousand(n) + " " + one


def ar_int(n: int) -> str:
    if n < 0:
        return "سالب " + ar_int(-n)
    if n == 0:
        return _AR_ONES[0]
    out = []
    m, n = divmod(n, 1_000_000)
    t, r = divmod(n, 1000)
    if m:
        out.append(_ar_scale(m, "مليون", "مليونان", "ملايين") if m < 1000 else ar_int(m) + " مليون")
    if t:
        out.append(_ar_scale(t, "ألف", "ألفان", "آلاف"))
    if r:
        out.append(_ar_below_thousand(r))
    return " و".join(out)


def ar_number(s: str) -> str:
    s = s.replace(",", "").replace("٬", "").replace("٫", ".")
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if "." in s:
        a, b = s.split(".", 1)
        w = ar_int(int(a or "0")) + " فاصلة " + " ".join(_AR_ONES[int(c)] for c in b)
    else:
        w = ar_int(int(s))
    return ("سالب " if neg else "") + w


def number(s: str, lang: str) -> str:
    return {"th": th_number, "en": en_number, "ar": ar_number}[lang](s)
