import pytest

from mosslite.frontend import numbers as N
from mosslite.frontend import symbols as S
from mosslite.frontend.frontend import TextFrontend
from mosslite.frontend.normalize import normalize, segment


@pytest.mark.parametrize("n,expected", [
    (0, "ศูนย์"), (1, "หนึ่ง"), (10, "สิบ"), (11, "สิบเอ็ด"), (20, "ยี่สิบ"), (21, "ยี่สิบเอ็ด"),
    (101, "หนึ่งร้อยเอ็ด"), (1299, "หนึ่งพันสองร้อยเก้าสิบเก้า"), (2569, "สองพันห้าร้อยหกสิบเก้า"),
    (1_000_000, "หนึ่งล้าน"), (21_000_001, "ยี่สิบเอ็ดล้านหนึ่ง"), (1_100_000, "หนึ่งล้านหนึ่งแสน"),
])
def test_thai_int(n, expected):
    assert N.th_int(n) == expected


def test_thai_decimal_negative():
    assert N.th_number("-3.25") == "ลบสามจุดสองห้า"


@pytest.mark.parametrize("n,expected", [
    (0, "zero"), (13, "thirteen"), (45, "forty-five"), (1299, "one thousand two hundred ninety-nine"),
    (1_000_001, "one million one"),
])
def test_english_int(n, expected):
    assert N.en_int(n) == expected


@pytest.mark.parametrize("n,expected", [(1999, "nineteen ninety-nine"), (2026, "twenty twenty-six"),
                                        (2000, "two thousand"), (1905, "nineteen oh five")])
def test_english_year(n, expected):
    assert N.en_year(n) == expected


@pytest.mark.parametrize("n,expected", [(1, "first"), (3, "third"), (12, "twelfth"), (21, "twenty-first"),
                                        (40, "fortieth")])
def test_english_ordinal(n, expected):
    assert N.en_ordinal(n) == expected


@pytest.mark.parametrize("n,expected", [(3, "ثلاثة"), (12, "اثنا عشر"), (25, "خمسة وعشرون"),
                                        (1985, "ألف وتسعمائة وخمسة وثمانون"), (3000, "ثلاثة آلاف")])
def test_arabic_int(n, expected):
    assert N.ar_int(n) == expected


def test_segment_three_scripts():
    runs = segment("วันนี้พูดถึง Tawhid หรือ التوحيد กันนะ", "th")
    assert [r.lang for r in runs] == ["th", "en", "th", "ar", "th"]


def test_digits_follow_primary_between_scripts():
    runs = segment("รุ่น iPhone 15 ราคา", "th")
    assert any(r.lang == "th" and "15" in r.text for r in runs)


FE = TextFrontend(lexicon={"Assalamualaikum": "السلام عليكم"})


def _text(t, lang="th"):
    return FE(t, lang).text.replace(S.WB, "")


def test_spec_price_and_buddhist_date():
    out = _text("ราคา 1,299 บาท วันที่ 10 ธันวาคม 2569")
    assert out == "ราคา หนึ่งพันสองร้อยเก้าสิบเก้า บาท วันที่ สิบ ธันวาคม สองพันห้าร้อยหกสิบเก้า"


def test_spec_place_names_untouched():
    assert _text("มหาวิทยาลัยวลัยลักษณ์ จังหวัดนครศรีธรรมราช") == "มหาวิทยาลัยวลัยลักษณ์ จังหวัดนครศรีธรรมราช"
    assert _text("เทศบาลเมืองท่าศาลา") == "เทศบาลเมืองท่าศาลา"


def test_abbreviations_and_mai_yamok():
    assert _text("จ.ภูเก็ต") == "จังหวัดภูเก็ต"
    assert _text("เสร็จ.") == "เสร็จ."             # short abbreviation guard
    assert _text("ฯลฯ") == "และอื่นอื่น"
    assert _text("เด็กๆ") == "เด็กเด็ก"
    assert _text("พ.ศ. 2569") == "พุทธศักราช สองพันห้าร้อยหกสิบเก้า"


def test_time_phone_percent():
    assert _text("เวลา 07:30 น.") == "เวลา เจ็ดนาฬิกาสามสิบนาที"
    assert _text("โทร 081-234-5678") == "โทร ศูนย์แปดหนึ่งสองสามสี่ห้าหกเจ็ดแปด"
    assert _text("ลด 50%") == "ลด ห้าสิบเปอร์เซ็นต์"


def test_thai_house_number_slash():
    assert _text("บ้านเลขที่ 276/17") == "บ้านเลขที่ สองร้อยเจ็ดสิบหกทับสิบเจ็ด"
    assert _text("วันที่ 10/12/2569") == "วันที่ สิบ ธันวาคม สองพันห้าร้อยหกสิบเก้า"


def test_code_switch_language_ids():
    o = FE("Assalamualaikum ทุกคน วันนี้เราจะมาคุยเรื่อง AI กัน", "th")
    assert o.text.replace(S.WB, "").startswith("السلام عليكم ทุกคน")
    assert "ay eye" in o.text
    assert set(o.langs) == {0, 1, 2}
    assert len(o.ids) == len(o.langs)
    assert o.ids[0] == S.BOS_ID and o.ids[-1] == S.EOS_ID


def test_english_sentence():
    out = _text("Dr. Smith paid $5 on 10/12/2025.", "en")
    assert out == "doctor smith paid five dollars on december tenth, twenty twenty-five."


def test_arabic_digits_and_tatweel():
    assert _text("عـام ١٩٨٥", "ar") == "عام ألف وتسعمائة وخمسة وثمانون"


def test_all_ids_in_table():
    o = FE("Hello สวัสดี مرحبا 123 !?", "th")
    assert all(0 <= i < len(S.SYMBOLS) for i in o.ids)


# --- Thai pronunciation input (symbols v2) -------------------------------------------------
def test_symbol_table_is_append_only():
    assert len(S.SYMBOLS) > S.N_SYMBOLS_V1
    assert S.SYMBOLS[S.N_SYMBOLS_V1 - 1] == "ٰ"           # last v1 symbol unchanged
    assert all(s.startswith(S.TH_PHONE_PREFIX) for s in S.SYMBOLS[S.N_SYMBOLS_V1:])


def test_ipa_to_phones():
    assert S.ipa_to_phones("kʰrap4") == ["/kʰ", "/r", "/a", "/p", "/4"]
    assert S.ipa_to_phones("sa2.wat2") == ["/s", "/a", "/2", "/.", "/w", "/a", "/t", "/2"]
    assert S.ipa_to_phones("ka2..pʰi4") is None             # TLTK glitch -> rejected
    assert S.ipa_to_phones("dun") is None                   # no tone -> rejected


def test_thai_g2p_known_and_unknown_words():
    fe = TextFrontend(th_g2p=True)
    out = fe("ทราย", "th")
    assert out.text == "/s/aː/j/1"                         # silent ท, real reading
    assert all(i >= S.N_SYMBOLS_V1 for i in out.ids[1:-1])
    assert "ฆฆฆฆ" not in fe.th_lex
    assert fe._th_word("ฆฆฆฆ") == list("ฆฆฆฆ")              # not in the lexicon -> graphemes


def test_thai_g2p_off_by_default_and_dropout():
    assert all(i < S.N_SYMBOLS_V1 for i in TextFrontend()("ทราย", "th").ids)
    always_graphemes = TextFrontend(th_g2p=True, g2p_dropout=1.0, seed=0)
    assert all(i < S.N_SYMBOLS_V1 for i in always_graphemes("ทราย", "th").ids)


def test_thai_g2p_mixed_sentence_keeps_english_graphemes():
    out = TextFrontend(th_g2p=True)("วันนี้คุยเรื่อง AI", "th")
    assert out.text.startswith("/w/a/n/1/./n/iː/4|")
    assert out.text.endswith(" ay eye")                      # English run stays graphemes
