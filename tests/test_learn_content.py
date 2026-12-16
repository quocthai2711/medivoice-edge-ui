"""Content checks for the learning curriculum: ``data/phrasebook/phrasebook.json`` (v3: phrases,
lessons, units) and ``data/phrasebook/dialogues.json``.

Pure data tests: nothing here imports the application, loads a model or needs a network.

What is checked
---------------
* schema, types, unique ids, every reference resolves (lesson -> phrase, unit -> lesson,
  dialogue turn -> phrase), every phrase is taught in a lesson, every lesson sits in one unit;
* stability: the 138 phrases and the 7 lessons of phrasebook v2 are still there (saved learner
  progress points at those ids);
* text hygiene: non-empty, stripped, no digits (spoken attempts are scored against the text, so
  numbers are written as words), the right script per field;
* Hanyu Pinyin: every ``zh_pinyin`` is cut into syllables with the standard syllable inventory
  and must give exactly one syllable per Han character, tone marks on the vowel the spelling
  rules choose, and one reading per character across the book except for listed polyphones;
* Revised Romanization: ``ko_rr`` must equal what the rules written in the phrasebook notes
  produce from the Hangul (liaison, nasal / liquid assimilation, palatalisation, aspiration
  with ㅎ; no tensification);
* dialogues: 6-10 alternating staff / patient turns, each turn a phrase that speaker may say.

The checks cannot tell whether a sentence is natural or a tone is the right one for a word that
occurs once: that is what ``native_review`` and the review by native speakers are for.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK_PATH = ROOT / "data" / "phrasebook" / "phrasebook.json"
DIALOGUES_PATH = ROOT / "data" / "phrasebook" / "dialogues.json"

LANGS = ("vi", "en", "zh", "ko")
TEXT_FIELDS = ("vi", "en", "zh", "zh_pinyin", "ko", "ko_rr")
PHRASE_FIELDS = ("id", "category", "speaker") + TEXT_FIELDS
SPEAKERS = ("staff", "patient", "both")
MAX_CONTENT_BYTES = 300 * 1024

# ---------------------------------------------------------------- phrasebook v2 (must survive)
V2_CATEGORY_COUNTS = {
    "greetings": 11, "intake": 13, "symptoms": 13, "pain": 13, "time": 12, "medicine": 14,
    "allergy": 13, "exam": 13, "emergency": 13, "followup": 12, "thanks": 11,
}
V2_LESSONS = {
    "chao-hoi": ["greetings-01", "greetings-02", "greetings-03", "greetings-04", "greetings-06",
                 "greetings-07", "greetings-08", "greetings-09"],
    "trieu-chung": ["symptoms-01", "symptoms-02", "symptoms-04", "symptoms-06", "symptoms-08",
                    "symptoms-09", "symptoms-12"],
    "dau-o-dau": ["pain-01", "pain-03", "pain-04", "pain-05", "pain-06", "pain-08", "pain-12"],
    "thuoc-lieu": ["medicine-02", "medicine-03", "medicine-04", "medicine-06", "medicine-08",
                   "medicine-09", "medicine-11"],
    "di-ung": ["allergy-01", "allergy-02", "allergy-03", "allergy-04", "allergy-06", "allergy-07",
               "allergy-10"],
    "khan-cap": ["emergency-01", "emergency-02", "emergency-03", "emergency-05", "emergency-06",
                 "emergency-08", "emergency-13"],
    "cam-on-hen-gap": ["thanks-01", "thanks-02", "thanks-04", "thanks-05", "thanks-07",
                       "followup-06", "followup-12", "thanks-09"],
}
# sha1 over the nine fields of the v2 phrases, in file order (see ``v2_digest``). A v2 line that
# was really wrong may be corrected: list its id here with the reason and it leaves the digest.
V2_CORRECTED: dict[str, str] = {}
V2_DIGEST = "6ec01225cd3785bd358b4f3b449180c6c41b0ad1"
V2_CATEGORY_NAMES = {
    "greetings": "Chào hỏi", "intake": "Tiếp đón & thủ tục", "symptoms": "Triệu chứng", "pain": "Đau ở đâu",
    "time": "Mức độ & thời gian", "medicine": "Thuốc & liều", "allergy": "Dị ứng & tiền sử",
    "exam": "Khám & xét nghiệm", "emergency": "Khẩn cấp", "followup": "Dặn dò & tái khám",
    "thanks": "Cảm ơn & tạm biệt",
}


def v2_ids() -> list[str]:
    return [f"{cat}-{n:02d}" for cat, count in V2_CATEGORY_COUNTS.items() for n in range(1, count + 1)]


def v2_digest(phrases_by_id: dict[str, dict], skip: set[str] | frozenset[str] = frozenset()) -> str:
    h = hashlib.sha1()
    for pid in v2_ids():
        if pid in skip:
            continue
        h.update(chr(31).join(str(phrases_by_id[pid][k]) for k in PHRASE_FIELDS).encode("utf-8"))
        h.update(chr(30).encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------- Hanyu Pinyin
_JQX = "i ia ie iao iu ian in iang ing iong u ue uan un"
_GKH = "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang"
_ZCS = "a e i ai ao ou an en ang eng ong u uo ui uan un"
_PINYIN_TABLE = {
    "": "a o e ai ei ao ou an en ang eng er yi ya yo ye yao you yan yin yang ying yong "
        "wu wa wo wai wei wan wen wang weng yu yue yuan yun",
    "b": "a o ai ei ao an en ang eng i ie iao ian in ing u",
    "p": "a o ai ei ao ou an en ang eng i ie iao ian in ing u",
    "m": "a o e ai ei ao ou an en ang eng i ie iao iu ian in ing u",
    "f": "a o ei ou an en ang eng u",
    "d": "a e ai ei ao ou an en ang eng ong i ia ie iao iu ian ing u uo ui uan un",
    "t": "a e ai ei ao ou an ang eng ong i ie iao ian ing u uo ui uan un",
    "n": "a e ai ei ao ou an en ang eng ong i ie iao iu ian in iang ing u uo uan un ü üe",
    "l": "a o e ai ei ao ou an ang eng ong i ia ie iao iu ian in iang ing u uo uan un ü üe",
    "g": _GKH, "k": _GKH, "h": _GKH,
    "j": _JQX, "q": _JQX, "x": _JQX,
    "zh": _GKH + " i", "ch": _GKH.replace(" ei", "") + " i", "sh": _GKH.replace(" ong", "") + " i",
    "r": "e i ao ou an en ang eng ong u ua uo ui uan un",
    "z": _ZCS + " ei", "c": _ZCS, "s": _ZCS,
}
PINYIN_SYLLABLES = frozenset(ini + fin for ini, fins in _PINYIN_TABLE.items() for fin in fins.split())
_TONE_MARK = {chr(0x304): 1, chr(0x301): 2, chr(0x30C): 3, chr(0x300): 4}
_DIAERESIS = chr(0x308)
_PINYIN_BREAKS = "'’-"
_PINYIN_PUNCT = ".,!?"
_MAX_SYLLABLE = 6


def is_han(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def _pinyin_letters(part: str) -> list[tuple[str, int]]:
    """One written part -> [(letter, tone mark on it or 0)], lower case, u + diaeresis = ü."""
    out: list[tuple[str, int]] = []
    for ch in unicodedata.normalize("NFD", part.lower()):
        if ch in _TONE_MARK:
            if not out or out[-1][1]:
                raise ValueError(f"stray tone mark in {part!r}")
            out[-1] = (out[-1][0], _TONE_MARK[ch])
        elif ch == _DIAERESIS:
            if not out or out[-1][0] != "u":
                raise ValueError(f"stray diaeresis in {part!r}")
            out[-1] = ("ü", out[-1][1])
        elif "a" <= ch <= "z":
            out.append((ch, 0))
        else:
            raise ValueError(f"unexpected character {ch!r} in pinyin {part!r}")
    return out


def _tone_vowel_index(base: str) -> int:
    """Index of the letter that carries the tone mark: a, else e, else the o of ou, else the
    last vowel."""
    for target in ("a", "e"):
        if target in base:
            return base.index(target)
    if "ou" in base:
        return base.index("o")
    return max(i for i, ch in enumerate(base) if ch in "aeiouü")


def _split_part(letters: list[tuple[str, int]]) -> list[list[tuple[str, int]]]:
    """Every way to cut one part into syllables. A syllable inside a word may not start with
    a / o / e (the spelling needs an apostrophe there), which is what makes pinyin unambiguous."""
    n = len(letters)
    memo: dict[int, list[list[tuple[str, int]]]] = {}

    def walk(i: int) -> list[list[tuple[str, int]]]:
        if i == n:
            return [[]]
        if i not in memo:
            found: list[list[tuple[str, int]]] = []
            for j in range(i + 1, min(n, i + _MAX_SYLLABLE) + 1):
                base = "".join(ch for ch, _ in letters[i:j])
                marks = [(k, t) for k, (_, t) in enumerate(letters[i:j]) if t]
                if base not in PINYIN_SYLLABLES or len(marks) > 1 or (i > 0 and base[0] in "aoe"):
                    continue
                if marks and marks[0][0] != _tone_vowel_index(base):
                    continue
                found.extend([(base, marks[0][1] if marks else 0)] + rest for rest in walk(j))
            memo[i] = found
        return memo[i]

    return walk(0)


def pinyin_syllables(text: str) -> list[tuple[str, int]]:
    """Pinyin text -> [(syllable without tone, tone 0-4)]. Raises ``ValueError`` for a word that
    is not made of standard syllables, has a misplaced tone mark or can be cut in two ways."""
    out: list[tuple[str, int]] = []
    for raw in unicodedata.normalize("NFC", text).split():
        word = raw.strip(_PINYIN_PUNCT)
        if not word:
            raise ValueError(f"punctuation standing alone in {text!r}")
        for part in re.split("[" + _PINYIN_BREAKS + "]", word):
            if not part:
                raise ValueError(f"empty part in pinyin word {raw!r}")
            options = _split_part(_pinyin_letters(part))
            if len(options) != 1:
                raise ValueError(f"{raw!r}: {len(options)} ways to cut {part!r} into syllables")
            out.extend(options[0])
    return out


def han_chars(text: str) -> list[str]:
    return [ch for ch in text if is_han(ch)]


# Characters that really have more than one reading in this book. Everything else must be read
# the same way wherever it occurs, which catches a slipped tone mark.
POLYPHONES: dict[str, set[tuple[str, int]]] = {
    "是": {("shi", 4), ("shi", 0)},  # shì; neutral in 还是 háishi
    "不": {("bu", 4), ("bu", 0)},  # bù; neutral in 对不起 duìbuqǐ
    "上": {("shang", 4), ("shang", 0)},  # 马上 mǎshàng; neutral in 早上 / 晚上 / 身上 / 路上
    "字": {("zi", 4), ("zi", 0)},  # 签字 qiānzì; neutral in 名字 míngzi
    "服": {("fu", 2), ("fu", 0)},  # 服用 fúyòng; neutral in 舒服 shūfu
    "过": {("guo", 4), ("guo", 0)},  # 过敏 guòmǐn; neutral as the aspect particle (来过)
    "处": {("chu", 4), ("chu", 3)},  # 挂号处 chù (a place); 处方 chǔfāng
    "边": {("bian", 1), ("bian", 0)},  # 那边 nàbiān; neutral in 左边 / 右边
    "得": {("de", 2), ("de", 0)},  # 得病 dé; the particle de
    "气": {("qi", 4), ("qi", 0)},  # 呼气 hūqì; neutral in 客气 kèqi
    "谢": {("xie", 4), ("xie", 0)},  # 谢谢 xièxie
}


# ---------------------------------------------------------------- Revised Romanization
_RR_INITIAL = ("g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h")
_RR_VOWEL = ("a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo",
             "we", "wi", "yu", "eu", "ui", "i")
# Final consonants by their jamo, named with the initials' letters ("" = no final).
_RR_FINAL = ("", "g", "kk", "gs", "n", "nj", "nh", "d", "l", "lg", "lm", "lb", "ls", "lt", "lp", "lh",
             "m", "b", "bs", "s", "ss", "ng", "j", "ch", "k", "t", "p", "h")
# How a final sounds at the end of a word or before an ordinary consonant.
_RR_CODA = {
    "": "", "g": "k", "kk": "k", "gs": "k", "lg": "k", "k": "k",
    "n": "n", "nj": "n", "nh": "n",
    "d": "t", "s": "t", "ss": "t", "j": "t", "ch": "t", "t": "t", "h": "t",
    "l": "l", "lb": "l", "ls": "l", "lt": "l", "lh": "l",
    "m": "m", "lm": "m", "b": "p", "bs": "p", "lp": "p", "p": "p", "ng": "ng",
}
# Final + vowel: (what stays as the coda, what moves to the next syllable).
_RR_LIAISON = {
    "g": ("", "g"), "kk": ("", "kk"), "n": ("", "n"), "d": ("", "d"), "l": ("", "r"), "m": ("", "m"),
    "b": ("", "b"), "s": ("", "s"), "ss": ("", "ss"), "ng": ("ng", ""), "j": ("", "j"), "ch": ("", "ch"),
    "k": ("", "k"), "t": ("", "t"), "p": ("", "p"), "h": ("", ""),
    "gs": ("k", "s"), "nj": ("n", "j"), "nh": ("", "n"), "lg": ("l", "g"), "lm": ("l", "m"),
    "lb": ("l", "b"), "ls": ("l", "s"), "lt": ("l", "t"), "lp": ("l", "p"), "lh": ("", "r"), "bs": ("p", "s"),
}
# Final + ㅎ: the pair merges into an aspirate.
_RR_ASPIRATE = {
    "g": ("", "k"), "kk": ("", "k"), "k": ("", "k"), "lg": ("l", "k"),
    "d": ("", "t"), "s": ("", "t"), "ss": ("", "t"), "t": ("", "t"),
    "j": ("", "ch"), "ch": ("", "ch"), "nj": ("n", "ch"),
    "b": ("", "p"), "p": ("", "p"), "lb": ("l", "p"), "bs": ("", "p"),
}
_RR_NASAL = {"k": "ng", "t": "n", "p": "m"}
_HANGUL_FIRST, _HANGUL_LAST = 0xAC00, 0xD7A3


def is_hangul(ch: str) -> bool:
    return _HANGUL_FIRST <= ord(ch) <= _HANGUL_LAST


def _rr_join(final: str, nxt: tuple[str, str] | None) -> tuple[str, str | None]:
    """(coda to write, onset of the next syllable or None for its usual spelling)."""
    if nxt is None:
        return _RR_CODA[final], None
    initial, vowel = nxt
    if not final:
        return "", None
    if initial == "":  # the next syllable starts with a vowel: the final moves over
        coda, onset = _RR_LIAISON[final]
        if vowel == "i" and onset in ("d", "t"):  # 같이 -> gachi
            onset = "j" if onset == "d" else "ch"
        return coda, onset
    if initial == "h":
        if final in _RR_ASPIRATE:
            return _RR_ASPIRATE[final]
        return _RR_CODA[final], None
    if final in ("h", "nh", "lh"):
        coda = {"h": "", "nh": "n", "lh": "l"}[final]
        if initial in ("g", "d", "j"):  # 좋고 -> joko, 끊지 -> kkeunchi
            return coda, {"g": "k", "d": "t", "j": "ch"}[initial]
        if initial == "n":  # 않는 -> anneun
            return ("l", "l") if final == "lh" else ("n", "n")
        if initial == "s":
            return coda, None
        return _RR_CODA[final], None
    coda = _RR_CODA[final]
    if initial in ("n", "m"):
        if coda == "l" and initial == "n":  # 설날 -> seollal
            return "l", "l"
        return _RR_NASAL.get(coda, coda), None
    if initial == "r":
        if coda in _RR_NASAL:  # 협력 -> hyeomnyeok
            return _RR_NASAL[coda], "n"
        if coda in ("m", "ng"):  # 경련 -> gyeongnyeon
            return coda, "n"
        return "l", "l"  # 진료 -> jillyo, 빨리 -> ppalli
    return coda, None


def romanize_ko(text: str) -> str:
    """Hangul -> Revised Romanization as described in the phrasebook notes: the sound rules
    apply inside each spaced word, tensification is not written, 의 is ``ui``, other characters
    are kept and the first letter of the text is capitalised."""
    out: list[str] = []
    chars = list(unicodedata.normalize("NFC", text))
    onset: str | None = None
    for i, ch in enumerate(chars):
        if not is_hangul(ch):
            out.append(ch)
            onset = None
            continue
        code = ord(ch) - _HANGUL_FIRST
        initial, vowel, final = _RR_INITIAL[code // 588], _RR_VOWEL[(code % 588) // 28], _RR_FINAL[code % 28]
        nxt = None
        if i + 1 < len(chars) and is_hangul(chars[i + 1]):
            ncode = ord(chars[i + 1]) - _HANGUL_FIRST
            nxt = (_RR_INITIAL[ncode // 588], _RR_VOWEL[(ncode % 588) // 28])
        coda, next_onset = _rr_join(final, nxt)
        out.append((initial if onset is None else onset) + vowel + coda)
        onset = next_onset
    roman = "".join(out)
    for k, ch in enumerate(roman):
        if ch.isalpha():
            return roman[:k] + ch.upper() + roman[k + 1:]
    return roman


# Lines whose romanisation deliberately differs from the plain rules (id -> reason).
RR_EXCEPTIONS: dict[str, str] = {}


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def book() -> dict:
    return json.loads(BOOK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def phrases(book: dict) -> dict[str, dict]:
    return {p["id"]: p for p in book["phrases"]}


@pytest.fixture(scope="module")
def talks() -> dict:
    return json.loads(DIALOGUES_PATH.read_text(encoding="utf-8"))


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip() and "  " not in value


# ---------------------------------------------------------------- the checkers check themselves
def test_pinyin_segmenter_knows_the_spelling_rules() -> None:
    assert pinyin_syllables("Nǐ hǎo.") == [("ni", 3), ("hao", 3)]
    assert pinyin_syllables("Xiànzài jǐ diǎn?") == [("xian", 4), ("zai", 4), ("ji", 3), ("dian", 3)]
    assert pinyin_syllables("xīngqī'èr") == [("xing", 1), ("qi", 1), ("er", 4)]  # apostrophe
    assert pinyin_syllables("dì-yī cì") == [("di", 4), ("yi", 1), ("ci", 4)]  # hyphen
    assert pinyin_syllables("shénme") == [("shen", 2), ("me", 0)]  # neutral tone
    assert pinyin_syllables("nǚ'ér lǜsè") == [("nü", 3), ("er", 2), ("lü", 4), ("se", 4)]
    assert pinyin_syllables("fāngàn") == [("fan", 1), ("gan", 4)]  # not fang + an: no apostrophe
    assert pinyin_syllables("Yuènándùn") == [("yue", 4), ("nan", 2), ("dun", 4)]
    for bad in ("xīngqīèr", "hǎoo", "nǐ3", "haǒ", "shuī ǹ", "xiàn zaì"):
        with pytest.raises(ValueError):
            pinyin_syllables(bad)
    assert len(PINYIN_SYLLABLES) > 390 and "zhuang" in PINYIN_SYLLABLES and "fong" not in PINYIN_SYLLABLES


def test_korean_romanizer_knows_the_sound_rules() -> None:
    for hangul, roman in [
        ("안녕하세요.", "Annyeonghaseyo."),
        ("진료실로 가세요.", "Jillyosillo gaseyo."),  # ㄴ + ㄹ -> ll
        ("콧물이 나요.", "Konmuri nayo."),  # nasal assimilation, liaison
        ("같이 오신 분", "Gachi osin bun"),  # palatalisation
        ("예약했어요.", "Yeyakaesseoyo."),  # ㄱ + ㅎ -> k
        ("끊지 마세요.", "Kkeunchi maseyo."),  # ㄶ + ㅈ -> nch
        ("괜찮아요.", "Gwaenchanayo."),  # ㄶ + vowel
        ("없어요.", "Eopseoyo."),  # cluster, no tensification
        ("경련을 일으켜요.", "Gyeongnyeoneul ireukyeoyo."),  # ㅇ + ㄹ -> ngn
        ("저는 의사입니다.", "Jeoneun uisaimnida."),  # 의 -> ui, ㅂ + ㄴ -> mn
        ("여덟 시에", "Yeodeol sie"),
        ("몇 시예요?", "Myeot siyeyo?"),
        ("어떻게 해요?", "Eotteoke haeyo?"),
        ("않는 곳", "Anneun got"),
        ("좋아요, 좋고", "Joayo, joko"),
        ("이십만 동", "Isimman dong"),
    ]:
        assert romanize_ko(hangul) == roman, hangul


# ---------------------------------------------------------------- phrasebook: schema
def test_book_header_and_categories(book: dict) -> None:
    assert book["version"] == 3
    for key in ("title_vi", "notes"):
        assert _is_text(book[key]), key
    assert set(book["languages"]) == set(LANGS)
    assert set(book["romanization"]) == {"zh", "ko"}
    for key in ("categories", "phrases", "lessons", "units", "native_review"):
        assert isinstance(book[key], list) and book[key], key
    cat_ids = [c["id"] for c in book["categories"]]
    assert len(cat_ids) == len(set(cat_ids))
    names = {c["id"]: c["vi"] for c in book["categories"]}
    assert {k: names.get(k) for k in V2_CATEGORY_NAMES} == V2_CATEGORY_NAMES  # v2 categories kept
    for c in book["categories"]:
        assert set(c) == {"id", "vi", "en"} and all(_is_text(c[k]) for k in c), c
        assert re.fullmatch(r"[a-z]+", c["id"]), c["id"]
    used = {p["category"] for p in book["phrases"]}
    assert used == set(cat_ids), "every category has phrases and every phrase a listed category"


def test_notes_keep_the_honesty_statement(book: dict) -> None:
    notes = book["notes"]
    assert "machine-assisted draft" in notes
    assert "needs review by native speakers" in notes
    assert "native_review" in notes
    assert "Hanyu Pinyin" in notes and "Revised Romanization" in notes
    assert "Numbers are written as words" in notes


def test_phrase_records(book: dict) -> None:
    ids = [p["id"] for p in book["phrases"]]
    assert len(ids) == len(set(ids)), [i for i, n in Counter(ids).items() if n > 1]
    assert 200 <= len(ids) <= 260
    per_category: dict[str, list[int]] = {}
    for p in book["phrases"]:
        assert set(p) == set(PHRASE_FIELDS), p["id"]
        assert p["speaker"] in SPEAKERS, p["id"]
        match = re.fullmatch(r"([a-z]+)-(\d{2})", p["id"])
        assert match and match.group(1) == p["category"], p["id"]
        per_category.setdefault(p["category"], []).append(int(match.group(2)))
        for key in TEXT_FIELDS:
            assert _is_text(p[key]), (p["id"], key)
            assert unicodedata.normalize("NFC", p[key]) == p[key], (p["id"], key)
    for cat, numbers in per_category.items():
        assert numbers == list(range(1, len(numbers) + 1)), f"{cat}: ids are numbered 01..NN in order"
    for speaker in ("staff", "patient"):
        assert sum(p["speaker"] == speaker for p in book["phrases"]) >= 60, speaker


def test_v2_phrases_and_lessons_are_still_there(book: dict, phrases: dict[str, dict]) -> None:
    assert set(v2_ids()) <= set(phrases)
    assert set(V2_CORRECTED) <= set(v2_ids())
    assert v2_digest(phrases, set(V2_CORRECTED)) == V2_DIGEST, "a v2 phrase changed: list it in V2_CORRECTED"
    lessons = {x["id"]: x for x in book["lessons"]}
    for lesson_id, original in V2_LESSONS.items():
        assert lesson_id in lessons, lesson_id
        assert lessons[lesson_id]["phrases"][: len(original)] == original, lesson_id
    assert book["lessons"][0]["id"] == "chao-hoi"


# ---------------------------------------------------------------- phrasebook: path
def test_lessons_and_units_form_one_path(book: dict, phrases: dict[str, dict]) -> None:
    cat_ids = {c["id"] for c in book["categories"]}
    lesson_ids = [x["id"] for x in book["lessons"]]
    unit_ids = [u["id"] for u in book["units"]]
    assert len(lesson_ids) == len(set(lesson_ids)) and len(unit_ids) == len(set(unit_ids))
    assert not set(lesson_ids) & set(unit_ids), "a unit and a lesson share an id"
    for lesson in book["lessons"]:
        assert set(lesson) == {"id", "vi", "en", "icon", "use_vi", "unit", "level", "phrases"}, lesson["id"]
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", lesson["id"]), lesson["id"]
        for key in ("vi", "en", "use_vi"):
            assert _is_text(lesson[key]), (lesson["id"], key)
        assert lesson["use_vi"].endswith(".") and len(lesson["use_vi"]) <= 90, lesson["id"]
        assert lesson["icon"] in cat_ids, lesson["id"]
        assert lesson["level"] in (1, 2, 3) and isinstance(lesson["level"], int), lesson["id"]
        assert 5 <= len(lesson["phrases"]) <= 8, lesson["id"]
        assert len(set(lesson["phrases"])) == len(lesson["phrases"]), lesson["id"]
        assert set(lesson["phrases"]) <= set(phrases), lesson["id"]
    taught = {pid for lesson in book["lessons"] for pid in lesson["phrases"]}
    assert set(phrases) - taught == set(), "phrases that no lesson teaches"
    assert {lesson["icon"] for lesson in book["lessons"]} == cat_ids, "a category without a lesson"

    placed: list[str] = []
    for unit in book["units"]:
        assert set(unit) == {"id", "vi", "en", "lessons"}, unit["id"]
        assert _is_text(unit["vi"]) and _is_text(unit["en"]), unit["id"]
        assert unit["lessons"] and set(unit["lessons"]) <= set(lesson_ids), unit["id"]
        placed.extend(unit["lessons"])
    assert sorted(placed) == sorted(lesson_ids), "every lesson sits in exactly one unit"
    assert placed == lesson_ids, "lessons[] is written in learning order, unit by unit"
    unit_of = {lid: unit["id"] for unit in book["units"] for lid in unit["lessons"]}
    for lesson in book["lessons"]:
        assert lesson["unit"] == unit_of[lesson["id"]], lesson["id"]
    first_levels = [x["level"] for x in book["lessons"] if x["unit"] == unit_ids[0]]
    assert set(first_levels) == {1}, "the first unit is all beginner lessons"


def test_native_review_points_at_real_lines(book: dict, phrases: dict[str, dict]) -> None:
    seen = set()
    for item in book["native_review"]:
        assert set(item) == {"id", "lang", "why"}, item
        assert item["id"] in phrases, item
        assert set(item["lang"].split("/")) <= set(LANGS), item
        assert _is_text(item["why"]), item
        assert (item["id"], item["lang"]) not in seen, item
        seen.add((item["id"], item["lang"]))


# ---------------------------------------------------------------- phrasebook: text
_SENTENCE_END = {"vi": ".?!", "en": ".?!", "zh": "。？！", "zh_pinyin": ".?!", "ko": ".?!", "ko_rr": ".?!"}
_ZH_TO_PINYIN_PUNCT = {"。": ".", "？": "?", "！": "!", "，": ",", "、": ","}


def test_no_digits_and_sentence_punctuation(book: dict) -> None:
    for p in book["phrases"]:
        for key in TEXT_FIELDS:
            text = p[key]
            assert not any(ch.isdigit() or unicodedata.category(ch) in ("Nd", "No", "Nl") for ch in text), (p["id"], key)
            assert text[-1] in _SENTENCE_END[key], (p["id"], key)
            assert text[0] == text[0].upper(), (p["id"], key)


def test_no_two_phrases_share_a_text(book: dict) -> None:
    """Listening quizzes offer other phrases as wrong answers, so a text must identify its phrase."""
    for key in TEXT_FIELDS:
        counts = Counter(p[key].casefold() for p in book["phrases"])
        assert not [text for text, n in counts.items() if n > 1], key


def test_each_field_is_in_its_own_script(book: dict) -> None:
    for p in book["phrases"]:
        pid = p["id"]
        assert han_chars(p["zh"]), pid
        assert not re.search(r"[A-Za-z]", p["zh"]), pid
        assert all(is_han(ch) or ch in _ZH_TO_PINYIN_PUNCT for ch in p["zh"]), pid
        assert any(is_hangul(ch) for ch in p["ko"]), pid
        assert all(is_hangul(ch) or ch in " .,?!" for ch in p["ko"]), pid
        assert p["en"].isascii(), pid
        assert p["ko_rr"].isascii() and re.fullmatch(r"[A-Za-z .,?!]+", p["ko_rr"]), pid
        for key in ("vi", "en", "zh_pinyin", "ko_rr"):
            assert not any(is_han(ch) or is_hangul(ch) or 0x3000 <= ord(ch) <= 0x30FF for ch in p[key]), (pid, key)
        assert re.fullmatch(r"[^\W\d_]+(?:[ ,-]+[^\W\d_]+)*[.?!]", p["vi"]), pid
        assert re.fullmatch(r"[A-Za-z]+(?:(?:[ ,'-]|, )+[A-Za-z]+)*[.?!]", p["en"]), pid


def test_pinyin_has_one_syllable_per_han_character(book: dict) -> None:
    problems = []
    for p in book["phrases"]:
        try:
            syllables = pinyin_syllables(p["zh_pinyin"])
        except ValueError as exc:
            problems.append(f"{p['id']}: {exc}")
            continue
        if len(syllables) != len(han_chars(p["zh"])):
            problems.append(f"{p['id']}: {len(han_chars(p['zh']))} characters, {len(syllables)} syllables")
    assert not problems, problems


def test_pinyin_writing_conventions(book: dict) -> None:
    for p in book["phrases"]:
        pid, pinyin = p["id"], p["zh_pinyin"]
        assert re.fullmatch(r"[^\W\d_]+(?:['’-][^\W\d_]+)*(?:,? [^\W\d_]+(?:['’-][^\W\d_]+)*)*[.?!]", pinyin), pid
        zh_marks = [_ZH_TO_PINYIN_PUNCT[ch] for ch in p["zh"] if ch in _ZH_TO_PINYIN_PUNCT]
        assert [ch for ch in pinyin if ch in _PINYIN_PUNCT] == zh_marks, pid
        # citation tones: 不 is always bù and 一 always yī (no tone sandhi)
        readings = dict(zip(han_chars(p["zh"]), pinyin_syllables(pinyin)))
        if "不" in readings:
            assert readings["不"] in (("bu", 4), ("bu", 0)), pid
        if "一" in readings:
            assert readings["一"] == ("yi", 1), pid
        # the particles named in the notes are always neutral
        for ch, base in (("吗", "ma"), ("呢", "ne"), ("们", "men"), ("么", "me")):
            if ch in readings:
                assert readings[ch] == (base, 0), (pid, ch)


def test_each_character_is_read_one_way(book: dict) -> None:
    seen: dict[str, dict[tuple[str, int], str]] = {}
    for p in book["phrases"]:
        for ch, reading in zip(han_chars(p["zh"]), pinyin_syllables(p["zh_pinyin"])):
            seen.setdefault(ch, {}).setdefault(reading, p["id"])
    odd = {ch: got for ch, got in seen.items() if len(got) > 1 and set(got) != POLYPHONES.get(ch)}
    assert not odd, odd
    assert set(POLYPHONES) <= {ch for ch, got in seen.items() if len(got) > 1}, "stale POLYPHONES entry"


def test_revised_romanization_follows_the_rules(book: dict) -> None:
    problems = []
    for p in book["phrases"]:
        want = romanize_ko(p["ko"])
        if p["ko_rr"] != want and p["id"] not in RR_EXCEPTIONS:
            problems.append(f"{p['id']}: {p['ko_rr']!r} but the rules give {want!r}")
    assert not problems, problems
    assert set(RR_EXCEPTIONS) <= {p["id"] for p in book["phrases"]}


def test_korean_register(book: dict) -> None:
    """Every Korean line ends in a polite form (해요체 / 합니다체), never in plain or intimate speech."""
    for p in book["phrases"]:
        last = re.sub(r"[.?!]+$", "", p["ko"])
        if re.fullmatch(r"[가-힣]{1,2}(, [가-힣]{1,2})*", last) and p["category"] == "basics":
            continue  # counting, 네
        assert last.endswith(("요", "니다", "니까")), p["id"]


# A question in one language that is a polite request in another (id -> why).
QUESTION_EXCEPTIONS = {"intake-03": "zh asks for the date of birth with 请说一下 (v2 wording)"}


def test_translations_of_one_line_have_the_same_shape(book: dict) -> None:
    """A question is a question in all four languages; the romanisation keeps the spacing."""
    for p in book["phrases"]:
        pid = p["id"]
        marks = {key: p[key][-1].replace("？", "?").replace("。", ".").replace("！", "!") for key in TEXT_FIELDS}
        assert marks["zh"] == marks["zh_pinyin"] and marks["ko"] == marks["ko_rr"], pid
        if pid not in QUESTION_EXCEPTIONS:
            assert len({marks[k] == "?" for k in ("vi", "en", "zh", "ko")}) == 1, (pid, marks)
        assert len(p["ko"].split()) == len(p["ko_rr"].split()), pid


# ---------------------------------------------------------------- dialogues
def test_dialogues_schema_and_references(book: dict, phrases: dict[str, dict], talks: dict) -> None:
    assert talks["version"] == 1 and set(talks) == {"version", "dialogues"}
    cat_ids = {c["id"] for c in book["categories"]}
    ids = [d["id"] for d in talks["dialogues"]]
    assert len(ids) == len(set(ids)) and 10 <= len(ids) <= 12
    assert not set(ids) & ({x["id"] for x in book["lessons"]} | {u["id"] for u in book["units"]})
    starts = set()
    for d in talks["dialogues"]:
        did = d["id"]
        assert set(d) == {"id", "vi", "en", "use_vi", "icon", "level", "turns"}, did
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", did), did
        assert all(_is_text(d[k]) for k in ("vi", "en", "use_vi")), did
        assert d["use_vi"].endswith(".") and d["icon"] in cat_ids and d["level"] in (1, 2, 3), did
        turns = d["turns"]
        assert 6 <= len(turns) <= 10, did
        used = [t["phrase_id"] for t in turns]
        assert len(used) == len(set(used)), f"{did}: a line is said twice"
        for i, turn in enumerate(turns):
            assert set(turn) == {"speaker", "phrase_id"}, (did, i)
            assert turn["speaker"] in ("staff", "patient"), (did, i)
            assert turn["phrase_id"] in phrases, (did, i)
            assert phrases[turn["phrase_id"]]["speaker"] in (turn["speaker"], "both"), (did, i, turn)
            if i:
                assert turn["speaker"] != turns[i - 1]["speaker"], f"{did}: turns {i} and {i + 1} do not alternate"
        starts.add(turns[0]["speaker"])
        assert {t["speaker"] for t in turns} == {"staff", "patient"}, did
    assert starts == {"staff", "patient"}, "some dialogues are opened by the patient"
    assert len({d["icon"] for d in talks["dialogues"]}) >= 8, "the dialogues cover the visit end to end"


def test_content_files_stay_small() -> None:
    for path in (BOOK_PATH, DIALOGUES_PATH):
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{path.name}: UTF-8 without a BOM"
        assert b"\\u" not in raw, f"{path.name}: written with ensure_ascii=False"
        assert b"\r" not in raw, path.name
    assert BOOK_PATH.stat().st_size + DIALOGUES_PATH.stat().st_size < MAX_CONTENT_BYTES
