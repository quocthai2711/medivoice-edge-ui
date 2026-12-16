"""Mandarin sounds for the learning module: Hanyu Pinyin syllables and a character -> reading table.

No pinyin library is installed on this machine, so the table is built from the content itself:
every ``zh`` / ``zh_pinyin`` pair of the phrasebook and the vocabulary is aligned character by
character (``align_pinyin``) and each character collects the readings it was seen with
(``ZhTable``). The table answers one question for the scorer: do two characters sound the same?

* same syllable and same tone  -> "ok"   (a homophone: the recogniser cannot tell 他 / 她 / 它 apart)
* same syllable, another tone  -> "near" (with both tones, so the UI can show a tone hint)
* anything else, or a character the table has never seen -> "miss"

What this is not: a dictionary. A character that does not occur in the content (or in the small
seed list of frequent look-alikes below) has no reading, and the comparison then falls back to
plain "is it the same character". Tones are citation tones as written in the phrasebook (no tone
sandhi), which is also what the note in ``phrasebook.json`` says.

Pinyin word division is kept: ``align_pinyin`` also returns the character group of every pinyin
word (我 / 是 / 医生), which the "put the words in order" exercise uses as its tiles.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

# --------------------------------------------------------------------------- syllable inventory
_JQX = "i ia ie iao iu ian in iang ing iong u ue uan un"
_FINALS_BY_INITIAL: dict[str, str] = {
    "": "a o e ai ei ao ou an en ang eng er yi ya yo ye yao you yan yin yang ying yong "
        "wu wa wo wai wei wan wen wang weng yu yue yuan yun",
    "b": "a o ai ei ao an en ang eng i ie iao ian in ing u",
    "p": "a o ai ei ao ou an en ang eng i ie iao ian in ing u",
    "m": "a o e ai ei ao ou an en ang eng i ie iao iu ian in ing u",
    "f": "a o ei ou an en ang eng u",
    "d": "a e ai ei ao ou an en ang eng ong i ia ie iao iu ian ing u uo ui uan un",
    "t": "a e ai ei ao ou an ang eng ong i ie iao ian ing u uo ui uan un",
    "n": "a e ai ei ao ou an en ang eng ong i ie iao iu ian in iang ing u uo uan un ü üe ue",
    "l": "a o e ai ei ao ou an ang eng ong i ia ie iao iu ian in iang ing u uo uan un ü üe ue",
    "g": "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "k": "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "h": "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "j": _JQX,
    "q": _JQX,
    "x": _JQX,
    "zh": "a e i ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "ch": "a e i ai ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "sh": "a e i ai ei ao ou an en ang eng u ua uo uai ui uan un uang",
    "r": "e i ao ou an en ang eng ong u ua uo ui uan un",
    "z": "a e i ai ei ao ou an en ang eng ong u uo ui uan un",
    "c": "a e i ai ao ou an en ang eng ong u uo ui uan un",
    "s": "a e i ai ao ou an en ang eng ong u uo ui uan un",
}
SYLLABLES: frozenset[str] = frozenset(
    {ini + fin for ini, fins in _FINALS_BY_INITIAL.items() for fin in fins.split()}
    | {"m", "n", "ng", "hm", "hng"}  # interjections
)
ERHUA = "r"  # 儿 written as a bare r after the syllable (yīdiǎnr)
_MAX_SYL = 6

_TONE_MARKS = {"̄": 1, "́": 2, "̌": 3, "̆": 3, "̀": 4}
_DIAERESIS = "̈"
_TONE_CHARS = {1: "̄", 2: "́", 3: "̌", 4: "̀"}
TONE_NAMES_VI = {0: "thanh nhẹ", 1: "thanh 1 (ngang, cao)", 2: "thanh 2 (lên)", 3: "thanh 3 (xuống rồi lên)", 4: "thanh 4 (xuống)"}

Reading = tuple[str, int]  # (toneless syllable with ü, tone 0-4; 0 = neutral)


def is_han(ch: str) -> bool:
    return "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿"


def _letters(text: str) -> list[tuple[str, int]]:
    """Pinyin text -> [(letter, tone mark on it or 0)], lower case, ``v`` / ``u:`` read as ü."""
    out: list[tuple[str, int]] = []
    for ch in unicodedata.normalize("NFD", text.casefold().replace("u:", "ü")):
        if ch in _TONE_MARKS:
            if out:
                out[-1] = (out[-1][0], _TONE_MARKS[ch])
        elif ch == _DIAERESIS:
            if out and out[-1][0] == "u":
                out[-1] = ("ü", out[-1][1])
        elif unicodedata.combining(ch):
            continue
        elif ch == "v":
            out.append(("ü", 0))
        elif ch.isalpha():
            out.append((ch, 0))
    return out


def _segmentations(letters: list[tuple[str, int]], *, strict: bool) -> list[list[Reading]]:
    """Every way to cut one pinyin word part into syllables.

    ``strict`` applies the spelling rule that a syllable starting with a / o / e inside a word
    needs an apostrophe, which makes almost every word unambiguous (xiān is one syllable)."""
    n = len(letters)
    memo: dict[int, list[list[Reading]]] = {}

    def walk(i: int) -> list[list[Reading]]:
        if i == n:
            return [[]]
        if i in memo:
            return memo[i]
        found: list[list[Reading]] = []
        for j in range(min(n, i + _MAX_SYL), i, -1):
            base = "".join(ch for ch, _ in letters[i:j])
            tones = [t for _, t in letters[i:j] if t]
            if len(tones) > 1:
                continue
            if base == ERHUA and i > 0 and j == n:
                found.extend([[(ERHUA, 0)] + rest for rest in walk(j)])
                continue
            if base not in SYLLABLES:
                continue
            if strict and i > 0 and base[0] in "aoe":
                continue
            for rest in walk(j):
                found.append([(base, tones[0] if tones else 0)] + rest)
                if len(found) > 24:
                    break
        memo[i] = found
        return found

    return walk(0)


_WORD_EDGE = ".,!?;:\"“”‘()（）…，。？！、；：《》"
# One typed word: letters (apostrophes / hyphens inside), then an optional tone digit.
_TYPED_PIECE = re.compile(r"([^\W\d_]+(?:['’\-][^\W\d_]+)*)([0-5]?)")


def pinyin_words(text: str) -> list[str]:
    """Pinyin text -> its words as written (edge punctuation removed)."""
    return [w for w in (raw.strip(_WORD_EDGE) for raw in (text or "").split()) if w]


def _word_options(word: str) -> list[list[Reading]]:
    """Candidate syllable lists of one written word (apostrophes / hyphens are hard breaks)."""
    parts = [p for p in re.split(r"['’\-‐‑–]", word) if p]
    if not parts:
        return []
    for strict in (True, False):
        options: list[list[Reading]] = [[]]
        for part in parts:
            segs = _segmentations(_letters(part), strict=strict)
            if not segs:
                options = []
                break
            options = [head + seg for head in options for seg in segs][:48]
        if options:
            return options
    return []


def typed_syllables(text: str) -> list[tuple[Reading | None, str]]:
    """Typed pinyin -> [(syllable, as typed)], most likely split. Tone marks or tone digits (ni3)
    both work; a word typed with neither gets tone ``-1`` (unknown). A word that is not pinyin
    comes back as ``(None, word)``."""
    out: list[tuple[Reading | None, str]] = []
    for raw in unicodedata.normalize("NFC", text or "").split():
        for piece, digit in _TYPED_PIECE.findall(raw.strip(_WORD_EDGE)):
            options = _word_options(piece)
            if not options:
                out.append((None, piece.casefold() + digit))
                continue
            seg = min(options, key=len)
            if not any(t for _, t in seg):  # typed without tone marks: tone unknown
                seg = [(b, -1) for b, _ in seg]
            if digit:
                seg[-1] = (seg[-1][0], int(digit) % 5)
            out.extend((r, mark_syllable(r)) for r in seg)
    return out


def syllables(text: str) -> list[Reading | None]:
    return [r for r, _ in typed_syllables(text)]


def mark_syllable(reading: Reading) -> str:
    """("hao", 3) -> "hǎo" (tone mark on the vowel the pinyin rules choose)."""
    base, tone = reading
    if tone not in _TONE_CHARS:
        return base
    for target in ("a", "e", "ou"):
        if target in base:
            idx = base.index(target[0])
            break
    else:
        idx = max((i for i, ch in enumerate(base) if ch in "aeiouü"), default=-1)
    if idx < 0:
        return base
    return unicodedata.normalize("NFC", base[: idx + 1] + _TONE_CHARS[tone] + base[idx + 1 :])


def zh_units(text: str) -> list[str]:
    """Display units of a Chinese sentence: one per Han character, one per Latin / digit run."""
    units: list[str] = []
    run = ""
    for ch in unicodedata.normalize("NFC", text or ""):
        if is_han(ch):
            if run:
                units.append(run)
                run = ""
            units.append(ch)
        elif ch.isalnum():
            run += ch
        elif run:
            units.append(run)
            run = ""
    if run:
        units.append(run)
    return units


def align_pinyin(zh: str, pinyin: str) -> dict[str, Any] | None:
    """Align a sentence with its pinyin.

    Returns ``{"units": [{"t": 我, "r": ("wo", 3) | None, "w": word index}],
    "words": [{"t": "医生", "roman": "yīshēng", "units": [i, j]}]}`` or ``None`` when the two do
    not line up (the caller then simply has no readings for that sentence)."""
    units = zh_units(zh)
    words = pinyin_words(pinyin)
    if not units or not words:
        return None
    options = [_word_options(w) for w in words]
    dead: set[tuple[int, int]] = set()

    def walk(wi: int, ui: int) -> list[list[Reading | None]] | None:
        if wi == len(words):
            return [] if ui == len(units) else None
        if (wi, ui) in dead or ui >= len(units):
            return None
        if not is_han(units[ui][0]):
            if words[wi].casefold() == units[ui].casefold():
                rest = walk(wi + 1, ui + 1)
                if rest is not None:
                    return [[None]] + rest
            dead.add((wi, ui))
            return None
        for seg in options[wi]:
            n = len(seg)
            if ui + n > len(units) or not all(is_han(u[0]) for u in units[ui : ui + n]):
                continue
            rest = walk(wi + 1, ui + n)
            if rest is not None:
                return [list(seg)] + rest
        dead.add((wi, ui))
        return None

    path = walk(0, 0)
    if path is None:
        return None
    out_units: list[dict[str, Any]] = []
    out_words: list[dict[str, Any]] = []
    for wi, seg in enumerate(path):
        start = len(out_units)
        for reading in seg:
            out_units.append({"t": units[len(out_units)], "r": reading, "w": wi})
        out_words.append({
            "t": "".join(u["t"] for u in out_units[start:]),
            "roman": words[wi],
            "units": [start, len(out_units)],
        })
    return {"units": out_units, "words": out_words}


# Frequent characters a recogniser swaps (same or nearly the same sound). Content readings are
# added on top; this list only makes sure the usual suspects are known from the first run.
_SEED = (
    "他ta1 她ta1 它ta1 在zai4 再zai4 做zuo4 作zuo4 坐zuo4 座zuo4 哪na3 那na4 的de0 地de0 得de0 "
    "是shi4 事shi4 试shi4 十shi2 时shi2 吗ma0 嘛ma0 妈ma1 马ma3 买mai3 卖mai4 你ni3 您nin2 "
    "有you3 又you4 右you4 药yao4 要yao4 疼teng2 痛tong4 头tou2 吃chi1 次ci4 四si4 是shi4 "
    "一yi1 医yi1 以yi3 已yi3 意yi4 二er4 儿er2 了le0 乐le4 和he2 喝he1 话hua4 化hua4 会hui4 回hui2 "
    "问wen4 闻wen2 请qing3 清qing1 进jin4 近jin4 今jin1 象xiang4 像xiang4 向xiang4 想xiang3"
)


class ZhTable:
    """Readings seen for each character."""

    def __init__(self) -> None:
        self._r: dict[str, dict[Reading, int]] = {}
        self.pairs = 0
        self.failed = 0
        for item in _SEED.split():
            self.add(item[0], item[1:-1], int(item[-1]), weight=0)

    def add(self, ch: str, base: str, tone: int, *, weight: int = 1) -> None:
        if not ch or not base or base == ERHUA and ch != "儿":
            return
        slot = self._r.setdefault(ch, {})
        slot[(base, int(tone))] = slot.get((base, int(tone)), 0) + weight

    def add_pair(self, zh: str, pinyin: str) -> bool:
        aligned = align_pinyin(zh, pinyin)
        self.pairs += 1
        if aligned is None:
            self.failed += 1
            return False
        for unit in aligned["units"]:
            if unit["r"] is not None:
                self.add(unit["t"], unit["r"][0], unit["r"][1])
        return True

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str]]) -> "ZhTable":
        table = cls()
        for zh, pinyin in pairs:
            if zh and pinyin:
                table.add_pair(str(zh), str(pinyin))
        return table

    def __len__(self) -> int:
        return len(self._r)

    def readings(self, ch: str) -> list[Reading]:
        slot = self._r.get(ch) or {}
        return sorted(slot, key=lambda r: (-slot[r], r))

    def roman(self, ch: str) -> str:
        """The most common reading with its tone mark ("" when unknown)."""
        got = self.readings(ch)
        return mark_syllable(got[0]) if got else ""

    def compare(self, expected: str, heard: str, expected_reading: Reading | None = None) -> tuple[str, dict[str, Any] | None]:
        """("ok" | "near" | "miss", tone note for "near")."""
        if expected == heard:
            return "ok", None
        want = [expected_reading] if expected_reading else self.readings(expected)
        got = self.readings(heard)
        if not want or not got:
            return "miss", None
        # A neutral-tone syllable has no contour of its own: any tone of that syllable matches it.
        if any(w[0] == g[0] and (w[1] == g[1] or w[1] == 0) for w in want for g in got):
            return "ok", None
        for w in want:
            for g in got:
                if w[0] == g[0]:
                    return "near", {"syllable": w[0], "want": w[1], "got": g[1]}
        return "miss", None

    def compare_syllable(self, expected: Reading | None, typed: Reading | None) -> tuple[str, dict[str, Any] | None]:
        """Typed pinyin against the expected reading (tone ``-1`` = typed without a tone)."""
        if expected is None or typed is None:
            return "miss", None
        if expected[0] != typed[0]:
            return "miss", None
        if expected[1] == typed[1] or expected[1] == 0:
            return "ok", None  # a neutral-tone syllable is written without a tone mark
        return "near", {"syllable": expected[0], "want": expected[1], "got": typed[1]}


def tone_hint_vi(char: str, note: dict[str, Any]) -> str:
    want = TONE_NAMES_VI.get(int(note.get("want", 0)), "")
    got = int(note.get("got", -1))
    roman = mark_syllable((str(note.get("syllable", "")), int(note.get("want", 0))))
    if got < 0:
        return f"«{char}» ({roman}): đúng âm, thiếu dấu thanh, cần {want}"
    return f"«{char}» ({roman}): đúng âm, khác thanh điệu, cần {want}"
