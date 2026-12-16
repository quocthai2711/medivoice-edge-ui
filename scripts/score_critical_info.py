"""Critical-information accuracy of an eval-mode run against the organizers' references.

    python scripts/score_critical_info.py <pair_dir> [<pair_dir> ...]

Items are taken from the reference translation (target language); the delivered translation
(result.csv output_text of an "ok" row; any other status counts as wrong) must keep them:

  numbers   the multiset of number VALUES (numerals and spelled-out numbers, parsed for
            vi/en/zh/ko; clock times and years included) equals the reference's. A lone
            "một"/"one"/"a" (article use) is not counted as a number.
  negation  the translation is negated when the reference is (for X->vi: when the source
            is, because the Vietnamese references carry no punctuation); Vietnamese question
            particles "... không?", "... chưa?", "hay không" are not negation.
  units     measurement units of the reference (mg, ml, kg, km, cm, %, degrees, tablets,
            litres, metres, dollars, dong, ...) are all in the translation.
  names     capitalised proper names / codes of an English reference (not sentence-initial)
            appear in the translation.

Accuracy = correct / items. Writes <pair_dir>/critical_info.json with per-direction results
and up to 8 failures per category.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

VI_D = {"một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
        "bảy": 7, "tám": 8, "chín": 9, "mười": 10, "mươi": None, "trăm": 100, "nghìn": 1000, "ngàn": 1000,
        "triệu": 10**6, "tỷ": 10**9, "tỉ": 10**9, "linh": None, "lẻ": None, "rưỡi": None, "bẩy": 7}
EN_D = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
        "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
        "hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
ZH_D = {"半": 30, "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
        "十": 10, "百": 100, "千": 1000, "万": 10**4, "亿": 10**8}
KO_NATIVE = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5, "여섯": 6,
             "일곱": 7, "여덟": 8, "아홉": 9, "열": 10, "스무": 20, "스물": 20, "서른": 30, "마흔": 40, "쉰": 50}
KO_COUNTER = r"(알|개|명|번|시간|시|살|잔|장|병|권|마리|분|사람|정거장|층|박|잔씩|알씩|개씩)"
KO_D = {"영": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9, "십": 10,
        "백": 100, "천": 1000, "만": 10**4}
NEG = {
    "vi": re.compile(r"\b(không|chẳng|chả|chưa|đừng|chớ|cấm)\b"),
    "en": re.compile(r"\b(not|no|never|none|nothing|nobody|cannot|without|neither|nor)\b|n't\b"),
    "zh": re.compile(r"[不没别未无莫勿]"),
    "ko": re.compile(r"(안 |않|못|없|말아|마세요|말고|아니)"),
}
VI_Q = re.compile(r"(\b(được|có|hay|phải|đúng|xong|chưa)\s+)?\b(không|chưa)\s*$|\bhay\s+không\b|\bcó\s+\w+(\s+\w+){0,6}\s+không\s*$")
UNITS = {
    "vi": {"mg": r"mg|mi ?li ?gam|miligam", "ml": r"ml|mi ?li ?lít|mililít", "kg": r"kg|ki ?lô ?gam|ký|cân",
           "km": r"km|ki ?lô ?mét|cây số", "cm": r"cm|xăng ?ti ?mét", "%": r"%|phần trăm", "độ": r"độ",
           "viên": r"viên", "lít": r"lít", "mét": r"mét", "đô": r"đô( la)?|usd", "đồng": r"đồng"},
    "en": {"mg": r"mg|milligrams?", "ml": r"ml|millilit(?:er|re)s?", "kg": r"kg|kilo(?:gram)?s?|pounds?",
           "km": r"km|kilomet(?:er|re)s?|miles?", "cm": r"cm|centimet(?:er|re)s?|inch(?:es)?", "%": r"%|percent",
           "độ": r"degrees?", "viên": r"tablets?|pills?|capsules?", "lít": r"lit(?:er|re)s?", "mét": r"met(?:er|re)s?|feet|foot",
           "đô": r"dollars?|usd|\$", "đồng": r"dong|vnd"},
    # zh / ko: only units that cannot be another word (도 is also a particle, 米 is rice, ...)
    "zh": {"mg": r"毫克|mg", "ml": r"毫升|ml", "kg": r"公斤|千克|kg", "km": r"公里|千米|km", "cm": r"厘米|cm", "%": r"%|百分之",
           "đô": r"美元|美金", "đồng": r"越南盾|越盾"},
    "ko": {"mg": r"mg|밀리그램", "ml": r"ml|밀리리터", "kg": r"kg|킬로그램", "km": r"km|킬로미터", "cm": r"cm|센티미터",
           "%": r"%|퍼센트", "lít": r"리터", "đô": r"달러"},
}


def clean(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"\s+", " ", s).strip()


def _vi_values(words: list[str]) -> list[int]:
    vals, i = [], 0
    while i < len(words):
        w = words[i]
        if w not in VI_D:
            i += 1
            continue
        # "năm" = year when next to another number word or after "các/mấy/những"
        seq = []
        while i < len(words) and words[i] in VI_D:
            seq.append(words[i])
            i += 1
        if seq == ["một"] or seq == ["không"] or seq == ["tư"] or seq == ["năm"] or seq == ["lẻ"]:
            continue  # article "một", negation "không", "tư" (private), "năm" (year) alone
        if seq and seq[0] == "năm" and len(seq) > 1 and seq[1] in ("một", "hai") and len(seq) > 2:
            seq = seq[1:]  # "năm hai nghìn" = the year 2000
        total, cur = 0, 0
        for t in seq:
            v = VI_D[t]
            if t == "mươi":
                cur = (cur or 1) * 10
            elif t in ("linh", "lẻ"):
                pass
            elif t == "rưỡi":
                total, cur = total + cur, 0
                vals.append(total)
                total, cur = 0, 30  # "bảy rưỡi" = 7 and 30 (half past), like 7:30
            elif v in (100, 1000, 10**6, 10**9):
                if v == 100:
                    cur = (cur or 1) * 100
                else:
                    total += (cur or 1) * v
                    cur = 0
            else:
                cur += v
        vals.append(total + cur)
    return vals


def _en_values(words: list[str]) -> list[int]:
    vals, i = [], 0
    while i < len(words):
        if words[i] not in EN_D:
            i += 1
            continue
        seq = []
        while i < len(words) and (words[i] in EN_D or (words[i] == "and" and seq and i + 1 < len(words) and words[i + 1] in EN_D)):
            if words[i] != "and":
                seq.append(words[i])
            i += 1
        if seq == ["one"]:
            continue  # "one" as a pronoun/article is ambiguous
        total, cur = 0, 0
        for t in seq:
            v = EN_D[t]
            if v == 100:
                cur = (cur or 1) * 100
            elif v >= 1000:
                total += (cur or 1) * v
                cur = 0
            else:
                cur += v
        vals.append(total + cur)
    return vals


def _cjk_values(s: str, table: dict) -> list[int]:
    vals = []
    for m in re.finditer("[" + "".join(table) + "]+", s):
        seq = m.group(0)
        if len(seq) == 1 and seq in ("一", "일", "이", "사", "오", "구", "만", "천", "백", "十", "百", "千", "万"):
            continue  # single characters that are usually not numbers (一个, 이, 사, ...)
        total, cur = 0, 0
        for ch in seq:
            v = table[ch]
            if v in (10, 100, 1000):
                cur = (cur or 1) * v if cur < v else cur * v
                total += cur
                cur = 0
            elif ch == "半":
                vals.append(total + cur) if (total + cur) else None
                total, cur = 0, 30
            elif v >= 10**4:
                total = (total + cur or 1) * v
                cur = 0
            else:
                cur = cur * 10 + v if cur else v
        vals.append(total + cur)
    return vals


def num_values(s: str, lang: str) -> list:
    c = clean(s)
    c = re.sub(r"(\d)[.,](\d{3})\b", lambda m: m.group(1) + m.group(2), c)  # 15,000 / 15.000 -> 15000
    c = re.sub(r"(\d+)\s*만", lambda m: str(int(m.group(1)) * 10000), c)  # 2만 -> 20000
    c = re.sub(r"(\d{1,2}):(\d{2})", lambda m: f"{int(m.group(1))} {int(m.group(2))}" if int(m.group(2)) else m.group(1), c)
    c = re.sub(r"(\d+)\s*h\b", lambda m: m.group(1), c)  # 7h -> 7
    vals: list = [float(x.replace(",", ".")) if "." in x or "," in x else int(x) for x in re.findall(r"\d+(?:[.,]\d+)?", c)]
    c2 = re.sub(r"\d+(?:[.,]\d+)?", " ", c)
    if lang == "vi":
        vals += _vi_values(re.findall(r"\w+", c2))
    elif lang == "en":
        vals += _en_values(re.findall(r"[a-z]+", c2))
    elif lang == "zh":
        vals += _cjk_values(c2, ZH_D)
    elif lang == "ko":
        vals += _cjk_values(re.sub(r"[a-z\s]", "", c2), KO_D) if re.search(r"(십|백|천|만)", c2) else []
        for m in re.finditer(r"(?<![가-힣])(" + "|".join(sorted(KO_NATIVE, key=len, reverse=True)) + r")\s*" + KO_COUNTER, c2):
            vals.append(KO_NATIVE[m.group(1)])
    return sorted(vals, key=float)


def negated(s: str, lang: str) -> bool:
    c = clean(s)
    if lang == "vi":
        parts = re.split(r"[.?!,;]", c)
        return any(NEG["vi"].search(VI_Q.sub(" ", p.strip())) for p in parts if p.strip())
    return bool(NEG[lang].search(c))


def units(s: str, lang: str) -> set[str]:
    c = clean(s)
    out = set()
    for key, pat in UNITS[lang].items():
        if lang in ("zh", "ko"):
            if re.search(pat, c):
                out.add(key)
        elif re.search(rf"(?<![\wà-ỹ])(?:{pat})(?![\wà-ỹ])", c):
            out.add(key)
    if lang == "vi" and "đô" in out and not re.search(r"\d|\b(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|trăm|nghìn)\b", c):
        out.discard("đô")
    return out


def names(ref: str, lang: str) -> set[str]:
    if lang != "en":
        return set()
    out = set()
    for sent in re.split(r"[.?!]\s+", ref or ""):
        toks = re.findall(r"\b[\w][\w\-']*\b", sent)
        for i, t in enumerate(toks):
            if i == 0 or t in ("I", "I'm", "I'll", "I've", "I'd"):
                continue
            if t[:1].isupper() or re.search(r"[A-Za-z]\d|\d[A-Za-z]", t):
                out.add(t)
    return out


def score(pair_dir: Path, out_name: str = "selftest_output") -> dict:
    refs = {r["id"]: r for r in (json.loads(x) for x in (pair_dir / "refs.jsonl").read_text(encoding="utf-8").splitlines() if x)}
    res = {r["id"]: r for r in csv.DictReader(open(pair_dir / out_name / "result.csv", encoding="utf-8"))}
    keys = ("numbers", "negation", "units", "names")
    cats = {k: [0, 0] for k in keys}
    by_dir: dict[str, dict] = {}
    fails: dict[str, list] = {k: [] for k in keys}
    for rid, r in refs.items():
        d = r["direction"]
        tgt = d[3:]
        ref = r["ref"]
        row = res.get(rid, {})
        hyp = row.get("output_text", "") if row.get("status") == "ok" else ""
        dd = by_dir.setdefault(d, {k: [0, 0] for k in keys})
        checks = []
        rv = num_values(ref, tgt)
        if rv:
            checks.append(("numbers", Counter(map(float, num_values(hyp, tgt))) == Counter(map(float, rv))))
        # Vietnamese references are unpunctuated, so a question particle "không" cannot be told
        # from negation there: for X->vi the item is detected on the source sentence instead.
        src = d[:2]
        if (negated(r["source"], src) if tgt == "vi" else negated(ref, tgt)):
            checks.append(("negation", negated(hyp, tgt)))
        u = units(ref, tgt)
        if u:
            checks.append(("units", u <= units(hyp, tgt)))
        n = names(ref, tgt)
        if n:
            hl = clean(hyp)
            checks.append(("names", all(x.lower() in hl for x in n)))
        for k, ok in checks:
            cats[k][1] += 1
            dd[k][1] += 1
            if ok:
                cats[k][0] += 1
                dd[k][0] += 1
            elif len(fails[k]) < 8:
                fails[k].append({"id": rid, "ref": ref, "hyp": hyp})

    def fmt(c):
        return {k: {"correct": v[0], "items": v[1], "accuracy": round(100 * v[0] / v[1], 1) if v[1] else None} for k, v in c.items()}

    tc = sum(v[0] for v in cats.values())
    tn = sum(v[1] for v in cats.values())
    out = {"overall": {"correct": tc, "items": tn, "accuracy": round(100 * tc / tn, 1) if tn else None},
           "categories": fmt(cats), "by_direction": {d: fmt(c) for d, c in by_dir.items()}, "failures": fails}
    (pair_dir / "critical_info.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        o = score(Path(p))
        print(p, json.dumps({"overall": o["overall"], "by_direction": o["by_direction"]}, ensure_ascii=False))
