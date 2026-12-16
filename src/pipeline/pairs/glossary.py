"""Glossary hints from ``configs/medical_terms/drug_lexicon.json`` (vi/en/zh/ko columns).

For a source sentence, every lexicon spelling found in it (longest first, no overlaps) maps to
the canonical target spelling (first entry of the target column). HY-MT1.5 receives these
pairs through its documented terminology-intervention prompt; backends without that ability
ignore them.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힣]")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


class Glossary:
    def __init__(self, entries: list[dict], max_terms: int = 8):
        self.entries = entries
        self.max_terms = int(max_terms)

    @classmethod
    def from_file(cls, path: str | Path, max_terms: int = 8) -> "Glossary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = list(data.get("entries", [])) + list(data.get("phrases", []))
        return cls(entries, max_terms=max_terms)

    def match(self, text: str, src: str, tgt: str) -> list[tuple[str, str]]:
        if not text or not self.entries:
            return []
        low = _norm(text)
        cands = []
        for e in self.entries:
            targets = e.get(tgt) or []
            if not targets:
                continue
            for spelling in e.get(src) or []:
                if not spelling:
                    continue
                s = _norm(spelling)
                if _CJK.search(s) and len(s) == 1:
                    # one-character CJK terms are counters (2포, 两袋): require a number before,
                    # so 포장 / 포함 / 口袋 do not match
                    pat = rf"(?:(?<=[0-9一二两三四五六七八九十半几])|(?<=[0-9]\s)){re.escape(s)}(?![가-힣])"
                elif _CJK.search(s):
                    pat = re.escape(s)
                else:  # whole words for alphabetic scripts
                    pat = rf"(?<!\w){re.escape(s)}(?!\w)"
                for m in re.finditer(pat, low):
                    cands.append((m.start(), m.end(), text[m.start():m.end()], targets[0]))
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
        taken: list[tuple[int, int]] = []
        out: list[tuple[str, str]] = []
        for start, end, surface, target in cands:
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            if (surface, target) not in out:
                out.append((surface, target))
            if len(out) >= self.max_terms:
                break
        return out
