"""Align and score a recorded MediVoice session against a reference clinical scenario.

Real live demos rarely stay 1-to-1 with a written script: VAD or speaker pauses may split
one scenario sentence into 2-3 turns (1:2, 1:3), fast speech may merge 2-3 scenario
sentences into 1 turn (2:1, 3:1), a line may be skipped/missed (1:0), or an extra turn may
appear from background noise or a speaker repeating a misheard/blocked line (0:1).

Usage:
    .venv\\Scripts\\python.exe scripts\\score_session_scenario.py \\
        --session medivoice_session_20261114_140000.json \\
        --scenario data/scenarios/emergency_visit.jsonl \\
        --out data/reports/scenario_eval/demo_run_1

Accepted ``--session`` formats:
    * ``/api/session/export.json`` (or ``/api/history`` JSON)
    * ``/api/session/export.csv`` (UTF-8 with or without BOM)
    * ``logs/benchmark/turns_<YYYYMMDD>.jsonl`` (requires ``MEDIVOICE_LOG_TEXT=1``)

Outputs written to ``--out`` (default ``data/reports/scenario_eval/<YYYYMMDD_HHMMSS>``):
    * ``summary.json`` — structured metrics (BLEU/chrF2, WER/CER, LID, segmentation, latency)
    * ``report.md``    — Vietnamese markdown report including top 15 worst/flagged turns
    * ``per_turn.csv`` — UTF-8 BOM CSV for Excel inspection
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    _FAST_EDIT_DISTANCE = _RFLevenshtein.distance
except Exception:  # pragma: no cover - pure-Python fallback when rapidfuzz is absent
    _FAST_EDIT_DISTANCE = None

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FILLERS = frozenset(
    {"um", "uh", "erm", "er", "hmm", "mm", "ah", "oh", "okey", "doke", "ừm", "ờ", "à", "ừ"}
)

PER_TURN_COLUMNS: tuple[str, ...] = (
    "alignment_type",
    "ref_turn_ids",
    "app_request_ids",
    "scene",
    "speaker",
    "expected_lang",
    "detected_lang",
    "lid_ok",
    "ref_source",
    "app_asr",
    "asr_wer",
    "asr_cer",
    "ref_translation",
    "app_translation",
    "turn_chrf2",
    "safety_status",
    "asr_ms",
    "mt_ms",
    "tts_first_ms",
    "total_ms",
    "flags",
)

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_PUNCT_SPACE_RE = re.compile(r"[\s\u3000]+|[^\w]", re.UNICODE)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class ScenarioTurn:
    turn_id: str
    scene_id: str = ""
    scene_title: str = ""
    speaker: str = ""
    role: str = ""
    source_lang: str = "vi"
    target_lang: str = "en"
    source_text: str = ""
    reference_translation: str = ""


@dataclass
class SessionTurn:
    turn_index: int
    request_id: int | str
    time: str = ""
    direction: str = ""
    source_lang: str = ""
    target_lang: str = ""
    source_text: str = ""
    translated_text: str = ""
    safety_status: str = "ok"
    safety_codes: list[str] = field(default_factory=list)
    origin: str = ""
    engine: str = ""
    asr_confidence: float | None = None
    asr_ms: float | None = None
    mt_ms: float | None = None
    tts_first_ms: float | None = None
    total_ms: float | None = None


@dataclass
class AlignedRow:
    alignment_type: str
    ref_turns: list[ScenarioTurn]
    app_turns: list[SessionTurn]
    ref_turn_ids: str
    app_request_ids: str
    scene: str
    speaker: str
    expected_lang: str
    detected_lang: str
    lid_ok: bool | None
    ref_source: str
    app_asr: str
    asr_wer: float | None
    asr_cer: float | None
    ref_translation: str
    app_translation: str
    turn_chrf2: float | None
    safety_status: str
    asr_ms: float | None
    mt_ms: float | None
    tts_first_ms: float | None
    total_ms: float | None
    flags: list[str] = field(default_factory=list)
    note: str = ""

    def to_csv_dict(self) -> dict[str, Any]:
        return {
            "alignment_type": self.alignment_type,
            "ref_turn_ids": self.ref_turn_ids,
            "app_request_ids": self.app_request_ids,
            "scene": self.scene,
            "speaker": self.speaker,
            "expected_lang": self.expected_lang,
            "detected_lang": self.detected_lang,
            "lid_ok": "" if self.lid_ok is None else str(self.lid_ok),
            "ref_source": self.ref_source,
            "app_asr": self.app_asr,
            "asr_wer": "" if self.asr_wer is None else round(self.asr_wer, 4),
            "asr_cer": "" if self.asr_cer is None else round(self.asr_cer, 4),
            "ref_translation": self.ref_translation,
            "app_translation": self.app_translation,
            "turn_chrf2": "" if self.turn_chrf2 is None else round(self.turn_chrf2, 2),
            "safety_status": self.safety_status,
            "asr_ms": "" if self.asr_ms is None else round(self.asr_ms, 1),
            "mt_ms": "" if self.mt_ms is None else round(self.mt_ms, 1),
            "tts_first_ms": "" if self.tts_first_ms is None else round(self.tts_first_ms, 1),
            "total_ms": "" if self.total_ms is None else round(self.total_ms, 1),
            "flags": ",".join(self.flags),
        }


# ---------------------------------------------------------------------------
# Parsing helpers & file loaders
# ---------------------------------------------------------------------------
def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_direction_langs(direction: str) -> tuple[str, str]:
    raw = str(direction or "").strip().lower()
    if not raw:
        return "", ""
    for sep in ("_to_", "->", "→", "-"):
        if sep in raw:
            a, _, b = raw.partition(sep)
            a, b = a.strip(), b.strip()
            if a and b:
                return a, b
    return "", ""


def _guess_lang_from_text(text: str) -> str:
    if _HANGUL_RE.search(text):
        return "ko"
    if _HAN_RE.search(text):
        return "zh"
    if _VI_DIACRITIC_RE.search(text):
        return "vi"
    return "en"


def _parse_codes(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [tok for tok in re.split(r"[,;\s]+", str(raw).strip()) if tok]


def _normalize_session_record(raw: dict[str, Any], default_idx: int) -> SessionTurn:
    dir_src, dir_tgt = _parse_direction_langs(str(raw.get("direction") or ""))
    src_lang = str(
        raw.get("source_lang")
        or raw.get("detected_lang")
        or raw.get("got_lang")
        or raw.get("lang")
        or dir_src
        or ""
    ).strip().lower()
    tgt_lang = str(raw.get("target_lang") or dir_tgt or "").strip().lower()
    if src_lang and not tgt_lang:
        tgt_lang = "en" if src_lang == "vi" else "vi"
    direction = str(raw.get("direction") or (f"{src_lang}_to_{tgt_lang}" if src_lang and tgt_lang else ""))

    codes = _parse_codes(raw.get("safety_codes") if "safety_codes" in raw else raw.get("codes") or raw.get("safety_issue_codes"))
    origin = str(raw.get("origin") or "")
    status = str(raw.get("safety_status") or raw.get("kind") or raw.get("outcome") or "").strip().lower()
    if not status:
        safety_passed = raw.get("safety_passed")
        if origin == "ERROR":
            status = "error"
        elif safety_passed is False or origin == "BLOCKED":
            status = "blocked"
        elif codes:
            status = "advisory"
        else:
            status = "ok"

    src_text = str(
        raw.get("source_text")
        if raw.get("source_text") is not None
        else (raw.get("asr") if raw.get("asr") is not None else raw.get("asr_text") or raw.get("transcript") or "")
    ).strip()
    tgt_text = str(
        raw.get("translated_text")
        if raw.get("translated_text") is not None
        else (raw.get("out") if raw.get("out") is not None else raw.get("mt_text") or raw.get("translation") or "")
    ).strip()
    if status in ("blocked", "error"):
        tgt_text = ""

    asr_ms = _opt_float(raw.get("asr_ms"))
    mt_ms = _opt_float(raw.get("mt_ms"))
    norm_ms = _opt_float(raw.get("norm_ms"))
    if mt_ms is not None and norm_ms is not None and "safety_status" not in raw:
        mt_ms = round(mt_ms + norm_ms, 1)
    tts_first_ms = _opt_float(
        raw.get("tts_first_ms") if raw.get("tts_first_ms") is not None else raw.get("first_audio_ms")
    )
    total_ms = _opt_float(
        raw.get("total_ms") if raw.get("total_ms") is not None else raw.get("machine_turn_ms")
    )
    if total_ms is None and tts_first_ms is not None:
        total_ms = round((asr_ms or 0.0) + (mt_ms or 0.0) + tts_first_ms, 1)

    req_raw = raw.get("request_id", raw.get("turn_index", raw.get("id", default_idx)))
    try:
        req_id: int | str = int(req_raw)
    except (TypeError, ValueError):
        req_id = str(req_raw)

    t_idx_raw = raw.get("turn_index", default_idx)
    try:
        t_idx = int(t_idx_raw)
    except (TypeError, ValueError):
        t_idx = default_idx

    return SessionTurn(
        turn_index=t_idx,
        request_id=req_id,
        time=str(raw.get("time") or raw.get("timestamp") or ""),
        direction=direction,
        source_lang=src_lang,
        target_lang=tgt_lang,
        source_text=src_text,
        translated_text=tgt_text,
        safety_status=status,
        safety_codes=codes,
        origin=origin,
        engine=str(raw.get("engine") or raw.get("engine_label") or ""),
        asr_confidence=_opt_float(raw.get("asr_confidence") if "asr_confidence" in raw else raw.get("conf")),
        asr_ms=asr_ms,
        mt_ms=mt_ms,
        tts_first_ms=tts_first_ms,
        total_ms=total_ms,
    )


def load_session(path: str | Path) -> list[SessionTurn]:
    """Load session turns from exported ``.json``, exported ``.csv``, or ``turns_*.jsonl``."""
    p = Path(path)
    suffix = p.suffix.lower()
    text = p.read_text(encoding="utf-8-sig")

    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        return [_normalize_session_record(row, idx) for idx, row in enumerate(reader, start=1)]

    if suffix == ".json":
        doc = json.loads(text)
        if isinstance(doc, list):
            items = doc
        elif isinstance(doc, dict):
            items = doc.get("turns") if "turns" in doc else doc.get("items", [])
        else:
            raise ValueError(f"Định dạng JSON phiên không hợp lệ: {p}")
        return [_normalize_session_record(row, idx) for idx, row in enumerate(items, start=1)]

    if suffix == ".jsonl":
        raw_lines = [json.loads(line) for line in text.splitlines() if line.strip()]
        has_events = any(isinstance(r, dict) and r.get("event") in ("translate", "tts") for r in raw_lines)
        if not has_events:
            return [_normalize_session_record(row, idx) for idx, row in enumerate(raw_lines, start=1)]

        turns: list[SessionTurn] = []
        latest_by_req: dict[int | str, SessionTurn] = {}
        redacted_count = 0
        for row in raw_lines:
            ev = row.get("event")
            if ev == "translate":
                if "source_text" not in row and int(row.get("source_chars") or 0) > 0:
                    redacted_count += 1
                turn = _normalize_session_record(row, len(turns) + 1)
                turns.append(turn)
                latest_by_req[turn.request_id] = turn
            elif ev == "tts":
                rid_raw = row.get("request_id")
                try:
                    rid: int | str = int(rid_raw)
                except (TypeError, ValueError):
                    rid = str(rid_raw)
                target = latest_by_req.get(rid)
                if target is not None:
                    first_ms = _opt_float(row.get("first_audio_ms"))
                    mach_ms = _opt_float(row.get("machine_turn_ms"))
                    if first_ms is not None:
                        target.tts_first_ms = round(first_ms, 1)
                    if mach_ms is not None:
                        target.total_ms = round(mach_ms, 1)
                    elif target.tts_first_ms is not None:
                        target.total_ms = round(
                            (target.asr_ms or 0.0) + (target.mt_ms or 0.0) + target.tts_first_ms, 1
                        )
        if turns and redacted_count == len(turns) and all(not t.source_text for t in turns):
            raise ValueError(
                f"File {p} không chứa nội dung văn bản (source_text). "
                "Hãy đặt MEDIVOICE_LOG_TEXT=1 hoặc xuất phiên trực tiếp từ nút 'Xuất phiên' trên giao diện."
            )
        return turns

    raise ValueError(f"Đuôi file phiên không hỗ trợ ({suffix}): cần .json, .csv hoặc .jsonl")


def _normalize_scenario_record(raw: dict[str, Any], default_idx: int, fallback_other_lang: str = "en") -> ScenarioTurn:
    turn_id = str(
        raw.get("turn_id")
        or raw.get("id")
        or raw.get("turn_index")
        or raw.get("index")
        or raw.get("no")
        or default_idx
    ).strip()
    scene_id = str(raw.get("scene_id") or raw.get("scene") or raw.get("section_id") or "").strip()
    scene_title = str(raw.get("scene_title") or raw.get("scene_name") or raw.get("title") or "").strip()
    speaker = str(raw.get("speaker") or raw.get("actor") or raw.get("person") or "").strip()
    role = str(raw.get("role") or raw.get("speaker_role") or "").strip()

    dir_src, dir_tgt = _parse_direction_langs(str(raw.get("direction") or ""))
    src_lang = str(
        raw.get("source_lang") or raw.get("lang") or raw.get("src_lang") or raw.get("spoken_lang") or dir_src or ""
    ).strip().lower()
    tgt_lang = str(raw.get("target_lang") or raw.get("tgt_lang") or raw.get("ref_lang") or dir_tgt or "").strip().lower()

    src_text = ""
    for k in ("source_text", "text", "source", "gold", "utterance"):
        if raw.get(k) is not None and str(raw.get(k)).strip():
            src_text = str(raw[k]).strip()
            break
    if not src_text and src_lang and raw.get(src_lang):
        src_text = str(raw[src_lang]).strip()
    if not src_text:
        for lk in ("vi", "en", "zh", "ko"):
            if raw.get(lk):
                src_text = str(raw[lk]).strip()
                if not src_lang:
                    src_lang = lk
                break

    if not src_lang:
        src_lang = _guess_lang_from_text(src_text) if src_text else "vi"

    ref_trans = ""
    for k in ("reference_translation", "ref", "reference", "target_text", "expected_translation", "translation"):
        if raw.get(k) is not None and str(raw.get(k)).strip():
            ref_trans = str(raw[k]).strip()
            break
    if not ref_trans:
        if src_lang == "vi":
            for lk in ("en_ref", "zh_ref", "ko_ref", "en", "zh", "ko"):
                if raw.get(lk):
                    ref_trans = str(raw[lk]).strip()
                    if not tgt_lang:
                        tgt_lang = lk.removesuffix("_ref")
                    break
        else:
            for lk in ("vi_ref", "vi"):
                if raw.get(lk):
                    ref_trans = str(raw[lk]).strip()
                    if not tgt_lang:
                        tgt_lang = "vi"
                    break

    if not tgt_lang:
        if src_lang == "vi":
            tgt_lang = fallback_other_lang if fallback_other_lang != "vi" else "en"
        else:
            tgt_lang = "vi"

    return ScenarioTurn(
        turn_id=turn_id,
        scene_id=scene_id,
        scene_title=scene_title,
        speaker=speaker,
        role=role,
        source_lang=src_lang,
        target_lang=tgt_lang,
        source_text=src_text,
        reference_translation=ref_trans,
    )


def load_scenario(path: str | Path) -> list[ScenarioTurn]:
    """Load reference scenario turns from ``.jsonl``, ``.json``, or ``.csv``."""
    p = Path(path)
    suffix = p.suffix.lower()
    text = p.read_text(encoding="utf-8-sig")

    if suffix == ".csv":
        raw_rows = list(csv.DictReader(io.StringIO(text)))
    elif suffix == ".json":
        doc = json.loads(text)
        raw_rows = doc if isinstance(doc, list) else doc.get("turns", doc.get("items", []))
    elif suffix == ".jsonl":
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raise ValueError(f"Đuôi file kịch bản không hỗ trợ ({suffix}): cần .jsonl, .json hoặc .csv")

    other_langs = {
        str(r.get("source_lang") or r.get("lang") or r.get("target_lang") or "").strip().lower()
        for r in raw_rows
        if isinstance(r, dict)
    } - {"", "vi"}
    fallback_other = next(iter(sorted(other_langs)), "en")
    return [
        _normalize_scenario_record(row, idx, fallback_other_lang=fallback_other)
        for idx, row in enumerate(raw_rows, start=1)
    ]


# ---------------------------------------------------------------------------
# Normalization & edit/similarity functions
# ---------------------------------------------------------------------------
def _safe_verbalize(text: str, lang: str) -> str:
    if not text or lang not in ("vi", "en"):
        return text or ""
    try:
        from src.pipeline.number_verbalizer import verbalize_numbers

        return verbalize_numbers(text, lang)
    except Exception:
        return text


def btc_form(text: str) -> str:
    """BTC-normalized form: NFC, lowercase, punctuation stripped, whitespace collapsed."""
    normed = unicodedata.normalize("NFC", text or "").casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", normed).split())


def normalize_asr_words(text: str, lang: str) -> list[str]:
    """Normalized word tokens for WER (reuses number verbalization from scripts/eval_asr.py)."""
    verbalized = _safe_verbalize(text or "", lang)
    normed = unicodedata.normalize("NFC", verbalized).casefold().replace("'", "").replace("’", "")
    cleaned = re.sub(r"[^\w\s]", " ", normed)
    if lang == "zh" or (_HAN_RE.search(cleaned) and " " not in cleaned.strip()):
        return [ch for ch in cleaned if not ch.isspace()]
    return [w for w in cleaned.split() if w not in FILLERS]


def normalize_asr_chars(text: str, lang: str) -> str:
    """Normalized character sequence for CER (numbers verbalized for vi/en, spaces/punct stripped)."""
    verbalized = _safe_verbalize(text or "", lang)
    normed = unicodedata.normalize("NFKC", verbalized).casefold()
    return _PUNCT_SPACE_RE.sub("", normed)


_CHOSEONG = (
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s",
    "ss", "", "j", "jj", "ch", "k", "t", "p", "h",
)
_JUNGSEONG = (
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa",
    "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
)
_JONGSEONG = (
    "", "k", "k", "ks", "n", "nj", "nh", "t", "l", "lk", "lm", "lb", "ls", "lt",
    "lp", "lh", "m", "p", "ps", "t", "t", "ng", "t", "t", "k", "t", "p", "h",
)


def ascii_fold(text: str) -> str:
    """Fold Vietnamese/Latin diacritics and Hangul syllables to phonetic ASCII; keep Hanzi intact."""
    if not text:
        return ""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    out: list[str] = []
    for ch in replaced:
        code = ord(ch)
        if 0x00C0 <= code <= 0x1EFF:
            base = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
            out.append(base)
        elif 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            lead = idx // 588
            vowel = (idx % 588) // 28
            tail = idx % 28
            out.append(_CHOSEONG[lead] + _JUNGSEONG[vowel] + _JONGSEONG[tail])
        else:
            out.append(ch)
    return "".join(out)


def edit_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Levenshtein edit distance (C++ SIMD via rapidfuzz when available, pure-Python fallback)."""
    if _FAST_EDIT_DISTANCE is not None:
        return int(_FAST_EDIT_DISTANCE(seq_a, seq_b))
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    d = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        prev, d[0] = d[0], i
        for j, item_b in enumerate(seq_b, start=1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (item_a != item_b))
            prev, d[j] = d[j], cur
    return d[-1]


def _precompute_ngram_counters(s: str, max_n: int) -> tuple[tuple[int, Counter[str], int], ...]:
    if not s:
        return ()
    out: list[tuple[int, Counter[str], int]] = []
    for n in range(1, min(max_n, len(s)) + 1):
        total = len(s) - n + 1
        out.append((n, Counter(s[k : k + n] for k in range(total)), total))
    return tuple(out)


def _ngram_f1_from_counters(
    ng_a: tuple[tuple[int, Counter[str], int], ...],
    ng_b: tuple[tuple[int, Counter[str], int], ...],
    len_a: int,
    len_b: int,
    max_n: int,
) -> float:
    if len_a == 0 and len_b == 0:
        return 1.0
    if len_a == 0 or len_b == 0:
        return 0.0
    min_n = 1 if min(len_a, len_b) < 2 else 2
    hi_n = min(max_n, max(len_a, len_b))
    scores: list[float] = []
    idx_a = 0
    idx_b = 0
    na = len(ng_a)
    nb = len(ng_b)
    for n in range(min_n, hi_n + 1):
        while idx_a < na and ng_a[idx_a][0] < n:
            idx_a += 1
        while idx_b < nb and ng_b[idx_b][0] < n:
            idx_b += 1
        if idx_a >= na or idx_b >= nb or ng_a[idx_a][0] != n or ng_b[idx_b][0] != n:
            continue
        _, ca, tot_a = ng_a[idx_a]
        _, cb, tot_b = ng_b[idx_b]
        # Fast inline intersection without allocating a temporary Counter
        if len(ca) <= len(cb):
            small, big = ca, cb
        else:
            small, big = cb, ca
        overlap = 0
        for k, va in small.items():
            vb = big.get(k)
            if vb:
                overlap += va if va < vb else vb
        if overlap == 0:
            scores.append(0.0)
        else:
            prec = overlap / tot_b
            rec = overlap / tot_a
            scores.append(2.0 * prec * rec / (prec + rec))
    return sum(scores) / len(scores) if scores else 0.0


def _char_ngram_f1(a: str, b: str, max_n: int = 4) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return _ngram_f1_from_counters(
        _precompute_ngram_counters(a, max_n),
        _precompute_ngram_counters(b, max_n),
        len(a),
        len(b),
        max_n,
    )


@lru_cache(maxsize=16384)
def _extract_text_features(
    text: str,
    lang_hint: str,
) -> tuple[
    tuple[str, ...],
    str,
    str,
    str,
    frozenset[str],
    tuple[tuple[int, Counter[str], int], ...],
    tuple[tuple[int, Counter[str], int], ...],
]:
    words = tuple(normalize_asr_words(text, lang_hint))
    chars = normalize_asr_chars(text, lang_hint)
    fold = ascii_fold(chars)
    joined = " ".join(words) or chars
    bi_fold = frozenset(fold[k : k + 2] for k in range(len(fold) - 1)) if len(fold) >= 2 else frozenset()
    return (
        words,
        chars,
        fold,
        joined,
        bi_fold,
        _precompute_ngram_counters(joined, 4),
        _precompute_ngram_counters(fold, 3),
    )


def alignment_similarity(
    ref_text: str,
    app_text: str,
    lang_hint: str = "vi",
    *,
    min_needed: float = 0.0,
) -> float:
    """Language-agnostic similarity in [0, 1] for aligning noisy ASR against scenario text."""
    r_words, r_chars, r_fold, r_joined, r_bi, r_ng, r_fng = _extract_text_features(ref_text, lang_hint)
    a_words, a_chars, a_fold, a_joined, a_bi, a_ng, a_fng = _extract_text_features(app_text, lang_hint)

    if not r_chars and not a_chars:
        return 1.0
    if not r_chars or not a_chars:
        return 0.0

    char_sim = 1.0 - edit_distance(r_chars, a_chars) / max(len(r_chars), len(a_chars))
    word_sim = (
        1.0 - edit_distance(r_words, a_words) / max(len(r_words), len(a_words))
        if (r_words and a_words)
        else 0.0
    )
    fold_sim = (
        1.0 - edit_distance(r_fold, a_fold) / max(len(r_fold), len(a_fold))
        if (r_fold and a_fold)
        else 0.0
    )

    if min_needed > 0.0 and word_sim == 0.0 and char_sim < 0.22 and fold_sim < 0.24:
        bi_tot = len(r_bi) + len(a_bi)
        if bi_tot >= 6 and (2 * len(r_bi & a_bi)) < 0.22 * bi_tot:
            return max(0.45 * char_sim, 0.85 * 0.65 * fold_sim)

    ngram_sim = _ngram_f1_from_counters(r_ng, a_ng, len(r_joined), len(a_joined), 4)
    base_sim = 0.45 * char_sim + 0.35 * word_sim + 0.20 * ngram_sim

    fold_ngram = _ngram_f1_from_counters(r_fng, a_fng, len(r_fold), len(a_fold), 3)
    phonetic_sim = 0.65 * fold_sim + 0.35 * fold_ngram
    return max(0.0, min(1.0, max(base_sim, 0.85 * phonetic_sim)))


# ---------------------------------------------------------------------------
# Monotonic DP Sequence Alignment
# ---------------------------------------------------------------------------
MISS_COST = 1.00
EXTRA_COST = 1.00
SPLIT_PENALTY = 0.18
MERGE_PENALTY = 0.18
MIN_MATCH_SIM = 0.28
RETRY_SIM_THRESHOLD = 0.60

_SAFETY_RANK = {"ok": 0, "advisory": 1, "blocked": 2, "error": 3}


def _worst_safety(turns: Sequence[SessionTurn]) -> str:
    if not turns:
        return ""
    return max((t.safety_status or "ok" for t in turns), key=lambda s: _SAFETY_RANK.get(s, 0))


def align_turns(
    scenario: Sequence[ScenarioTurn],
    session: Sequence[SessionTurn],
) -> list[AlignedRow]:
    """Align scenario reference turns with recorded app turns using global monotonic DP.

    Supported transitions from state (i, j):
      * (1, 1): 1-to-1 match
      * (1, 2), (1, 3): split (1 scenario sentence cut into 2-3 app turns)
      * (2, 1), (3, 1): merge (2-3 scenario sentences glued into 1 app turn)
      * (1, 0): missed scenario turn
      * (0, 1): extra app turn (post-classified into ``retry`` vs ``extra_noise``)
    """
    n_ref = len(scenario)
    m_app = len(session)
    inf = 1e12

    r_strips = [r.source_text.strip() for r in scenario]
    a_strips = [a.source_text.strip() for a in session]
    r_char_lens = [
        max(1, len(_extract_text_features(scenario[i].source_text, scenario[i].source_lang)[1]))
        for i in range(n_ref)
    ]
    a_own_char_lens = [
        max(1, len(_extract_text_features(session[j].source_text, session[j].source_lang or "vi")[1]))
        for j in range(m_app)
    ]
    r_has_han = [bool(_HAN_RE.search(t)) for t in r_strips]
    a_has_han = [bool(_HAN_RE.search(t)) for t in a_strips]

    sim_cache: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}

    def span_sim(r_range: tuple[int, int], a_range: tuple[int, int], min_needed: float = 0.14) -> float:
        key = (r_range, a_range)
        cached = sim_cache.get(key)
        if cached is not None:
            return cached
        r_text = " ".join(t for t in r_strips[r_range[0] : r_range[1]] if t)
        a_text = " ".join(t for t in a_strips[a_range[0] : a_range[1]] if t)
        lang_hint = scenario[r_range[0]].source_lang if r_range[0] < n_ref else "vi"
        val = alignment_similarity(r_text, a_text, lang_hint=lang_hint, min_needed=min_needed)
        sim_cache[key] = val
        return val

    dp = [[inf] * (m_app + 1) for _ in range(n_ref + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m_app + 1) for _ in range(n_ref + 1)]
    dp[0][0] = 0.0

    for i in range(n_ref + 1):
        for j in range(m_app + 1):
            cur = dp[i][j]
            if cur >= inf:
                continue

            # 1) Missed reference turn: (1, 0)
            if i + 1 <= n_ref:
                cand = cur + MISS_COST
                if cand < dp[i + 1][j]:
                    dp[i + 1][j] = cand
                    back[i + 1][j] = (1, 0)

            # 2) Unaligned app turn: (0, 1)
            if j + 1 <= m_app:
                cand = cur + EXTRA_COST
                if cand < dp[i][j + 1]:
                    dp[i][j + 1] = cand
                    back[i][j + 1] = (0, 1)

            # 3) 1-to-1 match: (1, 1)
            if i + 1 <= n_ref and j + 1 <= m_app:
                r_turn = scenario[i]
                a_turn = session[j]
                if a_strips[j]:
                    sim = span_sim((i, i + 1), (j, j + 1), min_needed=MIN_MATCH_SIM)
                    len_ratio = a_own_char_lens[j] / r_char_lens[i]
                    disjoint_han_lid = (
                        sim < MIN_MATCH_SIM
                        and bool(a_turn.source_lang)
                        and a_turn.source_lang != r_turn.source_lang
                        and (r_has_han[i] != a_has_han[j])
                        and 0.15 <= len_ratio <= 5.0
                        and (i == 0 or span_sim((i - 1, i), (j, j + 1)) < 0.45)
                        and (i + 1 >= n_ref or span_sim((i + 1, i + 2), (j, j + 1)) < 0.45)
                        and (j == 0 or span_sim((i, i + 1), (j - 1, j)) < 0.45)
                        and (j + 1 >= m_app or span_sim((i, i + 1), (j + 1, j + 2)) < 0.45)
                    )
                    if sim >= MIN_MATCH_SIM or disjoint_han_lid:
                        safety_tie = 0.02 if a_turn.safety_status in ("blocked", "error") else 0.0
                        step_cost = (
                            1.85 + safety_tie
                            if disjoint_han_lid
                            else 2.0 * (1.0 - sim) + safety_tie
                        )
                        cand = cur + step_cost
                        if cand < dp[i + 1][j + 1]:
                            dp[i + 1][j + 1] = cand
                            back[i + 1][j + 1] = (1, 1)

            # 4) Split: (1, k) for k in (2, 3)
            for k in (2, 3):
                if i + 1 <= n_ref and j + k <= m_app:
                    if not all(a_strips[j : j + k]):
                        continue
                    max_single = max(span_sim((i, i + 1), (j + m, j + m + 1)) for m in range(k))
                    if max_single < 0.14:
                        continue
                    sim_cat = span_sim((i, i + 1), (j, j + k), min_needed=0.42)
                    if sim_cat < 0.42:
                        continue
                    if k == 3 and sim_cat <= max_single + 0.10:
                        continue
                    sim_no_last = span_sim((i, i + 1), (j, j + k - 1), min_needed=0.0)
                    sim_no_first = span_sim((i, i + 1), (j + 1, j + k), min_needed=0.0)
                    lang_i = scenario[i].source_lang
                    char_lens = [
                        max(1, len(_extract_text_features(session[j + m].source_text, lang_i)[1]))
                        for m in range(k)
                    ]
                    tot_chars = max(1, sum(char_lens))
                    margin_last = max(0.02, min(0.06, 0.4 * char_lens[-1] / tot_chars))
                    margin_first = max(0.02, min(0.06, 0.4 * char_lens[0] / tot_chars))
                    if sim_cat <= sim_no_last + margin_last or sim_cat <= sim_no_first + margin_first:
                        continue
                    pieces = session[j : j + k]
                    safety_tie = 0.02 if _worst_safety(pieces) in ("blocked", "error") else 0.0
                    step_cost = 2.0 * (1.0 - sim_cat) + SPLIT_PENALTY * (k - 1) + safety_tie
                    cand = cur + step_cost
                    if cand < dp[i + 1][j + k]:
                        dp[i + 1][j + k] = cand
                        back[i + 1][j + k] = (1, k)

            # 5) Merge: (k, 1) for k in (2, 3)
            for k in (2, 3):
                if i + k <= n_ref and j + 1 <= m_app:
                    if not a_strips[j]:
                        continue
                    max_single = max(span_sim((i + m, i + m + 1), (j, j + 1)) for m in range(k))
                    if max_single < 0.14:
                        continue
                    sim_cat = span_sim((i, i + k), (j, j + 1), min_needed=0.42)
                    if sim_cat < 0.42:
                        continue
                    if k == 3 and sim_cat <= max_single + 0.10:
                        continue
                    sim_no_last = span_sim((i, i + k - 1), (j, j + 1), min_needed=0.0)
                    sim_no_first = span_sim((i + 1, i + k), (j, j + 1), min_needed=0.0)
                    char_lens = r_char_lens[i : i + k]
                    tot_chars = max(1, sum(char_lens))
                    margin_last = max(0.02, min(0.06, 0.4 * char_lens[-1] / tot_chars))
                    margin_first = max(0.02, min(0.06, 0.4 * char_lens[0] / tot_chars))
                    if sim_cat <= sim_no_last + margin_last or sim_cat <= sim_no_first + margin_first:
                        continue
                    safety_tie = 0.02 if session[j].safety_status in ("blocked", "error") else 0.0
                    step_cost = 2.0 * (1.0 - sim_cat) + MERGE_PENALTY * (k - 1) + safety_tie
                    cand = cur + step_cost
                    if cand < dp[i + k][j + 1]:
                        dp[i + k][j + 1] = cand
                        back[i + k][j + 1] = (k, 1)

    # Traceback
    ops: list[tuple[int, int, int, int]] = []
    ci, cj = n_ref, m_app
    while ci > 0 or cj > 0:
        step = back[ci][cj]
        if step is None:
            if ci > 0:
                step = (1, 0)
            else:
                step = (0, 1)
        di, dj = step
        ops.append((ci - di, cj - dj, di, dj))
        ci -= di
        cj -= dj
    ops.reverse()

    # Map each ref index to the request_ids and session indices that aligned to it
    ref_matched_reqs: dict[int, list[int | str]] = {}
    ref_matched_j: dict[int, list[int]] = {}
    for i0, j0, di, dj in ops:
        if di >= 1 and dj >= 1:
            for r_idx in range(i0, i0 + di):
                ref_matched_reqs[r_idx] = [session[a_idx].request_id for a_idx in range(j0, j0 + dj)]
                ref_matched_j[r_idx] = list(range(j0, j0 + dj))

    rows: list[AlignedRow] = []
    for i0, j0, di, dj in ops:
        r_slice = list(scenario[i0 : i0 + di])
        a_slice = list(session[j0 : j0 + dj])
        rows.append(
            _build_aligned_row(i0, j0, di, dj, r_slice, a_slice, scenario, ref_matched_reqs, ref_matched_j)
        )

    _mark_worst_mt_flags(rows)
    return rows


def _sentence_chrf2(hyp: str, ref: str) -> float:
    if not ref.strip():
        return 0.0
    if not hyp.strip():
        return 0.0
    import sacrebleu

    return round(float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score), 2)


def _sum_opt(vals: list[float | None]) -> float | None:
    present = [v for v in vals if v is not None]
    return round(sum(present), 1) if present else None


def _first_opt(vals: list[float | None]) -> float | None:
    for v in vals:
        if v is not None:
            return round(v, 1)
    return None


def _build_aligned_row(
    i0: int,
    j0: int,
    di: int,
    dj: int,
    r_slice: list[ScenarioTurn],
    a_slice: list[SessionTurn],
    scenario: Sequence[ScenarioTurn],
    ref_matched_reqs: dict[int, list[int | str]],
    ref_matched_j: dict[int, list[int]],
) -> AlignedRow:
    # Unaligned extra app turn: (0, 1) -> classify retry vs extra_noise
    if di == 0 and dj == 1:
        a_turn = a_slice[0]
        prev_candidates = [r for r in ref_matched_j if r < i0]
        next_candidates = [r for r in ref_matched_j if r >= i0]
        lo = max(0, i0 - 3, (max(prev_candidates) if prev_candidates else i0 - 1))
        hi = min(len(scenario) - 1, i0 + 3, (min(next_candidates) if next_candidates else i0))
        best_sim = 0.0
        adj_idx = -1
        for cand_idx in range(lo, hi + 1):
            s = alignment_similarity(
                scenario[cand_idx].source_text,
                a_turn.source_text,
                scenario[cand_idx].source_lang,
            )
            if s > best_sim:
                best_sim = s
                adj_idx = cand_idx
        if best_sim >= RETRY_SIM_THRESHOLD and adj_idx >= 0:
            adj_ref = scenario[adj_idx]
            matched_reqs = ref_matched_reqs.get(adj_idx, [])
            matched_js = ref_matched_j.get(adj_idx, [])
            is_before_main = (matched_js[0] > j0) if matched_js else (adj_idx >= i0)
            when_note = "lượt thử trước khi nói lại" if is_before_main else "lượt nói lặp lại sau bản chính"
            req_note = f", bản chính ở req #{','.join(map(str, matched_reqs))}" if matched_reqs else ""
            note = (
                f"Nói lại câu #{adj_ref.turn_id} ({when_note}, tương đồng {round(best_sim * 100)}%{req_note})"
            )
            flags = ["RETRY"]
            if a_turn.safety_status == "blocked":
                flags.append("BLOCKED")
            if a_turn.total_ms is not None and a_turn.total_ms >= 2000.0:
                flags.append("SLOW")
            return AlignedRow(
                alignment_type="retry",
                ref_turns=[],
                app_turns=[a_turn],
                ref_turn_ids=f"~{adj_ref.turn_id}",
                app_request_ids=str(a_turn.request_id),
                scene=adj_ref.scene_title or adj_ref.scene_id,
                speaker=adj_ref.speaker,
                expected_lang=adj_ref.source_lang,
                detected_lang=a_turn.source_lang,
                lid_ok=None,
                ref_source="",
                app_asr=a_turn.source_text,
                asr_wer=None,
                asr_cer=None,
                ref_translation="",
                app_translation=a_turn.translated_text,
                turn_chrf2=None,
                safety_status=a_turn.safety_status,
                asr_ms=a_turn.asr_ms,
                mt_ms=a_turn.mt_ms,
                tts_first_ms=a_turn.tts_first_ms,
                total_ms=a_turn.total_ms,
                flags=flags,
                note=note,
            )

        flags = ["EXTRA_NOISE"]
        if a_turn.safety_status == "blocked":
            flags.append("BLOCKED")
        if a_turn.total_ms is not None and a_turn.total_ms >= 2000.0:
            flags.append("SLOW")
        return AlignedRow(
            alignment_type="extra_noise",
            ref_turns=[],
            app_turns=[a_turn],
            ref_turn_ids="",
            app_request_ids=str(a_turn.request_id),
            scene="",
            speaker="",
            expected_lang="",
            detected_lang=a_turn.source_lang,
            lid_ok=None,
            ref_source="",
            app_asr=a_turn.source_text,
            asr_wer=None,
            asr_cer=None,
            ref_translation="",
            app_translation=a_turn.translated_text,
            turn_chrf2=None,
            safety_status=a_turn.safety_status,
            asr_ms=a_turn.asr_ms,
            mt_ms=a_turn.mt_ms,
            tts_first_ms=a_turn.tts_first_ms,
            total_ms=a_turn.total_ms,
            flags=flags,
            note="Âm tạp / câu ngoài kịch bản",
        )

    # Missed scenario turn: (1, 0)
    if di == 1 and dj == 0:
        r_turn = r_slice[0]
        return AlignedRow(
            alignment_type="missed",
            ref_turns=[r_turn],
            app_turns=[],
            ref_turn_ids=r_turn.turn_id,
            app_request_ids="",
            scene=r_turn.scene_title or r_turn.scene_id,
            speaker=r_turn.speaker,
            expected_lang=r_turn.source_lang,
            detected_lang="",
            lid_ok=None,
            ref_source=r_turn.source_text,
            app_asr="",
            asr_wer=1.0,
            asr_cer=1.0,
            ref_translation=r_turn.reference_translation,
            app_translation="",
            turn_chrf2=0.0,
            safety_status="missed",
            asr_ms=None,
            mt_ms=None,
            tts_first_ms=None,
            total_ms=None,
            flags=["MISSED"],
            note="Bỏ sót câu kịch bản (không ghi nhận lượt dịch)",
        )

    # Aligned turn unit: (1, 1), (1, k) split, or (k, 1) merge
    alignment_type = f"{di}:{dj}"
    ref_ids = "+".join(r.turn_id for r in r_slice)
    app_ids = "+".join(str(a.request_id) for a in a_slice)
    scenes = list(dict.fromkeys((r.scene_title or r.scene_id) for r in r_slice if (r.scene_title or r.scene_id)))
    speakers = list(dict.fromkeys(r.speaker for r in r_slice if r.speaker))
    exp_langs = list(dict.fromkeys(r.source_lang for r in r_slice if r.source_lang))
    det_langs = list(dict.fromkeys(a.source_lang for a in a_slice if a.source_lang))

    expected_lang = "+".join(exp_langs)
    detected_lang = "+".join(det_langs)

    if len(exp_langs) == 1:
        target_src_lang = exp_langs[0]
        lid_ok: bool | None = all(a.source_lang == target_src_lang for a in a_slice)
    else:
        target_src_lang = r_slice[0].source_lang
        lid_ok = None

    ref_source = " ".join(r.source_text.strip() for r in r_slice if r.source_text.strip())
    app_asr = " ".join(a.source_text.strip() for a in a_slice if a.source_text.strip())
    ref_translation = " ".join(r.reference_translation.strip() for r in r_slice if r.reference_translation.strip())
    app_translation = " ".join(a.translated_text.strip() for a in a_slice if a.translated_text.strip())

    r_words = normalize_asr_words(ref_source, target_src_lang)
    a_words = normalize_asr_words(app_asr, target_src_lang)
    r_chars = normalize_asr_chars(ref_source, target_src_lang)
    a_chars = normalize_asr_chars(app_asr, target_src_lang)

    wer = edit_distance(r_words, a_words) / max(len(r_words), 1) if r_words else 0.0
    cer = edit_distance(r_chars, a_chars) / max(len(r_chars), 1) if r_chars else 0.0
    turn_chrf2 = _sentence_chrf2(app_translation, ref_translation)
    safety_status = _worst_safety(a_slice)

    asr_ms = _sum_opt([a.asr_ms for a in a_slice])
    mt_ms = _sum_opt([a.mt_ms for a in a_slice])
    tts_first_ms = _first_opt([a.tts_first_ms for a in a_slice])
    total_ms = _sum_opt([a.total_ms for a in a_slice])

    flags: list[str] = []
    if dj > 1:
        flags.append("SPLIT")
    if di > 1:
        flags.append("MERGE")
    if lid_ok is False:
        flags.append("WRONG_LID")
    if safety_status == "blocked":
        flags.append("BLOCKED")
    if wer >= 0.30 or cer >= 0.30:
        flags.append("HIGH_WER")
    if total_ms is not None and total_ms >= 2000.0:
        flags.append("SLOW")

    return AlignedRow(
        alignment_type=alignment_type,
        ref_turns=r_slice,
        app_turns=a_slice,
        ref_turn_ids=ref_ids,
        app_request_ids=app_ids,
        scene=" / ".join(scenes),
        speaker=" / ".join(speakers),
        expected_lang=expected_lang,
        detected_lang=detected_lang,
        lid_ok=lid_ok,
        ref_source=ref_source,
        app_asr=app_asr,
        asr_wer=round(wer, 4),
        asr_cer=round(cer, 4),
        ref_translation=ref_translation,
        app_translation=app_translation,
        turn_chrf2=turn_chrf2,
        safety_status=safety_status,
        asr_ms=asr_ms,
        mt_ms=mt_ms,
        tts_first_ms=tts_first_ms,
        total_ms=total_ms,
        flags=flags,
    )


def _mark_worst_mt_flags(rows: list[AlignedRow]) -> None:
    aligned = [r for r in rows if r.ref_turns and r.app_turns and r.turn_chrf2 is not None]
    if not aligned:
        return
    ranked = sorted(aligned, key=lambda r: float(r.turn_chrf2 or 0.0))
    cutoff_n = max(1, min(5, len(ranked) // 3 or 1))
    for idx, row in enumerate(ranked):
        score = float(row.turn_chrf2 or 0.0)
        if score < 45.0 or (idx < cutoff_n and score < 65.0):
            if "WORST_MT" not in row.flags:
                row.flags.insert(0, "WORST_MT")


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def bleu_tokenizer_for_lang(target_lang: str) -> str:
    lang = (target_lang or "").strip().lower()
    if lang == "zh":
        return "zh"
    if lang == "ko":
        return "flores200"
    return "13a"


def _corpus_bleu_chrf(hyps: list[str], refs: list[str], tokenize: str) -> tuple[float, float, str]:
    if not refs:
        return 0.0, 0.0, tokenize
    from sacrebleu.metrics import BLEU, CHRF

    used_tok = tokenize
    try:
        bleu_metric = BLEU(tokenize=used_tok)
        bleu_val = float(bleu_metric.corpus_score(hyps, [refs]).score)
    except Exception:
        used_tok = "13a"
        bleu_val = float(BLEU(tokenize=used_tok).corpus_score(hyps, [refs]).score)
    chrf_val = float(CHRF(word_order=2).corpus_score(hyps, [refs]).score)
    return round(bleu_val, 2), round(chrf_val, 2), used_tok


def _score_mt_subset(
    aligned_rows: list[AlignedRow],
    strict_rows: list[AlignedRow],
    target_lang: str,
) -> dict[str, Any]:
    tok = bleu_tokenizer_for_lang(target_lang)
    a_hyps = [r.app_translation for r in aligned_rows]
    a_refs = [r.ref_translation for r in aligned_rows]
    a_bleu, a_chrf2, used_tok = _corpus_bleu_chrf(a_hyps, a_refs, tok)

    a_hyps_norm = [btc_form(x) for x in a_hyps]
    a_refs_norm = [btc_form(x) for x in a_refs]
    a_bleu_norm, a_chrf2_norm, _ = _corpus_bleu_chrf(a_hyps_norm, a_refs_norm, used_tok)

    s_hyps = [r.app_translation if r.app_turns else "" for r in strict_rows]
    s_refs = [r.ref_translation for r in strict_rows]
    s_bleu, s_chrf2, _ = _corpus_bleu_chrf(s_hyps, s_refs, used_tok)

    s_hyps_norm = [btc_form(x) for x in s_hyps]
    s_refs_norm = [btc_form(x) for x in s_refs]
    s_bleu_norm, s_chrf2_norm, _ = _corpus_bleu_chrf(s_hyps_norm, s_refs_norm, used_tok)

    return {
        "aligned_count": len(aligned_rows),
        "strict_count": len(strict_rows),
        "bleu_tokenize": used_tok,
        "bleu_sacre": a_bleu,
        "chrf2": a_chrf2,
        "bleu_btc_norm": a_bleu_norm,
        "chrf2_btc_norm": a_chrf2_norm,
        "aligned_bleu": a_bleu,
        "aligned_bleu_sacre": a_bleu,
        "aligned_chrf2": a_chrf2,
        "aligned_bleu_btc_norm": a_bleu_norm,
        "aligned_chrf2_btc_norm": a_chrf2_norm,
        "strict_bleu": s_bleu,
        "strict_bleu_sacre": s_bleu,
        "strict_chrf2": s_chrf2,
        "strict_bleu_btc_norm": s_bleu_norm,
        "strict_chrf2_btc_norm": s_chrf2_norm,
    }


def _score_asr_subset(aligned_rows: list[AlignedRow], strict_rows: list[AlignedRow], lang: str) -> dict[str, Any]:
    w_err, w_tot = 0, 0
    c_err, c_tot = 0, 0
    for r in aligned_rows:
        use_lang = lang if lang != "overall" else (r.ref_turns[0].source_lang if r.ref_turns else "vi")
        rw = normalize_asr_words(r.ref_source, use_lang)
        aw = normalize_asr_words(r.app_asr, use_lang)
        rc = normalize_asr_chars(r.ref_source, use_lang)
        ac = normalize_asr_chars(r.app_asr, use_lang)
        w_err += edit_distance(rw, aw)
        w_tot += len(rw)
        c_err += edit_distance(rc, ac)
        c_tot += len(rc)

    sw_err, sw_tot = w_err, w_tot
    sc_err, sc_tot = c_err, c_tot
    for r in strict_rows:
        if r.alignment_type != "missed":
            continue
        use_lang = lang if lang != "overall" else (r.ref_turns[0].source_lang if r.ref_turns else "vi")
        rw = normalize_asr_words(r.ref_source, use_lang)
        rc = normalize_asr_chars(r.ref_source, use_lang)
        sw_err += len(rw)
        sw_tot += len(rw)
        sc_err += len(rc)
        sc_tot += len(rc)

    wer = round(w_err / max(w_tot, 1), 4) if aligned_rows else 0.0
    cer = round(c_err / max(c_tot, 1), 4) if aligned_rows else 0.0
    strict_wer = round(sw_err / max(sw_tot, 1), 4) if strict_rows else 0.0
    strict_cer = round(sc_err / max(sc_tot, 1), 4) if strict_rows else 0.0
    return {
        "aligned_count": len(aligned_rows),
        "strict_count": len(strict_rows),
        "word_errors": w_err,
        "ref_words": w_tot,
        "char_errors": c_err,
        "ref_chars": c_tot,
        "wer": wer,
        "wer_pct": round(wer * 100.0, 2),
        "cer": cer,
        "cer_pct": round(cer * 100.0, 2),
        "strict_wer": strict_wer,
        "strict_wer_pct": round(strict_wer * 100.0, 2),
        "strict_cer": strict_cer,
        "strict_cer_pct": round(strict_cer * 100.0, 2),
    }


def _pct(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if q == 0.50:
        return round(float(statistics.median(sorted_vals)), 1)
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return round(float(sorted_vals[idx]), 1)


def _latency_stats(vals: list[float]) -> dict[str, Any]:
    ys = sorted(vals)
    return {
        "count": len(ys),
        "p50": _pct(ys, 0.50),
        "p90": _pct(ys, 0.90),
        "p95": _pct(ys, 0.95),
        "max": round(float(ys[-1]), 1) if ys else None,
        "mean": round(float(statistics.fmean(ys)), 1) if ys else None,
    }


def _row_direction(row: AlignedRow) -> str:
    if not row.ref_turns:
        return ""
    r0 = row.ref_turns[0]
    return f"{r0.source_lang}->{r0.target_lang}"


def _worst_rank_key(row: AlignedRow) -> tuple[int, float, float]:
    if row.alignment_type == "missed":
        return (0, 0.0, -1.0)
    if row.safety_status == "blocked":
        return (1, float(row.turn_chrf2 or 0.0), -float(row.asr_wer or 0.0))
    if row.lid_ok is False:
        return (2, float(row.turn_chrf2 or 0.0), -float(row.asr_wer or 0.0))
    if row.ref_turns and row.app_turns:
        return (3, float(row.turn_chrf2 if row.turn_chrf2 is not None else 100.0), -float(row.asr_wer or 0.0))
    if row.alignment_type == "extra_noise":
        return (4, 50.0, 0.0)
    return (5, 100.0, 0.0)


def evaluate_session_scenario(
    scenario: Sequence[ScenarioTurn],
    session: Sequence[SessionTurn],
    *,
    session_path: str = "",
    scenario_path: str = "",
) -> dict[str, Any]:
    """Align ``session`` against ``scenario`` and compute all quality, segmentation, LID, and latency metrics."""
    rows = align_turns(scenario, session)

    aligned_rows = [r for r in rows if r.ref_turns and r.app_turns]
    strict_rows = [r for r in rows if r.ref_turns]  # aligned + missed

    # 1. Segmentation breakdown
    matched_1_to_1 = sum(1 for r in rows if r.alignment_type == "1:1")
    split_rows = [r for r in rows if r.ref_turns and len(r.app_turns) > 1]
    merge_rows = [r for r in rows if len(r.ref_turns) > 1 and r.app_turns]
    missed_ref = sum(len(r.ref_turns) for r in rows if r.alignment_type == "missed")
    retry_turns = sum(1 for r in rows if r.alignment_type == "retry")
    noise_turns = sum(1 for r in rows if r.alignment_type == "extra_noise")

    split_ref_turns = sum(len(r.ref_turns) for r in split_rows)
    split_app_turns = sum(len(r.app_turns) for r in split_rows)
    merge_ref_turns = sum(len(r.ref_turns) for r in merge_rows)
    n_ref = len(scenario)
    m_app = len(session)

    segmentation = {
        "total_ref_turns": n_ref,
        "total_app_turns": m_app,
        "aligned_units": len(aligned_rows),
        "matched_1_to_1": matched_1_to_1,
        "split_events": len(split_rows),
        "split_ref_turns": split_ref_turns,
        "split_app_turns": split_app_turns,
        "merge_events": len(merge_rows),
        "merge_ref_turns": merge_ref_turns,
        "missed_ref_turns": missed_ref,
        "retry_app_turns": retry_turns,
        "extra_noise_turns": noise_turns,
        "exact_1_to_1_rate": round(matched_1_to_1 / max(n_ref, 1), 4),
        "turn_error_rate": round(
            (split_ref_turns + merge_ref_turns + missed_ref + noise_turns) / max(n_ref, 1), 4
        ),
    }

    # 2. Translation quality (per direction + overall + macro)
    directions = list(dict.fromkeys(_row_direction(r) for r in strict_rows if _row_direction(r)))
    by_direction: dict[str, Any] = {}
    for d in directions:
        tgt_lang = d.partition("->")[2] or "en"
        d_aligned = [r for r in aligned_rows if _row_direction(r) == d]
        d_strict = [r for r in strict_rows if _row_direction(r) == d]
        by_direction[d] = _score_mt_subset(d_aligned, d_strict, tgt_lang)

    tgt_langs_present = {d.partition("->")[2] for d in directions}
    if "ko" in tgt_langs_present:
        overall_tgt = "ko"
    elif "zh" in tgt_langs_present:
        overall_tgt = "zh"
    else:
        overall_tgt = "en"
    mt_overall = _score_mt_subset(aligned_rows, strict_rows, overall_tgt)

    if by_direction:
        dir_vals = list(by_direction.values())
        mt_macro = {
            "directions": len(dir_vals),
            "aligned_bleu": round(statistics.fmean(v["aligned_bleu"] for v in dir_vals), 2),
            "aligned_chrf2": round(statistics.fmean(v["aligned_chrf2"] for v in dir_vals), 2),
            "aligned_bleu_btc_norm": round(statistics.fmean(v["aligned_bleu_btc_norm"] for v in dir_vals), 2),
            "strict_bleu": round(statistics.fmean(v["strict_bleu"] for v in dir_vals), 2),
            "strict_chrf2": round(statistics.fmean(v["strict_chrf2"] for v in dir_vals), 2),
            "strict_bleu_btc_norm": round(statistics.fmean(v["strict_bleu_btc_norm"] for v in dir_vals), 2),
        }
    else:
        mt_macro = {
            "directions": 0,
            "aligned_bleu": 0.0,
            "aligned_chrf2": 0.0,
            "aligned_bleu_btc_norm": 0.0,
            "strict_bleu": 0.0,
            "strict_chrf2": 0.0,
            "strict_bleu_btc_norm": 0.0,
        }

    # 3. ASR WER & CER (per source lang + overall)
    src_langs = list(dict.fromkeys(r.ref_turns[0].source_lang for r in strict_rows if r.ref_turns))
    asr_by_lang: dict[str, Any] = {}
    for lang in src_langs:
        l_aligned = [r for r in aligned_rows if r.ref_turns[0].source_lang == lang]
        l_strict = [r for r in strict_rows if r.ref_turns[0].source_lang == lang]
        asr_by_lang[lang] = _score_asr_subset(l_aligned, l_strict, lang)
    asr_overall = _score_asr_subset(aligned_rows, strict_rows, "overall")

    # 4. Language ID accuracy (check all k pieces on 1:k splits; check k:1 merges sharing 1 language)
    lid_checks_by_lang: dict[str, list[bool]] = {}
    for r in aligned_rows:
        exp_set = {t.source_lang for t in r.ref_turns if t.source_lang}
        if len(exp_set) != 1:
            continue
        true_lang = next(iter(exp_set))
        bucket = lid_checks_by_lang.setdefault(true_lang, [])
        for a in r.app_turns:
            bucket.append(a.source_lang == true_lang)

    all_lid_checks = [ok for checks in lid_checks_by_lang.values() for ok in checks]
    lid_by_lang = {
        lang: {
            "correct": sum(checks),
            "total": len(checks),
            "accuracy": round(sum(checks) / max(len(checks), 1), 4),
            "accuracy_pct": round(100.0 * sum(checks) / max(len(checks), 1), 2),
        }
        for lang, checks in lid_checks_by_lang.items()
    }
    lid_overall = {
        "correct": sum(all_lid_checks),
        "total": len(all_lid_checks),
        "accuracy": round(sum(all_lid_checks) / max(len(all_lid_checks), 1), 4) if all_lid_checks else 0.0,
        "accuracy_pct": round(100.0 * sum(all_lid_checks) / max(len(all_lid_checks), 1), 2)
        if all_lid_checks
        else 0.0,
    }

    # 5. Latency & safety across session turns
    asr_vals = [float(t.asr_ms) for t in session if t.asr_ms is not None and float(t.asr_ms) > 0.0]
    mt_vals = [float(t.mt_ms) for t in session if t.mt_ms is not None]
    tts_vals = [float(t.tts_first_ms) for t in session if t.tts_first_ms is not None]
    tot_vals = [float(t.total_ms) for t in session if t.total_ms is not None]
    under_2s = sum(1 for v in tot_vals if v < 2000.0)

    latency = {
        "asr_ms": _latency_stats(asr_vals),
        "mt_ms": _latency_stats(mt_vals),
        "tts_first_ms": _latency_stats(tts_vals),
        "total_ms": _latency_stats(tot_vals),
        "under_2s_count": under_2s,
        "under_2s_pct": round(100.0 * under_2s / len(tot_vals), 1) if tot_vals else None,
    }

    safety_counts = Counter(t.safety_status or "ok" for t in session)
    safety = {
        "ok": safety_counts.get("ok", 0),
        "advisory": safety_counts.get("advisory", 0),
        "blocked": safety_counts.get("blocked", 0),
        "error": safety_counts.get("error", 0),
    }

    # 6. Worst 15 turns
    candidate_worst = [r for r in rows if r.alignment_type != "retry" or r.safety_status == "blocked"]
    worst_sorted = sorted(candidate_worst, key=_worst_rank_key)[:15]
    worst_turns = [
        {
            "alignment_type": r.alignment_type,
            "ref_turn_ids": r.ref_turn_ids,
            "app_request_ids": r.app_request_ids,
            "scene": r.scene,
            "speaker": r.speaker,
            "expected_lang": r.expected_lang,
            "detected_lang": r.detected_lang,
            "lid_ok": r.lid_ok,
            "ref_source": r.ref_source,
            "app_asr": r.app_asr,
            "asr_wer": r.asr_wer,
            "asr_cer": r.asr_cer,
            "ref_translation": r.ref_translation,
            "app_translation": r.app_translation,
            "turn_chrf2": r.turn_chrf2,
            "safety_status": r.safety_status,
            "total_ms": r.total_ms,
            "flags": list(r.flags),
            "note": r.note,
        }
        for r in worst_sorted
    ]

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "session_path": str(session_path),
        "scenario_path": str(scenario_path),
        "segmentation": segmentation,
        "translation": {
            "overall": mt_overall,
            "macro": mt_macro,
            "by_direction": by_direction,
        },
        "asr": {
            "overall": asr_overall,
            "by_lang": asr_by_lang,
        },
        "lid": {
            "overall": lid_overall,
            "by_lang": lid_by_lang,
        },
        "safety": safety,
        "latency": latency,
        "worst_turns": worst_turns,
    }
    return {"summary": summary, "rows": rows}


# ---------------------------------------------------------------------------
# Output writers (per_turn.csv, report.md, summary.json)
# ---------------------------------------------------------------------------
def build_per_turn_csv(rows: Sequence[AlignedRow]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(PER_TURN_COLUMNS))
    writer.writeheader()
    for row in rows:
        writer.writerow(row.to_csv_dict())
    return "\ufeff" + buf.getvalue()


def _fmt_num(val: Any, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    return f"{val}{suffix}"


def build_markdown_report(summary: dict[str, Any], rows: Sequence[AlignedRow]) -> str:
    seg = summary["segmentation"]
    mt = summary["translation"]
    asr = summary["asr"]
    lid = summary["lid"]
    lat = summary["latency"]
    saf = summary["safety"]

    lines: list[str] = [
        "# Báo cáo Chấm điểm Phiên Dịch theo Kịch bản (Scenario Evaluation)",
        "",
        f"- **Thời điểm chấm:** `{summary['generated_at']}`",
        f"- **File phiên (Session):** `{summary['session_path'] or 'in-memory'}`",
        f"- **File kịch bản (Scenario):** `{summary['scenario_path'] or 'in-memory'}`",
        "",
        "## 1. Phân tách câu & Khớp lượt (Segmentation & Alignment)",
        "",
        "| Chỉ số | Giá trị | Ghi chú |",
        "| :--- | ---: | :--- |",
        f"| Tổng câu kịch bản chuẩn (`N_ref`) | **{seg['total_ref_turns']}** | Số lượt thoại trong kịch bản gốc |",
        f"| Tổng lượt app ghi nhận (`M_app`) | **{seg['total_app_turns']}** | Số lượt xuất từ MediVoice Edge |",
        f"| Khớp chuẩn `1:1` | **{seg['matched_1_to_1']}** ({round(seg['exact_1_to_1_rate'] * 100, 1)}%) | 1 câu kịch bản ↔ 1 lượt dịch |",
        f"| Tách câu (`1:2`, `1:3` Split) | **{seg['split_events']}** sự kiện ({seg['split_ref_turns']} câu gốc → {seg['split_app_turns']} lượt app) | Ngắt ngắc ngứ giữa câu |",
        f"| Gộp câu (`2:1`, `3:1` Merge) | **{seg['merge_events']}** sự kiện ({seg['merge_ref_turns']} câu gốc → {seg['merge_events']} lượt app) | Nói liền nhiều câu không nghỉ |",
        f"| Bỏ sót (`1:0` Missed) | **{seg['missed_ref_turns']}** | Câu kịch bản chưa được thu/dịch |",
        f"| Nói lại (`0:1` Retry) | **{seg['retry_app_turns']}** | Người nói lặp lại câu vừa bị nghe nhầm / chặn |",
        f"| Nhiễu / ngoài kịch bản (`0:1` Noise) | **{seg['extra_noise_turns']}** | Tạp âm hoặc câu nói thêm ngoài kịch bản |",
        f"| Tỷ lệ lệch ranh giới lượt | **{round(seg['turn_error_rate'] * 100, 1)}%** | `(split + merge + missed + noise) / N_ref` |",
        "",
        "## 2. Chất lượng Dịch máy (BLEU & chrF2)",
        "",
        "| Chiều dịch | Số cụm khớp | Aligned BLEU | Aligned chrF2 | Aligned BLEU (BTC norm) | Strict BLEU (gồm câu sót) | Strict chrF2 | Tokenizer |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for d, st in mt["by_direction"].items():
        lines.append(
            f"| `{d}` | {st['aligned_count']}/{st['strict_count']} | **{st['aligned_bleu']:.2f}** | "
            f"**{st['aligned_chrf2']:.2f}** | {st['aligned_bleu_btc_norm']:.2f} | "
            f"{st['strict_bleu']:.2f} | {st['strict_chrf2']:.2f} | `{st['bleu_tokenize']}` |"
        )
    ov = mt["overall"]
    mac = mt["macro"]
    lines.extend(
        [
            f"| **Trung bình chiều (Macro)** | — | **{mac['aligned_bleu']:.2f}** | **{mac['aligned_chrf2']:.2f}** | "
            f"{mac['aligned_bleu_btc_norm']:.2f} | {mac['strict_bleu']:.2f} | {mac['strict_chrf2']:.2f} | — |",
            f"| **Tổng hợp (Overall)** | {ov['aligned_count']}/{ov['strict_count']} | **{ov['aligned_bleu']:.2f}** | "
            f"**{ov['aligned_chrf2']:.2f}** | {ov['aligned_bleu_btc_norm']:.2f} | "
            f"{ov['strict_bleu']:.2f} | {ov['strict_chrf2']:.2f} | `{ov['bleu_tokenize']}` |",
            "",
            "## 3. Nhận dạng Giọng nói (ASR WER / CER) & Nhận diện Ngôn ngữ (LID)",
            "",
            "| Ngôn ngữ nguồn | Số cụm khớp | ASR WER (khớp) | ASR CER (khớp) | Strict WER | LID Đúng / Tổng | LID Chính xác |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lang, ast in asr["by_lang"].items():
        lst = lid["by_lang"].get(lang, {"correct": 0, "total": 0, "accuracy_pct": 0.0})
        lines.append(
            f"| `{lang}` | {ast['aligned_count']}/{ast['strict_count']} | **{ast['wer_pct']:.2f}%** | "
            f"**{ast['cer_pct']:.2f}%** | {ast['strict_wer_pct']:.2f}% | "
            f"{lst['correct']}/{lst['total']} | **{lst['accuracy_pct']:.2f}%** |"
        )
    aov = asr["overall"]
    lov = lid["overall"]
    lines.extend(
        [
            f"| **Tổng hợp (Overall)** | {aov['aligned_count']}/{aov['strict_count']} | **{aov['wer_pct']:.2f}%** | "
            f"**{aov['cer_pct']:.2f}%** | {aov['strict_wer_pct']:.2f}% | "
            f"{lov['correct']}/{lov['total']} | **{lov['accuracy_pct']:.2f}%** |",
            "",
            "## 4. Độ trễ (Latency) & Cổng An toàn Lâm sàng",
            "",
            f"- **Trạng thái an toàn các lượt:** `ok={saf['ok']}`, `advisory={saf['advisory']}`, `blocked={saf['blocked']}`, `error={saf['error']}`",
            f"- **Tỷ lệ lượt dưới 2,0 giây (`total_ms < 2000`):** **{_fmt_num(lat['under_2s_pct'], '%')}** ({lat['under_2s_count']}/{lat['total_ms']['count']} lượt có đo TTS)",
            "",
            "| Giai đoạn | Số lượt | p50 (ms) | p90 (ms) | p95 (ms) | Max (ms) | Trung bình (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    stage_names = {
        "asr_ms": "ASR (`asr_ms`)",
        "mt_ms": "Dịch + Kiểm tra (`mt_ms`)",
        "tts_first_ms": "Âm thanh đầu (`tts_first_ms`)",
        "total_ms": "Tổng E2E (`total_ms`)",
    }
    for key, label in stage_names.items():
        st = lat[key]
        lines.append(
            f"| {label} | {st['count']} | {_fmt_num(st['p50'])} | {_fmt_num(st['p90'])} | "
            f"{_fmt_num(st['p95'])} | {_fmt_num(st['max'])} | {_fmt_num(st['mean'])} |"
        )

    lines.extend(
        [
            "",
            "## 5. Các lượt cần chú ý / điểm thấp nhất (Worst Turns)",
            "",
        ]
    )
    worst = summary.get("worst_turns") or []
    if not worst:
        lines.append("Không có lượt nào cần chú ý.")
    else:
        lines.extend(
            [
                "| # | Kiểu khớp | Ref ID | Req ID | Ngôn ngữ (chuẩn→nhận) | WER | chrF2 | Cờ cảnh báo | Câu gốc chuẩn / ASR nhận | Bản dịch chuẩn / App dịch |",
                "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |",
            ]
        )
        for idx, w in enumerate(worst, start=1):
            wer_str = f"{round(w['asr_wer'] * 100, 1)}%" if w["asr_wer"] is not None else "—"
            chrf_str = f"{w['turn_chrf2']:.1f}" if w["turn_chrf2"] is not None else "—"
            lang_pair = f"{w['expected_lang'] or '—'}→{w['detected_lang'] or '—'}"
            flags_str = ", ".join(w["flags"]) if w["flags"] else "—"
            src_cell = f"**Chuẩn:** {w['ref_source'] or '—'}<br>**ASR:** {w['app_asr'] or '—'}".replace("|", "\\|")
            tgt_cell = f"**Chuẩn:** {w['ref_translation'] or '—'}<br>**App:** {w['app_translation'] or '—'}".replace(
                "|", "\\|"
            )
            if w.get("note"):
                tgt_cell += f"<br>*(Ghi chú: {w['note']})*"
            lines.append(
                f"| {idx} | `{w['alignment_type']}` | `{w['ref_turn_ids'] or '—'}` | "
                f"`{w['app_request_ids'] or '—'}` | `{lang_pair}` | {wer_str} | {chrf_str} | "
                f"`{flags_str}` | {src_cell} | {tgt_cell} |"
            )

    del rows
    return "\n".join(lines) + "\n"


def score_session_files(
    session_path: str | Path,
    scenario_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """End-to-end helper: load files, score, write ``summary.json``, ``report.md``, and ``per_turn.csv``."""
    sess_p = Path(session_path)
    scen_p = Path(scenario_path)
    if out_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_p = REPO / "data" / "reports" / "scenario_eval" / stamp
    else:
        out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    scenario = load_scenario(scen_p)
    if limit is not None and limit > 0:
        scenario = scenario[:limit]
    session = load_session(sess_p)
    result = evaluate_session_scenario(
        scenario,
        session,
        session_path=str(sess_p),
        scenario_path=str(scen_p),
    )
    summary = result["summary"]
    rows = result["rows"]

    (out_p / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_p / "report.md").write_text(
        build_markdown_report(summary, rows),
        encoding="utf-8",
    )
    (out_p / "per_turn.csv").write_text(
        build_per_turn_csv(rows),
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Align and score a MediVoice Edge session export against a reference scenario."
    )
    parser.add_argument(
        "--session",
        required=True,
        help="Path to exported session (.json or .csv) or logs/benchmark/turns_*.jsonl",
    )
    parser.add_argument(
        "--scenario",
        required=True,
        help="Path to reference scenario (.jsonl, .json, or .csv)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory for summary.json, report.md, and per_turn.csv",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional: score only the first N turns of the scenario (e.g. for a partial rehearsal)",
    )
    args = parser.parse_args(argv)

    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    out_dir = Path(args.out) if args.out else (REPO / "data" / "reports" / "scenario_eval" / stamp)
    summary = score_session_files(args.session, args.scenario, out_dir=out_dir, limit=args.limit)

    seg = summary["segmentation"]
    mt = summary["translation"]["overall"]
    asr = summary["asr"]["overall"]
    lid = summary["lid"]["overall"]
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "ref_turns": seg["total_ref_turns"],
                "app_turns": seg["total_app_turns"],
                "matched_1_to_1": seg["matched_1_to_1"],
                "splits": seg["split_events"],
                "merges": seg["merge_events"],
                "missed": seg["missed_ref_turns"],
                "retries": seg["retry_app_turns"],
                "extra_noise": seg["extra_noise_turns"],
                "aligned_bleu": mt["aligned_bleu"],
                "aligned_chrf2": mt["aligned_chrf2"],
                "strict_bleu": mt["strict_bleu"],
                "strict_chrf2": mt["strict_chrf2"],
                "asr_wer_pct": asr["wer_pct"],
                "lid_accuracy_pct": lid["accuracy_pct"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
