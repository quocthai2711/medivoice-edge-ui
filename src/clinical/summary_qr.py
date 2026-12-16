"""QR codes that carry the visit summary itself as plain UTF-8 text (no server, no URL).

The text is packed in priority order (medicines, advice/warnings, follow-up, measurements,
symptoms) into at most ``max_parts`` codes of at most ``max_bytes`` bytes each ("1/2", "2/2").
When even that is not enough, the lowest-priority items are left out and the result says
which ones (they stay on the printout). Codes use byte mode, error correction M (raised to Q/H
when that fits in the same size), no ECI header: phone camera apps read the bytes as UTF-8.

QR generation: ``src/clinical/qrcodegen.py`` (Project Nayuki, MIT License), vendored.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.clinical.qrcodegen import QrCode

MAX_BYTES = 700  # per code: at most QR version 21 (101 modules) at error correction M
MAX_PARTS = 3
QUIET = 4

SECTION_ORDER = ("drugs", "advice", "followup", "vitals", "symptoms")
SECTION_HEAD = {
    "drugs": {"vi": "THUỐC", "en": "MEDICINES", "zh": "药物", "ko": "약"},
    "advice": {"vi": "DẶN DÒ / CẢNH BÁO", "en": "ADVICE / WARNINGS", "zh": "医嘱/警告", "ko": "주의사항"},
    "followup": {"vi": "TÁI KHÁM", "en": "FOLLOW-UP", "zh": "复诊", "ko": "재진"},
    "vitals": {"vi": "CHỈ SỐ", "en": "MEASUREMENTS", "zh": "测量值", "ko": "측정값"},
    "symptoms": {"vi": "TRIỆU CHỨNG", "en": "SYMPTOMS", "zh": "症状", "ko": "증상"},
}
SECTION_NAME_VI = {
    "drugs": "thuốc",
    "advice": "dặn dò/cảnh báo",
    "followup": "tái khám",
    "vitals": "chỉ số",
    "symptoms": "triệu chứng",
}
SHORT_NOTICE = {
    "vi": "Bản dịch máy, cần NVYT xác nhận",
    "en": "Machine translation, confirm with health staff",
    "zh": "机器翻译，需医护人员确认",
    "ko": "기계 번역, 의료진 확인 필요",
}
TAG_SHORT = {
    "Cảnh báo": {"en": "Warning", "zh": "警告", "ko": "경고"},
    "Dặn dò": {"en": "Advice", "zh": "医嘱", "ko": "주의"},
    "Dị ứng": {"en": "Allergy", "zh": "过敏", "ko": "알레르기"},
    "Không dùng": {"en": "Do not use", "zh": "不要使用", "ko": "사용 금지"},
    "Ngừng dùng": {"en": "Stop", "zh": "停用", "ko": "중단"},
    "Lưu ý": {"en": "Note", "zh": "注意", "ko": "참고"},
}


def _b(text: str) -> int:
    return len(text.encode("utf-8"))


def item_line(item: Mapping[str, Any], langs: Sequence[str]) -> str:
    """One line per item: "- <vi> | <other>". Normalised summary when there is one,
    otherwise the sentence as spoken and its translation."""
    content = item.get("summary") or item.get("text") or {}
    parts = [str(content.get(lang, "")).strip() for lang in langs]
    parts = [p for p in parts if p]
    line = " | ".join(parts)
    tag = str(item.get("tag") or "")
    if tag and not item.get("summary"):
        other = langs[1] if len(langs) > 1 else "en"
        line = f"[{tag}/{TAG_SHORT.get(tag, {}).get(other, tag)}] {line}"
    return f"- {line}"


def _header(meta: Mapping[str, Any], langs: Sequence[str], index: int, total: int) -> str:
    when = " ".join(x for x in (str(meta.get("date") or ""), _range(meta)) if x)
    pair = "-".join(lang.upper() for lang in langs)
    lines = [f"MediVoice Edge {index}/{total} · {when}".rstrip(" ·")]
    if index == 1:
        lines.append(f"{pair} · {SHORT_NOTICE.get(langs[0], '')} / {SHORT_NOTICE.get(langs[1], '') if len(langs) > 1 else ''}".rstrip(" /"))
        patient = str(meta.get("patient") or "").strip()
        if patient:
            lines.append(f"BN/Pt: {patient[:60]}")
    else:
        # Later codes: a short reminder that the text is machine translation.
        lines.append(f"{pair} · {SHORT_MT.get(langs[0], '')}")
    return "\n".join(lines)


SHORT_MT = {"vi": "Bản dịch máy", "en": "Machine translation", "zh": "机器翻译", "ko": "기계 번역"}


def _range(meta: Mapping[str, Any]) -> str:
    a, b = str(meta.get("time_from") or ""), str(meta.get("time_to") or "")
    if a and b and a != b:
        return f"{a}-{b}"
    return a or b


def _truncate(line: str, limit: int) -> str:
    data = line.encode("utf-8")
    if len(data) <= limit:
        return line
    cut = data[: max(0, limit - 3)].decode("utf-8", errors="ignore")
    return cut + "…"


def compose(
    items: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    max_bytes: int = MAX_BYTES,
    max_parts: int = MAX_PARTS,
) -> dict[str, Any]:
    """Split the included items into QR texts. ``items`` carry ``section``, ``tag``,
    ``summary`` / ``text`` (dicts by language); ``meta`` carries date, time_from, time_to,
    langs and an optional patient line typed by the user."""
    langs = list(meta.get("langs") or ["vi", "en"])
    blocks: list[tuple[str, str]] = []
    for section in SECTION_ORDER:
        for it in items:
            if it.get("section") == section and it.get("include", True):
                blocks.append((section, item_line(it, langs)))

    def head_line(section: str) -> str:
        names = SECTION_HEAD[section]
        return f"{names.get(langs[0], section)} / {names.get(langs[1], section)}" if len(langs) > 1 else names[langs[0]]

    def pack(selected: list[tuple[str, str]]) -> list[list[str]]:
        # The first code carries the full header (notice, patient); later ones a short one.
        cap_first = max_bytes - _b(_header(meta, langs, 1, 9)) - 1
        cap_rest = max_bytes - _b(_header(meta, langs, 9, 9)) - 1
        parts: list[list[str]] = []
        current: list[str] = []
        used = 0
        last_section = None
        for section, line in selected:
            cap = cap_rest if parts else cap_first
            need_head = section != last_section
            add = ([head_line(section)] if need_head else []) + [_truncate(line, min(cap_first, cap_rest) - _b(head_line(section)) - 2)]
            size = sum(_b(x) + 1 for x in add)
            if current and used + size > cap:
                parts.append(current)
                current, used = [], 0
                add = [head_line(section), add[-1]]
                size = sum(_b(x) + 1 for x in add)
            current.extend(add)
            used += size
            last_section = section
        if current:
            parts.append(current)
        return parts

    selected = list(blocks)
    parts = pack(selected)
    omitted: dict[str, int] = {}
    while len(parts) > max_parts and selected:
        section, _ = selected.pop()
        omitted[section] = omitted.get(section, 0) + 1
        parts = pack(selected)
    if not parts:
        parts = [[]]
    total = len(parts)
    texts = []
    for i, lines in enumerate(parts, start=1):
        body = "\n".join(lines)
        text = _header(meta, langs, i, total) + ("\n" + body if body else "")
        texts.append(text)
    omitted_note = ""
    if omitted:
        omitted_note = "Không đưa vào mã QR (vẫn có trên bản in): " + ", ".join(
            f"{n} mục {SECTION_NAME_VI[s]}" for s, n in omitted.items()
        ) + "."
    out_parts = []
    for i, text in enumerate(texts, start=1):
        qr = make_qr(text)
        out_parts.append({
            "index": i,
            "total": total,
            "text": text,
            "bytes": _b(text),
            "version": qr.get_version(),
            "modules": qr.get_size(),
            "ecc": "LMQH"[qr.get_error_correction_level().ordinal],
            "svg": to_svg(qr),
        })
    return {
        "parts": out_parts,
        "omitted": omitted,
        "omitted_note": omitted_note,
        "total_bytes": sum(p["bytes"] for p in out_parts),
        "max_bytes": max_bytes,
        "library": "qrcodegen 1.8.0 (Project Nayuki, MIT)",
    }


def make_qr(text: str) -> QrCode:
    return QrCode.encode_binary(text.encode("utf-8"), QrCode.Ecc.MEDIUM)


def matrix(qr: QrCode) -> list[list[bool]]:
    n = qr.get_size()
    return [[qr.get_module(x, y) for x in range(n)] for y in range(n)]


def to_svg(qr: QrCode, quiet: int = QUIET) -> str:
    """Compact SVG (one path, crisp edges); scales to any size on screen and paper."""
    n = qr.get_size()
    full = n + 2 * quiet
    segs: list[str] = []
    for y in range(n):
        x = 0
        while x < n:
            if qr.get_module(x, y):
                start = x
                while x < n and qr.get_module(x, y):
                    x += 1
                segs.append(f"M{start + quiet} {y + quiet}h{x - start}v1h-{x - start}z")
            else:
                x += 1
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {full} {full}" '
        f'shape-rendering="crispEdges" role="img">'
        f'<rect width="{full}" height="{full}" fill="#fff"/>'
        f'<path d="{"".join(segs)}" fill="#000"/></svg>'
    )
