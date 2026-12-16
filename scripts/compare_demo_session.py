"""Compare a recorded demo session (app "Xuất phiên" CSV) with the script that was read aloud.

Ground truth = the dialogue actually read (docs/submission/evidence/demo_20261116/ground_truth.tsv).
Output: per_turn.csv, summary.json, comparison.html (print to PDF) in the evidence folder.

ASR error: word error rate for English, syllable error rate for Vietnamese (lowercase,
punctuation removed). Translation adequacy has no reference translation, so it is a manual
judgement recorded in ground_truth.tsv (columns `mt_judgement`, `error_source`, `note`).

    .venv\\Scripts\\python.exe scripts\\compare_demo_session.py <session.csv> <evidence_dir>
"""

from __future__ import annotations

import csv
import html
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path


def norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s']", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def main() -> int:
    session_csv, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    gt = list(csv.DictReader(open(out_dir / "ground_truth.tsv", encoding="utf-8"), delimiter="\t"))
    turns = list(csv.DictReader(open(session_csv, encoding="utf-8-sig")))
    by_turn = {int(t["turn_index"]): t for t in turns}

    rows, err = [], {"vi": [0, 0], "en": [0, 0]}
    exact = {"vi": [0, 0], "en": [0, 0]}
    for g in gt:
        turn_ids = [int(x) for x in g["turns"].split("+")]
        final = by_turn[turn_ids[-1]]
        lang = final["source_lang"]
        ref, hyp = norm_words(g["text"]), norm_words(final["source_text"])
        e = edit_distance(ref, hyp)
        err[lang][0] += e
        err[lang][1] += len(ref)
        exact[lang][0] += int(e == 0)
        exact[lang][1] += 1
        retries = [by_turn[t]["source_text"] for t in turn_ids[:-1]]
        rows.append(
            {
                "no": g["no"], "id": g["id"], "speaker": g["speaker"], "lang": lang,
                "turns": g["turns"], "ground_truth": g["text"], "asr_text": final["source_text"],
                "asr_errors": e, "ref_words": len(ref),
                "asr_error_rate_pct": round(100 * e / max(1, len(ref)), 1),
                "translation": final["translated_text"], "mt_judgement": g["mt_judgement"],
                "error_source": g["error_source"], "note": g["note"],
                "retried_asr": " / ".join(retries), "safety": final["safety_status"],
                "emergency": final["emergency"], "asr_ms": final["asr_ms"], "mt_ms": final["mt_ms"],
                "tts_first_ms": final["tts_first_ms"], "total_ms": final["total_ms"],
            }
        )

    def lat(key: str) -> dict:
        v = [float(t[key]) for t in turns if t[key]]
        return {"n": len(v), "p50_ms": pct(v, 0.5), "p95_ms": pct(v, 0.95), "max_ms": max(v)}

    judg = [r["mt_judgement"] for r in rows]
    summary = {
        "session_csv": session_csv.name,
        "script_lines": len(gt), "app_turns": len(turns),
        "first_turn": turns[0]["time"], "last_turn": turns[-1]["time"],
        "language_detected_correctly": sum(r["lang"] == ("vi" if r["speaker"] == "Bác sĩ" else "en") for r in rows),
        "asr_error_rate_pct": {k: round(100 * a / b, 2) for k, (a, b) in err.items()},
        "asr_exact_sentences": {k: f"{a}/{b}" for k, (a, b) in exact.items()},
        "translation_judgement": {k: judg.count(k) for k in ("Đúng", "Lệch nhẹ", "Sai")},
        "error_source_of_wrong": {
            s: sum(1 for r in rows if r["mt_judgement"] == "Sai" and r["error_source"] == s)
            for s in ("ASR", "MT", "ASR+MT")
        },
        "safety": {s: sum(1 for t in turns if t["safety_status"] == s) for s in ("ok", "advisory", "blocked")},
        "emergency_flags": [f'{t["turn_index"]}: {t["emergency"]}' for t in turns if t["emergency"]],
        "latency": {k: lat(k) for k in ("asr_ms", "mt_ms", "tts_first_ms", "total_ms")},
    }

    fields = list(rows[0])
    with open(out_dir / "per_turn.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_html(out_dir / "comparison.html", rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def write_html(path: Path, rows: list[dict], s: dict) -> None:
    e = html.escape
    color = {"Đúng": "ok", "Lệch nhẹ": "warn", "Sai": "bad"}
    body = []
    for r in rows:
        asr = e(r["asr_text"]) + (f'<div class="retry">lần 1: {e(r["retried_asr"])}</div>' if r["retried_asr"] else "")
        flag = (" · " + e(r["emergency"])) if r["emergency"] else ""
        body.append(
            f'<tr><td>{r["no"]}</td><td>{e(r["speaker"])}<br><span class="id">{r["id"]}</span></td>'
            f'<td>{e(r["ground_truth"])}</td><td>{asr}</td><td class="num">{r["asr_error_rate_pct"]:g}%</td>'
            f'<td>{e(r["translation"])}</td>'
            f'<td><span class="tag {color[r["mt_judgement"]]}">{e(r["mt_judgement"])}</span>'
            f'{"<br><small>" + e(r["error_source"]) + "</small>" if r["error_source"] else ""}'
            f'{"<br><small>" + e(r["note"]) + "</small>" if r["note"] else ""}</td>'
            f'<td class="num">{float(r["total_ms"]) / 1000:.2f}s<br><small>{e(r["safety"])}{flag}</small></td></tr>'
        )
    j, a, lt = s["translation_judgement"], s["asr_error_rate_pct"], s["latency"]["total_ms"]
    head = (
        f"<h1>MediVoice Edge — so sánh mô hình với ground truth (phiên quay nộp chính 16/11/2026)</h1>"
        f"<p>Chế độ Hội thoại, cặp Việt ⇄ Anh, laptop chỉ CPU, offline, có tiếng ồn nền. {s['script_lines']} câu kịch bản → "
        f"{s['app_turns']} lượt app ({s['first_turn']}–{s['last_turn']}; 1 câu nói lại). "
        f"Nguồn: {e(s['session_csv'])} (Xuất phiên của app).</p>"
        f"<table class='sum'><tr><th>ASR tiếng Việt (lỗi âm tiết)</th><td>{a['vi']}% · đúng nguyên câu {s['asr_exact_sentences']['vi']}</td></tr>"
        f"<tr><th>ASR tiếng Anh (WER)</th><td>{a['en']}% · đúng nguyên câu {s['asr_exact_sentences']['en']}</td></tr>"
        f"<tr><th>Nhận đúng ngôn ngữ</th><td>{s['language_detected_correctly']}/{s['script_lines']}</td></tr>"
        f"<tr><th>Bản dịch (đánh giá thủ công)</th><td>Đúng {j['Đúng']} · Lệch nhẹ {j['Lệch nhẹ']} · Sai {j['Sai']} "
        f"(câu Sai do ASR {s['error_source_of_wrong']['ASR']}, MT {s['error_source_of_wrong']['MT']}, ASR+MT {s['error_source_of_wrong']['ASR+MT']})</td></tr>"
        f"<tr><th>Thời gian máy xử lý (ASR+MT+âm thanh đầu)</th><td>p50 {lt['p50_ms'] / 1000:.2f} s · p95 {lt['p95_ms'] / 1000:.2f} s · max {lt['max_ms'] / 1000:.2f} s ({lt['n']} lượt)</td></tr>"
        f"<tr><th>Cổng an toàn / cảnh báo cấp cứu</th><td>ok {s['safety']['ok']} · cảnh báo nhẹ {s['safety']['advisory']} · chặn {s['safety']['blocked']} · "
        f"{e('; '.join(s['emergency_flags']) or 'không')}</td></tr></table>"
        "<p class='m'>Lỗi ASR: tiếng Việt tính theo âm tiết, tiếng Anh theo từ; chữ thường, bỏ dấu câu. "
        "Không có bản dịch tham chiếu nên cột Bản dịch là đánh giá thủ công theo ý của câu ground truth: "
        "<b>Đúng</b> = đủ ý; <b>Lệch nhẹ</b> = hiểu được nhưng sai đại từ/ngữ khí hoặc mất chi tiết nhỏ; "
        "<b>Sai</b> = sai ý. Cột cuối: thời gian máy xử lý của lượt và trạng thái cổng an toàn.</p>"
    )
    css = """@page{size:A4 landscape;margin:10mm}body{font-family:'Segoe UI',Arial,sans-serif;font-size:8.6pt;color:#1b1f24}
h1{font-size:13pt;margin:0 0 4px;color:#0b4f6c}p{margin:3px 0}.m{color:#555;font-size:8pt;margin-bottom:6px}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #e1e5e8;padding:3px 5px;vertical-align:top;text-align:left}
thead th{background:#e8eef2;font-size:8pt}tr{break-inside:avoid}.num{text-align:right;white-space:nowrap}
.sum{width:auto;margin:6px 0}.sum th{background:#f3f6f8;font-weight:600;width:260px}
.id{color:#777;font-size:7.5pt}.retry{color:#a33;font-size:7.5pt}small{color:#666}
.tag{padding:0 4px;border-radius:3px;font-weight:600}.ok{background:#dff3e6;color:#11643a}.warn{background:#fdf0d5;color:#8a5a00}.bad{background:#fbe0dd;color:#a3271b}
.sum td{width:auto}.main td:nth-child(1){width:18px;color:#777}.main td:nth-child(2){width:62px}
.main td:nth-child(3),.main td:nth-child(4),.main td:nth-child(6){width:22%}"""
    table = (
        "<table class='main'><thead><tr><th>#</th><th>Người nói</th><th>Ground truth (câu đã đọc)</th><th>ASR của app</th>"
        "<th>Lỗi ASR</th><th>Bản dịch của app</th><th>Đánh giá dịch</th><th>Máy xử lý</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table>"
    )
    path.write_text(
        f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><title>So sánh ground truth</title>"
        f"<style>{css}</style></head><body>{head}{table}</body></html>",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
