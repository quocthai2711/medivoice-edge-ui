"""Offline check of the first-person "-겠습니다 -> -ㄹ게요" rule on saved vi->ko outputs.

Saved outputs already went through the old to_haeyo, so a declarative "…겠어요" is mapped back
to "…겠습니다" (an approximation: the model may have written 겠어요 itself) and the new
to_haeyo is applied. Usage: ko_offer_eval.py [items.jsonl key]  (default: the eval trace)."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtscore  # noqa: E402

from src.pipeline.pairs.ko_style import to_haeyo  # noqa: E402

for t, exp in [("오늘 제가 지불하겠습니다.", "오늘 제가 지불할게요."), ("2만 동 깎아 드리겠습니다.", "2만 동 깎아 드릴게요."),
               ("네, 알려드리겠습니다", "네, 알려드릴게요"), ("제가 먹겠습니다", "제가 먹을게요"),
               ("제가 만들겠습니다.", "제가 만들게요."), ("알겠습니다", "알겠어요"), ("모르겠습니다", "모르겠어요"),
               ("비가 오겠습니다", "비가 오겠어요"), ("주문하시겠습니까?", "주문하시겠어요?"), ("제가 듣겠습니다", "제가 듣겠어요"),
               ("저는 괜찮겠습니다", "저는 괜찮겠어요"), ("네, 보고하겠습니다.", "네, 보고하겠어요."),
               ("잘 알겠습니다, 바로 드리겠습니다.", "잘 알겠어요, 바로 드릴게요.")]:
    got = to_haeyo(t)
    print("OK " if got == exp else "BAD", t, "->", got, "" if got == exp else f"(expected {exp})")

d = Path(r"D:\QBao projects\_tmp\ovac_selftest\final_vi_ko")
refs = {}
for line in (d / "refs.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        refs[r["id"]] = r
rows = []
for line in (d / "trace_run1.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        t = json.loads(line)
        if t["direction"] == "vi2ko":
            rows.append({"id": t["id"], "old": t.get("output_text") or "", "ref": refs[t["id"]]["ref"]})
for i, r in enumerate(rows):
    raw = re.sub(r"겠어요(?=\s*(?:[.!,~]|$))", "겠습니다", r["old"])
    r["new"] = to_haeyo(raw)
    r["idx"] = i
    if r["new"] != r["old"]:
        print(f"[{i} {'DEV' if i % 2 == 0 else 'TEST'} {r['id']}] {r['old']}  =>  {r['new']}   | REF {r['ref']}")
for split, sel in (("ALL", rows), ("DEV", [r for r in rows if r["idx"] % 2 == 0]), ("TEST", [r for r in rows if r["idx"] % 2 == 1])):
    for k in ("old", "new"):
        print(split, k, mtscore.fmt(mtscore.mt_scores([r[k] for r in sel], [r["ref"] for r in sel], "ko")))
