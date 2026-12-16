"""Builds the illustrated guide of the basic sign sets (one self-contained HTML page).

  python make_guide.py --guide-vsl guide_vsl.json --eval-vsl eval_vsl.json --guide-asl guide_asl.json --eval-asl eval_asl.json
        --out docs/sign_basic/HUONG_DAN_KI_HIEU_CO_BAN.html [--copy web/public/huong-dan-ki-hieu.html]

guide_*.json: scripts/sign/basic/guide_clips.py (typical real clip + measured description per sign);
eval_*.json: scripts/sign/basic/eval_basic.py (test accuracy per sign / group / source). The ASL
letters and numbers also get a hand-written description of the standard ASL manual alphabet.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

SRC_NAME = {"vsl102": "VSL 102 lớp", "ptit": "VSL ISLR-100 (PTIT)", "viesign": "VieSign-10K", "aslcitizen": "ASL Citizen",
            "aslnow": "ASLNow: ảnh bàn tay thật đặt lên người thật", "wlasl": "WLASL", "wlasl100": "WLASL (người kí khác dữ liệu học của model)"}
SI = {"vsl": ("viesign", "người kí chưa gặp (VieSign)"), "asl": ("aslcitizen", "người kí chưa gặp (ASL Citizen)")}
SOURCES = {
    "vsl": [
        {"name": "VSL 102 lớp (SSTCN)", "url": "https://github.com/ThanhHai151/SIGN_LANGUAGE/releases/tag/sstcn-dataset-v1",
         "what": "chữ cái có dấu, số 1–10, gia đình, chào hỏi, cảm xúc, sinh hoạt (khung xương MediaPipe)", "license": "nguồn không ghi; chỉ dùng nghiên cứu"},
        {"name": "VSL ISLR 100 từ (PTIT AI Challenge)", "url": "https://huggingface.co/datasets/Ytyx1994/vsl-islr-data",
         "what": "100 từ giao tiếp, bệnh viện", "license": "CC BY 4.0 theo người đăng"},
        {"name": "VieSign-10K", "url": "https://zenodo.org/records/23610105", "what": "từ thường ngày, người kí thử chưa từng gặp", "license": "CC BY 4.0"},
    ],
    "asl": [
        {"name": "ASL Citizen (Desai et al. 2023)", "url": "https://www.microsoft.com/en-us/research/project/asl-citizen/",
         "what": "từ ngữ và số, 52 người kí Điếc/khiếm thính; người kí thử chưa từng gặp", "license": "Microsoft Research, phi thương mại"},
        {"name": "ASLNow fingerspelling", "url": "https://huggingface.co/datasets/sid220/asl-now-fingerspelling",
         "what": "chữ cái A–Z: ảnh bàn tay (MediaPipe) đặt lên người thật thành clip; J, Z vẽ chuyển động mô phỏng", "license": "MIT"},
        {"name": "WLASL", "url": "https://huggingface.co/datasets/Voxel51/WLASL", "what": "thêm người kí cho các số, số 5 và 10", "license": "C-UDA, phi thương mại"},
    ],
}

ASL_NOTES = {
    "A": "Nắm tay, ngón cái áp bên cạnh ngón trỏ; lòng bàn tay hướng ra trước.",
    "B": "Bốn ngón duỗi thẳng, khép sát; ngón cái gập ngang lòng bàn tay.",
    "C": "Các ngón và ngón cái cong lại thành hình chữ C.",
    "D": "Ngón trỏ giơ thẳng; ngón giữa, áp út, út cong chạm đầu ngón cái.",
    "E": "Bốn ngón gập xuống, đầu ngón chạm ngón cái đang gập ngang lòng bàn tay.",
    "F": "Ngón cái chạm ngón trỏ thành vòng tròn; ba ngón còn lại duỗi.",
    "G": "Ngón trỏ và ngón cái chỉ ngang sang bên, song song; các ngón khác nắm.",
    "H": "Ngón trỏ và ngón giữa khép, chỉ ngang sang bên.",
    "I": "Nắm tay, giơ ngón út.",
    "J": "Tay chữ I; ngón út vẽ chữ J trong không khí (đi xuống rồi móc vào).",
    "K": "Ngón trỏ giơ lên, ngón giữa chếch ra trước, đầu ngón cái đặt giữa hai ngón.",
    "L": "Ngón cái và ngón trỏ duỗi thành góc vuông, như chữ L.",
    "M": "Ngón cái kẹp dưới ba ngón trỏ, giữa, áp út đang gập.",
    "N": "Ngón cái kẹp dưới hai ngón trỏ và giữa đang gập.",
    "O": "Các ngón cong chạm đầu ngón cái, như chữ O.",
    "P": "Như chữ K nhưng bàn tay chúc xuống.",
    "Q": "Như chữ G nhưng bàn tay chúc xuống.",
    "R": "Ngón trỏ và ngón giữa bắt chéo nhau.",
    "S": "Nắm tay, ngón cái vắt ngang trước các ngón.",
    "T": "Nắm tay, đầu ngón cái kẹp giữa ngón trỏ và ngón giữa.",
    "U": "Ngón trỏ và ngón giữa giơ thẳng, khép sát.",
    "V": "Ngón trỏ và ngón giữa giơ thẳng, tách ra thành chữ V.",
    "W": "Ba ngón trỏ, giữa, áp út giơ thẳng, tách ra.",
    "X": "Ngón trỏ cong như cái móc; các ngón khác nắm.",
    "Y": "Ngón cái và ngón út duỗi; ba ngón giữa nắm.",
    "Z": "Ngón trỏ vẽ chữ Z trong không khí.",
    "0": "Các ngón cong chạm ngón cái thành số 0 (như chữ O).",
    "1": "Giơ ngón trỏ.",
    "2": "Giơ ngón trỏ và ngón giữa.",
    "3": "Giơ ngón cái, ngón trỏ và ngón giữa.",
    "4": "Giơ bốn ngón; ngón cái gập vào lòng bàn tay.",
    "5": "Xòe cả năm ngón.",
    "6": "Ngón cái chạm đầu ngón út; ba ngón còn lại giơ.",
    "7": "Ngón cái chạm đầu ngón áp út; các ngón khác giơ.",
    "8": "Ngón cái chạm đầu ngón giữa; các ngón khác giơ.",
    "9": "Ngón cái chạm đầu ngón trỏ; ba ngón còn lại giơ.",
    "10": "Giơ ngón cái, các ngón khác nắm; lắc nhẹ cổ tay.",
}
VSL_NOTES = {k: "Hình tay của chữ " + b + ", thêm một động tác nhỏ cho dấu (xem hình động)." for k, b in
             {"Ă": "A", "Â": "A", "Ê": "E", "Ô": "O", "Ơ": "O", "Ư": "U", "Đ": "D"}.items()}
CAT_NOTE = {"asl": {"chu_cai": "hình tay từ ảnh thật, không phải video kí"}}


DRAW_JS = REPO / "web" / "src" / "sign" / "guideDraw.js"


def template() -> str:
    """guide_template.html with the shared drawing code pasted in: web/src/sign/guideDraw.js (also
    used by the app's Tập kí practice panel) at /*__GUIDE_DRAW__*/, its `export ` keywords dropped,
    so the page stays one self-contained file."""
    import re  # noqa: PLC0415

    page = (HERE / "guide_template.html").read_text(encoding="utf-8")
    draw = re.sub(r"^export ", "", DRAW_JS.read_text(encoding="utf-8"), flags=re.M)
    assert "/*__GUIDE_DRAW__*/" in page and "export " not in draw.replace("`export `", "")
    return page.replace("/*__GUIDE_DRAW__*/", draw.replace("</", "<\\/"))


def src_name(src: str) -> str:
    return SRC_NAME.get(src) or (SRC_NAME["wlasl100"] if src.startswith("wlasl") else src)


def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB".replace(".", ",") if n >= 1e6 else f"{round(n / 1e3)} KB"


def with_steps(desc: dict | None) -> dict | None:
    """Numbered steps for a clip measured before guide_clips.py wrote them (ASL sets made on Colab,
    the full sets): the same measurements (shape, place, movement, other hand) as a short list."""
    if not desc or desc.get("steps") or not desc.get("shape"):
        return desc
    plain = lambda t: t.replace("sang phải (ra phía tay thuận)", "sang phải, ra ngoài").replace("sang trái (vào giữa người)", "sang trái, vào giữa người")  # noqa: E731
    out = [f"Tay phải (tay thuận): {desc['shape']}, đặt {desc.get('loc', '')}."]
    for m in desc.get("move") or []:
        m = plain(m)
        m = {"giữ yên tay": "giữ yên một nhịp"}.get(m, m)
        out.append(m[0].upper() + m[1:] + ".")
    text = desc.get("text", "")
    rest = text.split(". ", 1)[1].strip() if ". " in text else ""
    if rest:
        out.append(rest.replace("Tay kia", "Tay trái").replace("tay kia", "tay trái").replace("tay thuận", "tay phải"))
    elif desc.get("hands") == 1:
        out.append("Tay trái thả lỏng, không dùng.")
    return {**desc, "steps": out}


def pack_data(pack: str, guide: dict, ev: dict | None, model: Path) -> dict:
    signs = []
    for s in guide["signs"]:
        item = {k: s[k] for k in ("label", "cat", "vi", "en")}
        if s.get("skip"):
            item["skip"] = s["skip"]
        if s.get("mark"):
            sys.path.insert(0, str(HERE.parent))
            from marks import MARKS  # noqa: PLC0415

            m = MARKS[s["mark"]]
            item["mark"] = {"id": s["mark"], "name": m["vi"], "how": m["how"]}
        item["forms"] = [{"data": f["data"], "ms": f["ms"], "desc": with_steps(f.get("desc")), "src": src_name(f.get("source", ""))}
                         for f in s.get("forms", [])]
        note = (ASL_NOTES if pack == "asl" else VSL_NOTES).get(s["label"]) if s["cat"] in ("chu_cai", "so") else None
        if note:
            item["note"] = note
        if ev and s["label"] in ev["by_sign"]:
            b = ev["by_sign"][s["label"]]
            item["acc"] = {"n": b["n"], "top1": b["top1"]}
            mix = [c["read_as"] for c in ev.get("confusions", []) if c["sign"] == s["label"] and c["n"] >= 2][:2]
            if mix:
                item["mix"] = mix
        signs.append(item)
    out = {"signs": signs, "sources": SOURCES[pack], "catNote": CAT_NOTE.get(pack, {}),
           "size": human(model.stat().st_size) if model.exists() else ""}
    if ev:
        si_src, si_label = SI[pack]
        si = ev["by_source"].get(si_src)
        out["eval"] = {
            "overall": ev["overall"],
            "si": {"top1": si["top1"], "n": si["n"], "label": si_label.replace(")", f", {si['n']:_} clip)".replace("_", "."))} if si else None,
            "groups": ev["by_group"],
            "sources": [{"name": f"{src_name(k)} ({v['note']}, {v['n']} clip)", "top1": v["top1"]} for k, v in ev["by_source"].items()],
            "note": f"Đúng ngay lần đầu trên clip thử chưa dùng khi học ({ev['overall']['n']} clip), đọc như app (clip + 2 bản cắt đầu/cuối). "
                    "Từng nhóm ở trên; từng nguồn dữ liệu ở dưới, kèm việc người kí thử có mới hay không."
                    + (" " + ev["note_marks"] if ev.get("note_marks") else ""),
        }
    return out


FULL_SOURCES = {
    "vsl": SOURCES["vsl"] + [{"name": "WLASL", "url": "https://huggingface.co/datasets/Voxel51/WLASL",
                              "what": "3 trong 5 model của bộ đầy đủ học trước cùng WLASL rồi tinh chỉnh", "license": "C-UDA, phi thương mại"}],
    "asl": [SOURCES["asl"][0],
            {"name": "WLASL", "url": "https://huggingface.co/datasets/Voxel51/WLASL",
             "what": "hình động của các từ ngoài bộ cơ bản (cùng từ, người kí khác với dữ liệu học của model)", "license": "C-UDA, phi thương mại"}],
}


def full_pack(lang: str, guide: dict, ev: dict | None, model: Path, basic_guide: dict | None) -> dict:
    """The full vocabulary of the installed model (models/sign/<lang>.onnx): every label with its
    typical clip; ASL reuses the basic set's ASL Citizen clip where the label is the same (not for a
    sign with an added motion: its basic clip is drawn with the mark, which the full model never learned)."""
    reuse = {}
    if basic_guide:
        for s in basic_guide["signs"]:
            if s.get("forms") and s["forms"][0].get("source") == "aslcitizen" and not s.get("mark"):
                reuse[s["label"]] = s["forms"]
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    signs = []
    for s in guide["signs"]:
        item = {k: s[k] for k in ("label", "cat", "vi", "en")}
        forms = reuse.get(s["label"]) or s.get("forms", [])
        item["forms"] = [{"data": f["data"], "ms": f["ms"], "desc": with_steps(f.get("desc")), "src": src_name(f.get("source", ""))} for f in forms]
        if ev and s["label"] in ev["by_sign"]:
            b = ev["by_sign"][s["label"]]
            item["acc"] = {"n": b["n"], "top1": b["top1"]}
            mix = [c["read_as"] for c in ev.get("confusions", []) if c["sign"] == s["label"] and c["n"] >= 2][:2]
            if mix:
                item["mix"] = mix
        signs.append(item)
    out = {"signs": signs, "sources": FULL_SOURCES[lang], "catNote": {}, "size": human(model.stat().st_size)}
    si_src, si_label = SI[lang]
    if ev:
        si = ev["by_source"].get(si_src)
        out["eval"] = {
            "overall": ev["overall"],
            "si": {"top1": si["top1"], "n": si["n"], "label": si_label.replace(")", f", {si['n']:_} clip)".replace("_", "."))} if si else None,
            "sources": [{"name": f"{src_name(k)} ({v['note']}, {v['n']} clip)", "top1": v["top1"]} for k, v in ev["by_source"].items()],
            "note": f"Model đầy đủ ({len(meta['labels']):_} kí hiệu, ensemble) đọc {ev['overall']['n']:_} clip thử chưa dùng khi học, như app. ".replace("_", ".")
                    + "Kí hiệu không có clip thử thì không có nhãn % trên thẻ.",
        }
    else:
        b = (meta.get("test_by_source") or {}).get(si_src, {})
        out["eval"] = {
            "overall": {"n": meta["test"]["n"], "top1": meta["test"]["top1"]},
            "si": {"top1": b.get("top1", meta["test"]["top1"]), "n": b.get("n", meta["test"]["n"]),
                   "label": si_label.replace(")", f", {b.get('n', meta['test']['n']):_} clip)".replace("_", "."))},
            "sources": [],
            "note": f"Số đo của model đầy đủ lúc huấn luyện ({meta['test']['n']:_} clip của người kí chưa gặp, bộ chia gốc của ASL Citizen). ".replace("_", ".") +
                    "Clip thử từng kí hiệu không còn trên máy nên thẻ không có nhãn %.",
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide-vsl", required=True)
    ap.add_argument("--guide-asl", required=True)
    ap.add_argument("--eval-vsl")
    ap.add_argument("--eval-asl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy", nargs="*", default=[])
    ap.add_argument("--guide-vsl-full", help="guide_clips.py --labels-model models/sign/vsl.json output")
    ap.add_argument("--eval-vsl-full")
    ap.add_argument("--guide-asl-full")
    ap.add_argument("--eval-asl-full")
    ap.add_argument("--site", help="also write a multi-file page with the full sets (index.html + data/*.json), e.g. for an artifact")
    ap.add_argument("--app", help="also write the app's page: <dir>/huong-dan-ki-hieu.html (web/public). The app uses only the simple sets "
                                  "since 16/12/2026: run it without --guide-*-full (with them it adds huong-dan-ki-hieu-data/ and a Bản đầy đủ button)")
    args = ap.parse_args()
    vocab = json.loads((HERE / "vocab.json").read_text(encoding="utf-8"))
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8")) if p and Path(p).exists() else None  # noqa: E731
    data = {
        "generated": "Tạo " + time.strftime("%d/%m/%Y") + " bằng scripts/sign/basic/make_guide.py từ dữ liệu huấn luyện và số đo của model cơ bản.",
        "cats": vocab["categories"],
        "packs": {
            "vsl": pack_data("vsl", load(args.guide_vsl), load(args.eval_vsl), REPO / "models" / "sign" / "vsl_basic.onnx"),
            "asl": pack_data("asl", load(args.guide_asl), load(args.eval_asl), REPO / "models" / "sign" / "asl_basic.onnx"),
        },
    }
    html = template()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", blob)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    for c in args.copy:
        Path(c).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, c)
    print(f"wrote {out} ({human(out.stat().st_size)})" + (f" + {len(args.copy)} copies" if args.copy else ""))
    fulls = {}
    for lang, g, e in (("vsl", args.guide_vsl_full, args.eval_vsl_full), ("asl", args.guide_asl_full, args.eval_asl_full)):
        if g and (args.site or args.app):
            fulls[lang] = full_pack(lang, load(g), load(e), REPO / "models" / "sign" / f"{lang}.onnx", load(args.guide_asl) if lang == "asl" else None)
    if args.site:
        write_site(Path(args.site), "index.html", "data", data, fulls)
    if args.app:
        # the app serves web/dist files by path: the page and a folder of its own beside it
        write_site(Path(args.app), "huong-dan-ki-hieu.html", "huong-dan-ki-hieu-data", data, fulls)
    return 0


SEARCH_BASIC = ("Bảng hướng dẫn động tác ngôn ngữ kí hiệu cơ bản tiếng Việt (VSL) và Mỹ (ASL): chữ cái, số đếm, chào hỏi, "
                "giao tiếp, gia đình, sinh hoạt, bệnh viện, cảm xúc.")


def write_site(site: Path, page_name: str, data_dir: str, data: dict, fulls: dict) -> None:
    """The page with the simple sets inline. With full sets (the artifact) they are files beside it,
    fetched when opened; without (the app's page: since 16/12/2026 the app uses only the simple
    sets) the page has no Bản đầy đủ button and no data folder."""
    n = {k: len([s for s in v["signs"] if not s.get("skip")]) for k, v in data["packs"].items()}
    page = template()
    if fulls:
        (site / data_dir).mkdir(parents=True, exist_ok=True)
        more = {}
        for lang, fp in fulls.items():
            f = site / data_dir / f"{lang}_full.json"
            f.write_text(json.dumps(fp, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            more[lang] = f"{data_dir}/{lang}_full.json"
            print(f"  {data_dir}/{lang}_full.json: {len(fp['signs'])} signs, {human(f.stat().st_size)}")
        full_n = {k: len(v["signs"]) for k, v in fulls.items()}
        sdata = {**data, "more": more, "title": "Kí hiệu MediVoice đã huấn luyện",
                 "lede": f"Mọi kí hiệu mà các model kí hiệu của MediVoice đã học: bản đầy đủ (VSL {full_n.get('vsl', 0):_}, ASL {full_n.get('asl', 0)}) "
                         f"và bản đơn giản (VSL {n['vsl']}, ASL {n['asl']}), mỗi kí hiệu kèm động tác thật của một người kí. ".replace("_", ".") +
                         "Bấm vào thẻ để xem to; tay thuận màu xanh dương, tay kia màu xanh lá."}
        search = ("Bảng hướng dẫn động tác mọi kí hiệu tiếng Việt (VSL) và Mỹ (ASL) mà các model đã học: bản đầy đủ xếp theo chữ cái "
                  "và bản đơn giản 8 nhóm (chữ cái, số đếm, chào hỏi, giao tiếp, gia đình, sinh hoạt, bệnh viện, cảm xúc).")
    else:
        sdata = {k: v for k, v in data.items() if k != "more"}
        sdata["title"] = "Hướng dẫn kí hiệu MediVoice (bản đơn giản)"
        sdata["lede"] = (f"Mọi kí hiệu mà app MediVoice nhận được, bản đơn giản (VSL {n['vsl']}, ASL {n['asl']} kí hiệu), mỗi kí hiệu kèm "
                         "động tác thật của một người kí. Bấm vào thẻ để xem to; tay thuận màu xanh dương, tay kia màu xanh lá.")
        search = ("Bảng hướng dẫn động tác các kí hiệu tiếng Việt (VSL) và Mỹ (ASL) mà app MediVoice nhận (bản đơn giản): chữ cái, "
                  "số đếm, chào hỏi, giao tiếp, gia đình, sinh hoạt, bệnh viện, cảm xúc.")
    page = page.replace("<title>Hướng dẫn kí hiệu cơ bản</title>", f"<title>{sdata['title']}</title>")
    page = page.replace(SEARCH_BASIC, search)
    page = page.replace("/*__DATA__*/null", json.dumps(sdata, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (site / page_name).write_text(page, encoding="utf-8")
    print(f"wrote {site / page_name} ({human((site / page_name).stat().st_size)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
