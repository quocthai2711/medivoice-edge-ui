"""Shared fixtures for the learning-module tests: a small curriculum (14 phrases, 3 lessons in
2 units, 8 words, 1 dialogue, a sounds primer), an injected clock and a fake-backend API client.

No test in this file: the other ``test_learn_*`` modules import from it. Everything runs against
the fake backend with the scripted delays switched off (no model, no microphone, no speaker).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.web.learn_content import Content

_P = [
    # id, category, speaker, vi, en, zh, zh_pinyin, ko, ko_rr
    ("g1", "greetings", "both", "Xin chào.", "Hello.", "你好。", "Nǐ hǎo.", "안녕하세요.", "Annyeonghaseyo."),
    ("g2", "greetings", "staff", "Mời anh chị vào.", "Please come in.", "请进。", "Qǐng jìn.", "들어오세요.", "Deureooseyo."),
    ("g3", "greetings", "staff", "Mời anh chị ngồi.", "Please have a seat.", "请坐。", "Qǐng zuò.", "앉으세요.", "Anjeuseyo."),
    ("g4", "greetings", "staff", "Tôi là bác sĩ.", "I am a doctor.", "我是医生。", "Wǒ shì yīshēng.", "저는 의사입니다.", "Jeoneun uisaimnida."),
    ("g5", "greetings", "both", "Tôi không hiểu.", "I don't understand.", "我听不懂。", "Wǒ tīng bù dǒng.", "무슨 말인지 모르겠어요.", "Museun marinji moreugesseoyo."),
    ("g6", "greetings", "both", "Xin nói chậm lại.", "Please speak slowly.", "请说慢一点。", "Qǐng shuō màn yīdiǎn.", "천천히 말해 주세요.", "Cheoncheonhi malhae juseyo."),
    ("p1", "pain", "staff", "Anh chị đau ở đâu?", "Where does it hurt?", "您哪里疼？", "Nín nǎlǐ téng?", "어디가 아프세요?", "Eodiga apeuseyo?"),
    ("p2", "pain", "patient", "Tôi bị đau đầu.", "I have a headache.", "我头疼。", "Wǒ tóu téng.", "머리가 아파요.", "Meoriga apayo."),
    ("p3", "pain", "patient", "Tôi bị đau bụng.", "I have a stomachache.", "我肚子疼。", "Wǒ dùzi téng.", "배가 아파요.", "Baega apayo."),
    ("p4", "pain", "patient", "Tôi bị sốt từ hôm qua.", "I have had a fever since yesterday.", "我从昨天开始发烧。", "Wǒ cóng zuótiān kāishǐ fāshāo.", "어제부터 열이 나요.", "Eojebuteo yeori nayo."),
    ("m1", "medicine", "staff", "Uống một viên sau khi ăn.", "Take one tablet after meals.", "饭后吃一片。", "Fàn hòu chī yī piàn.", "식후에 한 알 드세요.", "Sikhue han al deuseyo."),
    ("m2", "medicine", "staff", "Anh chị có dị ứng thuốc không?", "Are you allergic to any medicine?", "您对药物过敏吗？", "Nín duì yàowù guòmǐn ma?", "약 알레르기가 있으세요?", "Yak allereugiga isseuseyo?"),
    ("m3", "medicine", "patient", "Tôi bị dị ứng với penicillin.", "I am allergic to penicillin.", "我对青霉素过敏。", "Wǒ duì qīngméisù guòmǐn.", "페니실린 알레르기가 있어요.", "Penisillin allereugiga isseoyo."),
    ("m4", "medicine", "staff", "Uống thuốc hai lần một ngày.", "Take the medicine twice a day.", "一天吃两次药。", "Yī tiān chī liǎng cì yào.", "하루에 두 번 약을 드세요.", "Harue du beon yageul deuseyo."),
]
_W = [
    # id, topic, vi, en, zh, zh_pinyin, ko, ko_rr, phrases
    ("head", "body", "đau đầu", "headache", "头疼", "tóuténg", "두통", "dutong", ["p2"]),
    ("stomach", "body", "bụng", "stomach", "肚子", "dùzi", "배", "bae", ["p3"]),
    ("fever", "body", "sốt", "fever", "发烧", "fāshāo", "열", "yeol", ["p4"]),
    ("doctor", "body", "bác sĩ", "doctor", "医生", "yīshēng", "의사", "uisa", ["g4"]),
    ("tablet", "medicine", "viên", "tablet", "片", "piàn", "알", "al", ["m1"]),
    ("medicine", "medicine", "thuốc", "medicine", "药", "yào", "약", "yak", ["m2", "m4"]),
    ("allergy", "medicine", "dị ứng", "allergic", "过敏", "guòmǐn", "알레르기", "allereugi", ["m2", "m3"]),
    ("day", "medicine", "ngày", "day", "天", "tiān", "하루", "haru", ["m4"]),
]
_PK = ("id", "category", "speaker", "vi", "en", "zh", "zh_pinyin", "ko", "ko_rr")
_WK = ("id", "topic", "vi", "en", "zh", "zh_pinyin", "ko", "ko_rr", "phrases")

PHRASES = [dict(zip(_PK, row)) for row in _P]
WORDS = [dict(zip(_WK, row)) for row in _W]
LESSON_IDS = ("l-greet", "l-pain", "l-med")


def phrasebook() -> dict[str, Any]:
    return {
        "version": 3,
        "title_vi": "Sổ tay thử nghiệm",
        "categories": [
            {"id": "greetings", "vi": "Chào hỏi", "en": "Greetings"},
            {"id": "pain", "vi": "Đau ở đâu", "en": "Where it hurts"},
            {"id": "medicine", "vi": "Thuốc", "en": "Medicine"},
        ],
        "phrases": [dict(p) for p in PHRASES],
        "lessons": [
            {"id": "l-greet", "vi": "Chào hỏi", "en": "Greetings", "icon": "greetings", "use_vi": "Mở đầu.", "unit": "u1", "level": 1,
             "phrases": ["g1", "g2", "g3", "g4", "g5", "g6"]},
            {"id": "l-pain", "vi": "Đau ở đâu", "en": "Where it hurts", "icon": "pain", "use_vi": "Hỏi chỗ đau.", "unit": "u1", "level": 1,
             "phrases": ["p1", "p2", "p3", "p4"]},
            {"id": "l-med", "vi": "Thuốc", "en": "Medicine", "icon": "medicine", "use_vi": "Dặn thuốc.", "unit": "u2", "level": 2,
             "phrases": ["m1", "m2", "m3", "m4"]},
        ],
        "units": [
            {"id": "u1", "vi": "Tiếp đón", "en": "Reception", "lessons": ["l-greet", "l-pain"]},
            {"id": "u2", "vi": "Dùng thuốc", "en": "Medicines", "lessons": ["l-med"]},
        ],
    }


def vocab() -> dict[str, Any]:
    return {
        "version": 1,
        "topics": [{"id": "body", "vi": "Cơ thể", "en": "Body"}, {"id": "medicine", "vi": "Thuốc", "en": "Medicine"}],
        "words": [dict(w) for w in WORDS],
    }


def dialogues() -> dict[str, Any]:
    return {
        "version": 1,
        "dialogues": [{
            "id": "d-visit", "vi": "Khám đau đầu", "en": "A headache visit", "use_vi": "Hỏi bệnh và dặn thuốc.", "icon": "pain", "level": 1,
            "turns": [
                {"speaker": "staff", "phrase_id": "p1"},
                {"speaker": "patient", "phrase_id": "p2"},
                {"speaker": "staff", "phrase_id": "m2"},
                {"speaker": "patient", "phrase_id": "m3"},
                {"speaker": "staff", "phrase_id": "m4"},
            ],
        }],
    }


def sounds() -> dict[str, Any]:
    tone = {"id": "t1", "symbol": "ā", "example": "妈", "roman": "mā", "meaning_vi": "mẹ", "meaning_en": "mother",
            "tip_vi": "Giữ giọng cao và đều.", "tip_en": "High and level."}
    th = {"id": "th", "symbol": "th", "example": "thank", "roman": "", "meaning_vi": "cảm ơn", "meaning_en": "thank",
          "tip_vi": "Đặt lưỡi giữa hai hàm răng.", "tip_en": "Tongue between the teeth."}
    return {
        "version": 1,
        "languages": {
            "zh": {"intro_vi": "Tiếng Trung có bốn thanh điệu.", "intro_en": "Mandarin has four tones.",
                   "groups": [{"id": "tones", "vi": "Thanh điệu", "en": "Tones", "items": [tone]}]},
            "en": {"intro_vi": "Một số âm tiếng Anh không có trong tiếng Việt.", "intro_en": "Sounds Vietnamese lacks.",
                   "groups": [{"id": "consonants", "vi": "Phụ âm", "en": "Consonants", "items": [th]}]},
        },
    }


def write_content(folder: Path, *, with_optional: bool = True, book: dict[str, Any] | None = None) -> Path:
    """Write the fixture curriculum into ``folder``; returns the phrasebook path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "phrasebook.json"
    path.write_text(json.dumps(book or phrasebook(), ensure_ascii=False), encoding="utf-8")
    if with_optional:
        (folder / "vocab.json").write_text(json.dumps(vocab(), ensure_ascii=False), encoding="utf-8")
        (folder / "dialogues.json").write_text(json.dumps(dialogues(), ensure_ascii=False), encoding="utf-8")
        (folder / "sounds.json").write_text(json.dumps(sounds(), ensure_ascii=False), encoding="utf-8")
    return path


class Clock:
    """An injected date: ``clock.day += timedelta(days=1)`` moves every date in the module."""

    def __init__(self, day: dt.date = dt.date(2026, 11, 13)) -> None:
        self.day = day

    def __call__(self) -> dt.date:
        return self.day

    def forward(self, days: int = 1) -> None:
        self.day += dt.timedelta(days=days)


def right_answer(ex: dict[str, Any]) -> dict[str, Any]:
    """The correct answer of an internal exercise (tests read the grading key; a client cannot)."""
    kind, key = ex["kind"], ex["key"]
    if kind in ("card", "line", "speak"):
        return {}
    if "choice" in key:
        return {"choice": key["choice"]}
    if kind == "order":
        return {"order": list(key["order"])}
    if kind == "fill":
        return {"text": key["answer"]}
    if kind == "dictation":
        return {"text": key["text"]}
    if kind == "match":
        return {"pairs": [[left, right] for left, right in key["pairs"].items()]}
    raise AssertionError(kind)


def wrong_answer(ex: dict[str, Any]) -> dict[str, Any]:
    kind, key = ex["kind"], ex["key"]
    if "choice" in key:
        return {"choice": next(c["id"] for c in ex["public"]["choices"] if c["id"] != key["choice"])}
    if kind == "order":
        return {"order": list(reversed(key["order"]))}
    if kind in ("fill", "dictation"):
        return {"text": "zzz qqq"}
    if kind == "match":
        lefts = list(key["pairs"])
        rights = [key["pairs"][x] for x in lefts]
        return {"pairs": [[left, right] for left, right in zip(lefts, rights[1:] + rights[:1])]}
    raise AssertionError(kind)


@pytest.fixture
def content(tmp_path: Path) -> Content:
    return Content(write_content(tmp_path / "content"))


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fake-backend API client on the fixture curriculum: ``api.c`` (TestClient), ``api.learn``
    (LearnAdapter), ``api.clock``, ``api.backend``, ``api.root`` (the temporary project root)."""
    from src.web.backend import WebBackend
    from src.web.server import create_app

    monkeypatch.setenv("MEDIVOICE_FAKE_LEARN_SPEED", "0")
    monkeypatch.delenv("MEDIVOICE_LEARN_PROGRESS", raising=False)
    book_path = write_content(tmp_path / "content")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    holder: dict[str, Any] = {}
    clock = Clock()

    def make() -> Any:
        backend = WebBackend(fake=True, project_root=tmp_path)
        backend.learn.content = Content(book_path)
        backend.learn.progress.set_clock(clock)
        backend.learn.fake_heard = lambda expected, _lang: expected  # the recogniser "hears" the phrase
        holder["backend"] = backend
        return backend

    app = create_app(make, dist=dist)
    with TestClient(app) as client:
        backend = holder["backend"]
        yield SimpleNamespace(c=client, backend=backend, learn=backend.learn, clock=clock, root=tmp_path, book_path=book_path)


def start(api: Any, **body: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Start a session; returns (public session, internal session with the grading keys)."""
    res = api.c.post("/api/learn/session", json=body)
    assert res.status_code == 200, res.text
    public = res.json()
    return public, api.learn.sessions._all[public["id"]]  # noqa: SLF001


def answer(api: Any, sid: str, ex: dict[str, Any], body: dict[str, Any] | None = None) -> dict[str, Any]:
    res = api.c.post(f"/api/learn/session/{sid}/answer", json={"exercise_id": ex["id"], "answer": right_answer(ex) if body is None else body})
    assert res.status_code == 200, res.text
    return res.json()


def run_all(api: Any, internal: dict[str, Any], *, wrong: set[str] | None = None) -> list[dict[str, Any]]:
    """Answer every exercise of a session (correctly, except the ids in ``wrong``)."""
    out = []
    for ex in internal["exercises"]:
        bad = wrong is not None and ex["id"] in wrong and ex["kind"] not in ("card", "line", "speak")
        out.append(answer(api, internal["id"], ex, wrong_answer(ex) if bad else None))
    return out


def add_turn(api: Any, rid: int, src: str, tgt: str, source: str, translated: str, *, safe: bool = True, codes: tuple[str, ...] = ()) -> None:
    """Put a finished interpreter turn into the session history (as the controller does)."""
    from src.desktop.state import DesktopTranslationOutcome

    outcome = DesktopTranslationOutcome(
        request_id=rid,
        origin="MODEL_RESULT" if safe else "BLOCKED",
        source_text=source,
        source_lang=src,
        target_lang=tgt,
        translated_text=translated if safe else "",
        raw_model_text=translated,
        safety_passed=safe,
        safety_issue_codes=codes,
        requires_confirmation=True,
        confirmed_by_user=False,
        from_cache=False,
        asr_confidence=None,
        asr_ms=0.0,
        mt_ms=0.0,
        norm_ms=0.0,
        engine_label="test",
        source_revision="r",
        model_tier_used="vinai_ct2",
    )
    api.backend.controller.state.add_session_history(outcome)
