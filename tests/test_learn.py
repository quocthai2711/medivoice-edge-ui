"""Phrase learning: ASR-based scoring, progress (stars / XP / streak / review), WSOLA slow
playback and the /api/learn/* endpoints against the fake backend (no models, no microphone)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.web.backend import WebBackend
from src.web.learn_adapter import PHRASEBOOK_PATH, time_stretch
from src.web.learn_progress import ProgressStore
from src.web.learn_scoring import score_attempt, stars_for, strip_vi_tones
from src.web.server import create_app


# ------------------------------------------------------------------ scoring
def _marks(res: dict) -> list[tuple[str, str]]:
    return [(t["t"], t["s"]) for t in res["tokens"]]


def test_exact_match_scores_full_in_every_language() -> None:
    for expected, heard, lang in [
        ("Where does it hurt?", "where does it hurt", "en"),
        ("Tôi bị đau đầu.", "tôi bị đau đầu", "vi"),
        ("我头疼。", "我头疼", "zh"),
        ("배가 아파요.", "배가 아파요", "ko"),
    ]:
        res = score_attempt(expected, heard, lang)
        assert res["score"] == 100 and res["stars"] == 3, (lang, res)
        assert all(t["s"] == "ok" for t in res["tokens"])


def test_vietnamese_tone_slip_is_near_and_loose_score_ignores_it() -> None:
    res = score_attempt("Tôi bị đau đầu.", "tôi bị đau đâu", "vi")
    assert _marks(res)[-1] == ("đầu", "near")
    assert res["score"] < 100 and res["score_loose"] == 100
    assert "dấu" in res["hint"]
    assert strip_vi_tones("bác sĩ") == "bac si" and strip_vi_tones("đầu") == "đâu"


def test_missing_tail_is_reported_and_marked() -> None:
    res = score_attempt("I am allergic to penicillin.", "I am allergic", "en")
    assert [s for _, s in _marks(res)] == ["ok", "ok", "ok", "miss", "miss"]
    assert res["score"] == 60 and res["stars"] == 1
    assert "phần cuối" in res["hint"] and "penicillin" in res["hint"]


def test_digits_contractions_and_fillers_are_normalised() -> None:
    assert score_attempt("Take two tablets three times a day.", "take 2 tablets 3 times a day", "en")["score"] == 100
    assert score_attempt("I don't understand.", "I do not understand", "en")["score"] == 100
    assert score_attempt("Hello.", "um hello", "en")["score"] == 100
    assert score_attempt("一天吃两次。", "一天吃2次", "zh")["score"] == 100
    assert score_attempt("삼 일 됐어요.", "3일 됐어요", "ko")["score"] == 100
    assert score_attempt("Được ba ngày rồi.", "được 3 ngày rồi", "vi")["score"] == 100


def test_korean_one_jamo_off_is_near_and_extra_words_cost() -> None:
    res = score_attempt("배가 아파요.", "배가 아퍼요", "ko")
    assert ("파", "near") in _marks(res) and 80 <= res["score"] < 100
    extra = score_attempt("Hello.", "hello there my friend", "en")
    assert extra["extra"] == 3 and extra["score"] < 100


def test_wrong_script_scores_zero_with_a_hint() -> None:
    res = score_attempt("请进。", "hello", "zh")
    assert res["score"] == 0 and res["wrong_lang"] is True
    assert "tiếng Trung" in res["hint"]
    assert score_attempt("Thank you.", "cảm ơn", "en")["wrong_lang"] is True


def test_star_thresholds() -> None:
    assert [stars_for(s) for s in (100, 85, 84, 65, 64, 40, 39, 0)] == [3, 3, 2, 2, 1, 1, 0, 0]


# ------------------------------------------------------------------ progress
class _Clock:
    def __init__(self) -> None:
        self.day = dt.date(2026, 11, 13)

    def __call__(self) -> dt.date:
        return self.day


def test_progress_stars_xp_streak_and_review(tmp_path: Path) -> None:
    clock = _Clock()
    store = ProgressStore(tmp_path / "p.json", today=clock)
    weak = store.record_attempt("en", "pain-01", 50)
    assert weak["item"]["box"] == 0 and weak["item"]["due"] == "2026-11-13"
    good = store.record_attempt("en", "pain-03", 95)
    assert good["item"]["stars"] == 3 and good["item"]["due"] == "2026-11-16"  # first try >= 85 -> box 2
    s = store.summary("en")
    assert s["review"] == ["pain-01"] and s["streak"] == 1 and s["today_xp"] > 0
    # Repeating a phrase without a better star earns only the small attempt XP.
    again = store.record_attempt("en", "pain-03", 95)
    assert again["xp_gained"] == 2 + 3 and again["new_best"] is False
    # Next day, then a gap: streak counts consecutive days only.
    clock.day += dt.timedelta(days=1)
    assert store.summary("en")["streak"] == 1  # yesterday counts until today has XP
    store.record_attempt("en", "pain-01", 90)
    assert store.summary("en")["streak"] == 2
    clock.day += dt.timedelta(days=3)
    assert store.summary("en")["streak"] == 0
    # Progress survives a restart (file) and is per language.
    reopened = ProgressStore(tmp_path / "p.json", today=clock)
    assert reopened.summary("en")["items"]["pain-03"]["stars"] == 3
    assert reopened.summary("zh")["items"] == {}


def test_lesson_completion_needs_a_star_on_every_phrase(tmp_path: Path) -> None:
    store = ProgressStore(tmp_path / "p.json", today=_Clock())
    assert store.complete_lesson("ko", "x", ["a", "b"])["missing"] == ["a", "b"]
    store.record_attempt("ko", "a", 70)
    store.record_attempt("ko", "b", 41)
    first = store.complete_lesson("ko", "x", ["a", "b"])
    assert first["ok"] and first["xp_gained"] == 20
    assert store.complete_lesson("ko", "x", ["a", "b"])["xp_gained"] == 0  # bonus once
    assert store.summary("ko")["lessons_done"] == {"x": "2026-11-13"}


def test_quiz_mixes_listen_and_say_and_wrong_answers_come_back(tmp_path: Path) -> None:
    book = json.loads(PHRASEBOOK_PATH.read_text(encoding="utf-8"))
    store = ProgressStore(tmp_path / "p.json", today=_Clock())
    qs = store.quiz("en", book["phrases"], book["lessons"], seed=1)
    assert len(qs) == 5 and {q["kind"] for q in qs} == {"listen", "say"}
    for q in qs:
        if q["kind"] == "listen":
            assert len(q["options"]) == 4 and q["phrase_id"] in q["options"] and len(set(q["options"])) == 4
    store.record_quiz_answer("en", qs[0]["phrase_id"], False)
    assert qs[0]["phrase_id"] in store.summary("en")["review"]


# The first curriculum (phrasebook v2): its seven lessons and their phrases. Learners' saved
# progress refers to these ids, so a later curriculum may add to them but must keep them.
V2_LESSONS = {
    "chao-hoi": ["greetings-01", "greetings-02", "greetings-03", "greetings-04", "greetings-06", "greetings-07", "greetings-08", "greetings-09"],
    "trieu-chung": ["symptoms-01", "symptoms-02", "symptoms-04", "symptoms-06", "symptoms-08", "symptoms-09", "symptoms-12"],
    "dau-o-dau": ["pain-01", "pain-03", "pain-04", "pain-05", "pain-06", "pain-08", "pain-12"],
    "thuoc-lieu": ["medicine-02", "medicine-03", "medicine-04", "medicine-06", "medicine-08", "medicine-09", "medicine-11"],
    "di-ung": ["allergy-01", "allergy-02", "allergy-03", "allergy-04", "allergy-06", "allergy-07", "allergy-10"],
    "khan-cap": ["emergency-01", "emergency-02", "emergency-03", "emergency-05", "emergency-06", "emergency-08", "emergency-13"],
    "cam-on-hen-gap": ["thanks-01", "thanks-02", "thanks-04", "thanks-05", "thanks-07", "followup-06", "followup-12", "thanks-09"],
}


def test_phrasebook_lessons_reference_real_phrases() -> None:
    book = json.loads(PHRASEBOOK_PATH.read_text(encoding="utf-8"))
    ids = {p["id"] for p in book["phrases"]}
    assert len(ids) == len(book["phrases"])  # no duplicate phrase id
    lessons = {lesson["id"]: lesson for lesson in book["lessons"]}
    assert len(lessons) == len(book["lessons"])  # no duplicate lesson id
    for lesson in book["lessons"]:
        assert lesson["phrases"] and set(lesson["phrases"]) <= ids, lesson["id"]
        assert len(set(lesson["phrases"])) == len(lesson["phrases"]), lesson["id"]
    for lesson_id, phrases in V2_LESSONS.items():
        assert lesson_id in lessons and set(phrases) <= set(lessons[lesson_id]["phrases"]), lesson_id
    for p in book["phrases"]:
        assert all(p[k].strip() for k in ("vi", "en", "zh", "zh_pinyin", "ko", "ko_rr")), p["id"]
    assert {r["id"] for r in book["native_review"]} <= ids


# ------------------------------------------------------------------ slow playback
def test_time_stretch_slows_without_changing_pitch() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    slow = time_stretch(tone, 0.75, sr)
    assert abs(slow.size - sr / 0.75) < sr * 0.02
    spec = np.abs(np.fft.rfft(slow[2000:-2000]))
    peak_hz = np.argmax(spec) * sr / (slow.size - 4000)
    assert abs(peak_hz - 220) < 5
    assert np.isfinite(slow).all() and np.abs(slow).max() < 0.5


# ------------------------------------------------------------------ endpoints
@pytest.fixture
def client(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>MediVoice Edge</title>", encoding="utf-8")
    app = create_app(lambda: WebBackend(fake=True, project_root=tmp_path), dist=dist)
    with TestClient(app) as c:
        yield c


def test_learn_endpoints_practice_progress_quiz(client: TestClient, tmp_path: Path) -> None:
    book = client.get("/api/learn/phrasebook").json()
    assert book["lessons"][0]["id"] == "chao-hoi"
    assert set(book["status"]) == {"vi", "en", "zh", "ko"} and book["status"]["ko"]["listen"] is True
    pid = book["lessons"][0]["phrases"][0]

    r = client.post("/api/learn/speak", json={"phrase_id": pid, "lang": "en", "slow": True}).json()
    assert r["ok"] and r["slow"] is True and r["simulated"] is True

    res = client.post("/api/learn/practice", json={"phrase_id": pid, "lang": "en"}).json()
    assert res["ok"] and res["simulated"] is True and 0 <= res["score"] <= 100
    assert res["progress"]["items"][pid]["attempts"] == 1 and res["xp_gained"] > 0
    assert (tmp_path / "data" / "learn_progress" / "fake_progress.json").is_file()

    prog = client.get("/api/learn/progress?lang=en").json()
    assert prog["xp"] == res["xp_gained"] and prog["goal_xp"] == 100

    done = client.post("/api/learn/lesson/done", json={"lang": "en", "lesson_id": "chao-hoi"}).json()
    assert done["ok"] is False and pid not in done["missing"]

    qs = client.get("/api/learn/quiz?lang=en&seed=3").json()["questions"]
    assert len(qs) == 5
    ans = client.post("/api/learn/quiz/answer", json={"lang": "en", "phrase_id": qs[0]["phrase_id"], "correct": True}).json()
    assert ans["xp_gained"] == 5 and ans["progress"]["quiz"]["correct"] == 1

    assert client.post("/api/learn/progress/reset").json()["ok"]
    assert client.get("/api/learn/progress?lang=en").json()["xp"] == 0


def test_learn_endpoints_reject_bad_input(client: TestClient) -> None:
    assert client.post("/api/learn/practice", json={"phrase_id": "nope-99", "lang": "en"}).status_code == 400
    assert client.get("/api/learn/progress?lang=fr").status_code == 400
    assert client.post("/api/learn/lesson/done", json={"lang": "en", "lesson_id": "nope"}).status_code == 400
    r = client.post("/api/learn/speak", json={"text": "", "lang": "en"}).json()
    assert r["ok"] is False


def test_vietnamese_target_for_foreign_learners(client: TestClient) -> None:
    res = client.post("/api/learn/practice", json={"phrase_id": "pain-04", "lang": "vi"}).json()
    assert res["ok"] and res["expected"] == "Tôi bị đau đầu."
    assert "score_loose" in res and res["progress"]["lang"] == "vi"
