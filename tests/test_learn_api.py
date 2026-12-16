"""The /api/learn/* contract end to end against the fake backend (no model, no microphone):
content views, sessions of every mode, speaking feedback, profiles, own phrases, error paths."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from src.web import learn_exercises as lx
from src.web.learn_demo import seed_demo
from test_learn_fixtures import add_turn, answer, api, phrasebook, right_answer, run_all, start, wrong_answer  # noqa: F401

DAY = "2026-11-13"


def _ids(items: list[dict[str, Any]]) -> list[str]:
    return [a["id"] for a in items]


def _lesson(api: Any, lesson_id: str, lang: str = "en", **kw: Any) -> dict[str, Any]:  # noqa: F811
    _pub, s = start(api, mode="lesson", lang=lang, lesson_id=lesson_id, seed=1, **kw)
    run_all(api, s)
    return api.c.post(f"/api/learn/session/{s['id']}/finish").json()


def _lessons(api: Any, lang: str = "en") -> dict[str, dict[str, Any]]:  # noqa: F811
    return {x["id"]: x for u in api.c.get(f"/api/learn/path?lang={lang}").json()["units"] for x in u["lessons"]}


# ------------------------------------------------------------------ content views
def test_overview_and_path_for_a_new_learner(api: Any) -> None:  # noqa: F811
    o = api.c.get("/api/learn/overview?lang=en").json()
    assert o["fake"] is True and o["new_learner"] is True and o["profile"]["name"] == "Mặc định" and o["profile"]["active"] is True
    assert o["level"]["level"] == 1 and o["level"]["title_vi"] == "Mới bắt đầu"
    assert o["today"] == {"xp": 0, "goal_xp": 100, "streak": 0, "total_xp": 0, "goal_met": False}
    assert o["continue"] == {"lesson_id": "l-greet", "lesson_vi": "Chào hỏi", "unit_id": "u1"}
    assert o["due"] == {"count": 0, "phrases": 0, "words": 0, "my": 0} and o["phrases"]["total"] == 14 and o["words"]["total"] == 8
    assert o["content"] == {**o["content"], "phrases": 14, "lessons": 3, "units": 2, "words": 8, "topics": 2, "dialogues": 1, "sounds": ["en", "zh"], "warnings": []}
    assert set(o["status"]) == {"vi", "en", "zh", "ko"} and o["storage"]["saved"] is True and o["storage"]["file"] == "fake_progress.json"
    assert o["achievements"]["unlocked"] == 0 and o["achievements"]["total"] >= 25

    p = api.c.get("/api/learn/path?lang=en").json()
    assert [(u["id"], u["state"], u["lessons_total"], u["stars_max"]) for u in p["units"]] == [("u1", "open", 2, 6), ("u2", "locked", 1, 3)]
    rows = [x for u in p["units"] for x in u["lessons"]]
    assert [(x["id"], x["state"], x["current"], x["index"]) for x in rows] == [("l-greet", "open", True, 0), ("l-pain", "locked", False, 1), ("l-med", "locked", False, 2)]
    first = rows[0]
    assert (first["stars"], first["stars_max"], first["mastery"], first["seen"], first["due"], first["count"], first["level"]) == (0, 3, 0, 0, 0, 6, 1)
    assert first["phrases"] == ["g1", "g2", "g3", "g4", "g5", "g6"] and rows[2]["level"] == 2 and first["use_vi"] == "Mở đầu."
    assert p["totals"] == {
        "units_total": 2, "units_done": 0, "lessons_total": 3, "lessons_done": 0, "stars": 0, "stars_max": 9, "mastery": 0,
        "current_lesson": "l-greet", "current_lesson_vi": "Chào hỏi", "current_unit": "u1", "start_lesson": None,
    }
    for url in ("overview", "path", "vocab", "dialogues", "stats", "review", "progress"):
        bad = api.c.get(f"/api/learn/{url}?lang=fr")
        assert bad.status_code == 400 and "không có trong phần học" in bad.json()["message"], url


def test_vocab_dialogues_and_sounds_views(api: Any) -> None:  # noqa: F811
    v = api.c.get("/api/learn/vocab?lang=zh").json()
    assert v["available"] is True and v["meaning_lang"] == "vi" and v["totals"] == {"topics": 2, "words": 8, "seen": 0, "learned": 0, "due": 0}
    assert [(t["id"], t["total"], t["mastery"]) for t in v["topics"]] == [("body", 4, 0), ("medicine", 4, 0)]
    word = v["topics"][0]["words"][0]
    assert {k: word[k] for k in ("id", "ref", "text", "roman", "meaning", "meaning_lang", "phrases", "state", "strength", "due")} == {
        "id": "head", "ref": "w:head", "text": "头疼", "roman": "tóuténg", "meaning": "đau đầu", "meaning_lang": "vi",
        "phrases": ["p2"], "state": None, "strength": 0, "due": False,
    }
    for_vi = api.c.get("/api/learn/vocab?lang=vi&meaning_lang=ko").json()
    assert for_vi["meaning_lang"] == "ko" and for_vi["topics"][0]["words"][0]["meaning"] == "두통"

    d = api.c.get("/api/learn/dialogues?lang=ko").json()
    assert d["available"] is True and len(d["dialogues"]) == 1
    talk = d["dialogues"][0]
    assert talk["id"] == "d-visit" and talk["roles"] == {"staff": 3, "patient": 2} and talk["playable"] is True
    assert talk["turns"][1] == {"speaker": "patient", "phrase_id": "p2", "text": "머리가 아파요.", "roman": "Meoriga apayo.", "meaning": "Tôi bị đau đầu.", "meaning_lang": "vi"}
    assert talk["best"] == {"staff": None, "patient": None}

    zh = api.c.get("/api/learn/sounds?lang=zh").json()
    assert zh["available"] is True and zh["groups"][0]["items"][0]["example"] == "妈" and zh["status"]["zh"]["speak"] is True
    assert api.c.get("/api/learn/sounds?lang=ko").json() == {**api.c.get("/api/learn/sounds?lang=ko").json(), "available": False, "groups": []}
    assert set(api.c.get("/api/learn/sounds").json()["languages"]) == {"zh", "en"}
    # A sound item is played through the ordinary speak call (a single token works).
    spoken = api.c.post("/api/learn/speak", json={"lang": "zh", "text": "妈", "slow": True}).json()
    assert spoken == {"ok": True, "first_audio_ms": 300.0, "slow": True, "simulated": True, "seconds": spoken["seconds"]}


# ------------------------------------------------------------------ a lesson, start to finish
def test_lesson_session_end_to_end(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=11)
    again, _ = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=11)
    other, _ = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=12)
    assert pub["exercises"] == again["exercises"] and pub["exercises"] != other["exercises"] and pub["id"] != again["id"]
    assert pub["seed"] == 11 and pub["title_vi"] == "Chào hỏi" and pub["params"] == {"lesson_id": "l-greet", "unit_id": "u1", "size": "normal"}
    assert pub["caps"] == {"tts": True, "asr": True, "skip": []} and pub["simulated"] is True and pub["finished"] is False
    assert pub["state"]["graded"] == 19 and pub["state"]["total"] == 25 and len(pub["state"]["remaining"]) == 25
    text = json.dumps(pub, ensure_ascii=False)
    assert '"key"' not in text and '"solution"' not in text
    for ex in pub["exercises"]:
        assert ex["id"] == f"e{ex['index'] + 1}" and ex["done"] is False and ex["lang"] == "en" and ex["meaning_lang"] == "vi"
        if ex["kind"] in ("listen_meaning", "listen_text", "dictation"):
            assert "ref" not in ex and "text" not in ex and ex["audio"] is True and ex["autoplay"] is True  # the phrase stays hidden

    results = run_all(api, s)
    graded = [r for r in results if r["kind"] not in ("card", "line")]
    assert all(r["ok"] and r["correct"] and r["counted"] and r["first_try"] and r["solution"] for r in graded)
    assert all(r["verdict"] == "seen" and not r["counted"] and r["xp_gained"] == 0 for r in results if r["kind"] == "card")
    assert results[-1]["session"]["completed"] is True and results[-1]["session"]["pct"] == 100 and results[-1]["session"]["remaining"] == []
    first_graded = graded[0]
    ref = first_graded["solution"]["ref"]
    assert first_graded["items"][ref]["box"] == 2 and first_graded["items"][ref]["due"] == "2026-11-16"
    assert _ids(first_graded["new_achievements"]) == ["lang_en"] and first_graded["today"]["streak"] == 1

    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["ok"] and (fin["completed"], fin["perfect"], fin["passed"], fin["stars"], fin["pct"]) == (True, True, True, 3, 100)
    assert fin["lesson"] == {"id": "l-greet", "stars": 3, "best": 100, "runs": 1, "done": DAY, "via": "session"}
    assert fin["first_time"] is True and fin["unit_done"] is False and fin["xp_bonus"] == 25
    assert fin["xp_total"] == fin["xp_answers"] + 25 == sum(r["xp_gained"] for r in results) + 25 == fin["today"]["xp"]
    assert {"lang_en", "first_lesson", "perfect_lesson"} <= set(_ids(fin["session_achievements"])) and fin["weak_refs"] == []
    assert len(fin["review"]) == 19 and all(row["verdict"] == "correct" and row["credit"] == 1.0 for row in fin["review"])
    # finish is idempotent; the session is closed.
    assert api.c.post(f"/api/learn/session/{pub['id']}/finish").json() == fin
    assert api.c.get("/api/learn/progress?lang=en").json()["xp"] == fin["xp_total"]
    late = api.c.post(f"/api/learn/session/{pub['id']}/answer", json={"exercise_id": "e2", "answer": right_answer(s["exercises"][1])})
    assert late.status_code == 400 and "đã kết thúc" in late.json()["message"]
    seen = api.c.get(f"/api/learn/session/{pub['id']}").json()
    assert seen["finished"] is True and seen["result"] == fin and all(ex["done"] for ex in seen["exercises"])

    rows = _lessons(api)
    assert (rows["l-greet"]["state"], rows["l-greet"]["stars"], rows["l-greet"]["mastery"], rows["l-greet"]["seen"], rows["l-greet"]["done_day"]) == ("done", 3, 60, 6, DAY)
    assert (rows["l-pain"]["state"], rows["l-pain"]["current"], rows["l-med"]["state"]) == ("open", True, "locked")
    v1 = api.c.get("/api/learn/progress?lang=en").json()  # the first Learn screen still reads this
    assert v1["lessons_done"] == {"l-greet": DAY} and set(v1["items"]) == {"g1", "g2", "g3", "g4", "g5", "g6"} and v1["review"] == []
    assert v1["profile"]["name"] == "Mặc định" and v1["level"]["level"] >= 1 and v1["goal_xp"] == 100

    second = _lesson(api, "l-pain")
    assert second["unit_done"] is True and "unit_done" in _ids(second["new_achievements"])
    p = api.c.get("/api/learn/path?lang=en").json()
    assert [(u["state"], u["lessons_done"], u["stars"], u["done_day"]) for u in p["units"]] == [("done", 2, 6, DAY), ("open", 0, 0, None)]
    assert p["totals"]["current_lesson"] == "l-med" and p["totals"]["units_done"] == 1
    third = _lesson(api, "l-med")
    assert third["unit_done"] is True
    assert api.c.get("/api/learn/path?lang=en").json()["totals"]["current_lesson"] is None
    assert api.c.get("/api/learn/overview?lang=en").json()["continue"] is None
    # Another language has its own path.
    assert _lessons(api, "ko")["l-greet"]["state"] == "open" and _lessons(api, "ko")["l-greet"]["mastery"] == 0


@pytest.mark.parametrize("lang", ["zh", "ko", "vi"])
def test_a_lesson_works_in_every_language(api: Any, lang: str) -> None:  # noqa: F811
    fin = _lesson(api, "l-pain", lang, meaning_lang="ko")
    assert fin["passed"] and fin["perfect"] and fin["lesson"]["stars"] == 3
    assert _lessons(api, lang)["l-pain"]["state"] == "done"
    stats = api.c.get(f"/api/learn/stats?lang={lang}").json()
    assert all(stats["skills"][skill]["accuracy"] == 100 for skill in ("listen", "speak", "read", "write"))


def test_short_lesson_and_capability_skips(api: Any) -> None:  # noqa: F811
    normal, _ = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=2)
    short, _ = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=2, size="short")
    assert short["state"]["graded"] < normal["state"]["graded"]
    quiet, _ = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=2, skip=["speak", "listen", "type"])
    kinds = {(ex["kind"], ex.get("mode")) for ex in quiet["exercises"]}
    assert not kinds & {("speak", None), ("dictation", None), ("listen_meaning", None), ("listen_text", None), ("fill", "type")}
    assert quiet["caps"]["skip"] == ["listen", "speak", "type"]
    # A language the machine cannot speak or recognise still gets a lesson (reading and writing).
    api.backend.controller.client.supported_pairs = lambda: ["vi-en"]
    assert api.c.get("/api/learn/status").json()["status"]["ko"] == {"speak": False, "listen": False, "loaded": True, "note": "đang chuẩn bị"}
    ko, _ = start(api, mode="lesson", lang="ko", lesson_id="l-pain", seed=2)
    assert ko["caps"] == {"tts": False, "asr": False, "skip": []} and ko["state"]["graded"] >= 8
    assert all(ex["audio"] is False and ex["kind"] not in ("speak", "dictation", "listen_meaning", "listen_text") for ex in ko["exercises"])


def test_first_answer_counts_retries_do_not_and_skips_score_zero(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="practice", lang="en", refs=["p1", "p2", "p3"], kinds=["meaning_pick"])
    e1, e2, e3 = s["exercises"]
    miss = answer(api, pub["id"], e1, wrong_answer(e1))
    assert (miss["verdict"], miss["correct"], miss["counted"], miss["first_try"], miss["xp_gained"], miss["score"]) == ("wrong", False, True, True, 0, 0)
    assert miss["detail"]["choice"] == e1["key"]["choice"] and miss["solution"]["text"] == "Where does it hurt?"
    assert miss["solution"]["audio"] == {"lang": "en", "ref": "p1"} and miss["items"]["p1"]["box"] == 0 and miss["items"]["p1"]["due"] == DAY
    retry = answer(api, pub["id"], e1)
    assert (retry["verdict"], retry["counted"], retry["first_try"], retry["xp_gained"], retry["items"]) == ("correct", False, False, 0, {})
    assert retry["session"]["correct"] == 0 and retry["session"]["answered"] == 1
    assert api.c.get("/api/learn/progress?lang=en").json()["items"]["p1"]["attempts"] == 1
    skipped = answer(api, pub["id"], e2, {"skip": True})
    assert skipped["skipped"] is True and skipped["session"]["skipped"] == 1 and "p2" not in api.c.get("/api/learn/progress?lang=en").json()["items"]
    good = answer(api, pub["id"], e3)
    assert good["xp_gained"] == 2 and good["session"]["completed"] is True
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert (fin["answered"], fin["skipped"], fin["correct"], fin["pct"], fin["perfect"], fin["xp_bonus"]) == (2, 1, 1, 33, False, 0)
    assert fin["weak_refs"] == ["p1", "p2"] and [r["verdict"] for r in fin["review"]] == ["wrong", "skipped", "correct"]
    again, s2 = start(api, mode="practice", lang="en", refs=fin["weak_refs"])  # "luyện lại câu sai"
    assert [ex["refs"] for ex in s2["exercises"]] == [["p1"], ["p2"]]


def test_a_failed_or_unfinished_lesson_is_not_marked_done(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="lesson", lang="en", lesson_id="l-pain", seed=4)
    early = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert early["completed"] is False and early["passed"] is False and "lesson" not in early and early["stars"] == 0
    assert _lessons(api)["l-pain"]["runs"] == 0
    pub, s = start(api, mode="lesson", lang="en", lesson_id="l-greet", seed=4)
    api.learn.fake_heard = lambda _e, _l: "something else entirely"
    run_all(api, s, wrong={ex["id"] for ex in s["exercises"]})
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["completed"] is True and fin["passed"] is False and fin["stars"] == 0 and fin["pct"] < 60 and fin["xp_bonus"] == 0
    assert fin["lesson"] == {"id": "l-greet", "stars": 0, "best": fin["pct"], "runs": 1} and len(fin["weak_refs"]) == 6
    row = _lessons(api)["l-greet"]
    assert (row["state"], row["runs"], row["best_pct"], row["due"]) == ("open", 1, fin["pct"], 6)


# ------------------------------------------------------------------ speaking feedback
def test_speaking_attempt_playback_and_pace(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="practice", lang="vi", refs=["p2"], kinds=["speak"])
    ex = s["exercises"][0]
    assert ex["public"]["text"] == "Tôi bị đau đầu." and ex["public"]["prompt"] == {"text": "I have a headache.", "lang": "en"}
    assert api.c.get("/api/learn/attempt").json() == {"available": False}
    nothing = api.c.post("/api/learn/attempt/play").json()
    assert nothing["ok"] is False and nothing["reason"] == "no_attempt"

    api.learn.fake_heard = lambda _e, _l: "tôi bị đau"
    first = answer(api, pub["id"], ex, {})
    assert (first["verdict"], first["score"], first["stars"], first["counted"], first["first_try"]) == ("near", 75, 2, True, True)
    assert [t["s"] for t in first["detail"]["tokens"]] == ["ok", "ok", "ok", "miss"] and first["detail"]["heard"] == "tôi bị đau"
    assert first["xp_gained"] == 12 and first["items"]["p2"]["stars"] == 2
    assert first["pace"]["reference_s"] is None and first["pace"]["label"] is None and first["pace"]["attempt_s"] > 0  # sample not played yet
    info = first["attempt"]
    assert info["available"] is True and info["lang"] == "vi" and info["ref"] == "p2" and len(info["envelope"]) == 40 and info["simulated"] is True
    assert max(info["envelope"]) == 1.0 and info["seconds"] == first["pace"]["attempt_s"]

    sample = api.c.post(f"/api/learn/session/{pub['id']}/speak", json={"exercise_id": "e1"}).json()
    assert sample["ok"] and sample["simulated"] is True and sample["seconds"] > 0
    api.learn.fake_heard = lambda expected, _l: expected
    second = answer(api, pub["id"], ex, {})
    assert (second["verdict"], second["stars"], second["counted"], second["first_try"]) == ("correct", 3, True, False)  # every spoken attempt is recorded
    assert second["items"]["p2"]["stars"] == 3 and second["items"]["p2"]["attempts"] == 2 and second["session"]["correct"] == 1
    pace = second["pace"]
    # The reported numbers agree exactly: the ratio is computed from the rounded durations.
    assert pace["reference_s"] == sample["seconds"] and pace["ratio"] == round(pace["attempt_s"] / pace["reference_s"], 2)
    assert pace["label"] in ("slower", "similar", "faster") and "giây" in pace["hint"] and pace["simulated"] is True
    assert api.c.get("/api/learn/stats?lang=vi").json()["missed"] == [{"token": "đầu", "count": 1, "last": DAY}]

    played = api.c.post("/api/learn/attempt/play").json()
    assert played == {"ok": True, "seconds": info["seconds"], "simulated": True}
    assert api.c.delete("/api/learn/attempt").json() == {"ok": True} and api.c.get("/api/learn/attempt").json() == {"available": False}

    # Silence is not an answer: nothing is recorded and the learner may try again.
    api.learn.fake_heard = lambda _e, _l: ""
    silent = api.c.post(f"/api/learn/session/{pub['id']}/answer", json={"exercise_id": "e1", "answer": {}}).json()
    assert silent["ok"] is False and silent["reason"] == "no_speech" and silent["session"]["answered"] == 1
    assert api.c.get("/api/learn/progress?lang=vi").json()["items"]["p2"]["attempts"] == 2
    # No audio was written anywhere, and the recogniser's text is not in the progress file.
    files = [p for p in api.root.rglob("*") if p.is_file()]
    assert not [p for p in files if p.suffix.lower() in (".wav", ".npy", ".flac", ".ogg", ".mp3", ".pcm", ".raw")]
    assert "tôi bị đau" not in (api.root / "data" / "learn_progress" / "fake_progress.json").read_text(encoding="utf-8")


def test_attempt_audio_expires_and_is_dropped_when_the_learner_changes(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from src.web import learn_adapter

    done = api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "g1"}).json()
    assert done["ok"] and done["attempt"]["available"] is True and done["score"] == 100 and done["progress"]["items"]["g1"]["stars"] == 3
    assert done["pace"]["attempt_s"] > 0 and done["new_achievements"] and done["today"]["xp"] == done["xp_gained"]
    other = api.c.post("/api/learn/profiles", json={"name": "Chị Lan"}).json()
    assert other["profile"]["active"] is True and api.c.get("/api/learn/attempt").json() == {"available": False}
    api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "g1"})
    assert api.c.get("/api/learn/attempt").json()["available"] is True
    monkeypatch.setattr(learn_adapter, "ATTEMPT_TTL_S", -1.0)
    assert api.c.get("/api/learn/attempt").json() == {"available": False}
    assert api.c.post("/api/learn/attempt/play").json()["reason"] == "no_attempt"


def test_tap_a_word_speaking_and_practice(api: Any) -> None:  # noqa: F811
    for body in ({"lang": "ko", "word_id": "head"}, {"lang": "zh", "ref": "w:fever", "slow": True}, {"lang": "en", "text": "headache"}, {"lang": "vi", "phrase_id": "p2"}):
        res = api.c.post("/api/learn/speak", json=body).json()
        assert res["ok"] is True and res["slow"] is bool(body.get("slow")), body
    assert api.c.post("/api/learn/speak", json={"lang": "en", "text": "a" * 301}).json() == {"ok": False, "message": "Câu quá dài để đọc (tối đa 300 ký tự)."}
    assert api.c.post("/api/learn/speak", json={"lang": "en", "text": "   "}).json()["ok"] is False
    assert api.c.post("/api/learn/speak", json={"lang": "fr", "text": "bonjour"}).json()["ok"] is False
    assert api.c.post("/api/learn/speak", json={"lang": "en", "word_id": "nope"}).status_code == 400
    assert api.c.post("/api/learn/speak", json={"lang": "en", "text": 5}).status_code == 400
    word = api.c.post("/api/learn/practice", json={"lang": "zh", "word_id": "fever"}).json()
    assert word["ok"] and word["expected"] == "发烧" and [t["r"] for t in word["tokens"]] == ["fā", "shāo"] and word["xp_gained"] > 0
    assert api.c.get("/api/learn/vocab?lang=zh").json()["topics"][0]["words"][2]["state"]["stars"] == 3
    token = api.c.post("/api/learn/practice", json={"lang": "en", "text": "headache"}).json()
    assert token["ok"] and token["score"] == 100 and "xp_gained" not in token and "progress" not in token  # a free token is scored only
    assert api.c.post("/api/learn/practice", json={"lang": "en"}).json()["reason"] == "no_phrase"


def test_mandarin_tone_feedback_through_the_api(api: Any) -> None:  # noqa: F811
    api.learn.fake_heard = lambda _e, _l: "我十医生"  # 十 shí for 是 shì
    res = api.c.post("/api/learn/practice", json={"lang": "zh", "phrase_id": "g4"}).json()
    tok = res["tokens"][1]
    assert res["score"] == 88 and tok["s"] == "near" and tok["r"] == "shì" and tok["tone"] == {"syllable": "shi", "want": 4, "got": 2}
    assert "thanh 4" in res["hint"]
    api.learn.fake_heard = lambda _e, _l: "我是一生"  # 一 yī for 医 yī: a homophone
    assert api.c.post("/api/learn/practice", json={"lang": "zh", "phrase_id": "g4"}).json()["score"] == 100


def test_pipeline_guard_is_respected(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="practice", lang="en", refs=["p1"], kinds=["speak", "meaning_pick"])
    api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "p1"})
    with api.backend.guard.hold("batch"):
        calls = [
            api.c.post("/api/learn/speak", json={"lang": "en", "phrase_id": "p1"}),
            api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "p1"}),
            api.c.post("/api/learn/attempt/play"),
            api.c.post(f"/api/learn/session/{pub['id']}/speak", json={"exercise_id": "e1"}),
            api.c.post(f"/api/learn/session/{pub['id']}/answer", json={"exercise_id": "e1", "answer": {}}),
        ]
        for res in calls:
            assert res.status_code == 409 and res.json()["ok"] is False and "đang bận (đang chạy loạt file)" in res.json()["message"]
        assert answer(api, pub["id"], s["exercises"][1])["correct"] is True  # no pipeline needed: still answers
        assert api.c.get("/api/learn/overview?lang=en").status_code == 200
    assert s["exercises"][0]["state"]["tries"] == 0
    assert api.c.post("/api/learn/speak", json={"lang": "en", "phrase_id": "p1"}).json()["ok"] is True
    # While translation is recording, learning does not take the microphone either.
    api.backend.controller.state.stage = "RECORDING_MIC"
    busy = api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "p1"})
    assert busy.status_code == 409 and "đang phiên dịch" in busy.json()["message"]
    api.backend.controller.state.stage = "IDLE"


# ------------------------------------------------------------------ typed answers
def test_dictation_and_fill_through_the_api(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="practice", lang="vi", refs=["p2"], kinds=["dictation", "fill_type", "fill_choose", "order"])
    dictation, typed, chosen, order = s["exercises"]
    near = answer(api, pub["id"], dictation, {"text": "toi bi dau dau"})
    assert (near["verdict"], near["correct"], near["score"], near["stars"], near["xp_gained"]) == ("near", False, 50, 1, 2)
    assert [t["s"] for t in near["detail"]["tokens"]] == ["near"] * 4 and "dấu" in near["detail"]["hint"] and near["detail"]["score_loose"] == 100
    assert near["items"]["p2"]["box"] == 1 and near["detail"]["answer"] == "Tôi bị đau đầu."
    ok = answer(api, pub["id"], typed, {"text": typed["key"]["answer"].upper() + "!"})
    assert ok["verdict"] == "correct" and ok["mode"] == "type" and ok["xp_gained"] == 3
    assert answer(api, pub["id"], chosen)["xp_gained"] == 2 and answer(api, pub["id"], order)["xp_gained"] == 3
    stats = api.c.get("/api/learn/stats?lang=vi").json()
    assert stats["skills"]["write"] == {"answers": 3, "correct": 2, "accuracy": 67} and stats["skills"]["listen"]["answers"] == 1
    assert stats["skills"]["read"]["answers"] == 1 and stats["kinds"]["fill"]["answers"] == 2
    assert {m["token"] for m in stats["missed"]} == {"tôi", "bị", "đau", "đầu"}  # the sentence-initial capital is dropped

    pub, s = start(api, mode="practice", lang="zh", refs=["g4"], kinds=["dictation"])
    assert s["exercises"][0]["public"]["accepts"] == ["script", "roman"]
    pinyin = answer(api, pub["id"], s["exercises"][0], {"text": "wo3 shi4 yi1sheng1"})
    assert pinyin["verdict"] == "correct" and pinyin["detail"]["input_mode"] == "roman" and pinyin["xp_gained"] == 4
    pub, s = start(api, mode="practice", lang="ko", refs=["g4"], kinds=["dictation"])
    assert answer(api, pub["id"], s["exercises"][0], {"text": "jeoneun uisaimnida"})["detail"]["input_mode"] == "roman"


# ------------------------------------------------------------------ review, quiz, tests, placement
def test_review_takes_due_items_weakest_first_across_days(api: Any) -> None:  # noqa: F811
    none = api.c.post("/api/learn/session", json={"mode": "review", "lang": "en"})
    assert none.status_code == 400 and "Chưa có gì để ôn" in none.json()["message"]
    pub, s = start(api, mode="practice", lang="en", refs=["p1", "p2", "p3"], kinds=["meaning_pick"])
    answer(api, pub["id"], s["exercises"][0], wrong_answer(s["exercises"][0]))
    answer(api, pub["id"], s["exercises"][1])
    answer(api, pub["id"], s["exercises"][2])
    assert api.c.get("/api/learn/review?lang=en").json() == {
        "lang": "en", "count": 1, "by_type": {"phrase": 1, "word": 0, "my": 0}, "items": [{"ref": "p1", "type": "phrase", "text": "Where does it hurt?"}],
    }
    assert api.c.get("/api/learn/overview?lang=en").json()["due"]["count"] == 1
    review, rs = start(api, mode="review", lang="en", seed=1)
    assert review["title_vi"] == "Ôn lại" and review["params"] == {"count": 1, "due_total": 1, "early": False}
    assert [ex["refs"] for ex in rs["exercises"]] == [["p1"]] and not lx.is_production(rs["exercises"][0]["kind"], rs["exercises"][0]["mode"])
    fixed = answer(api, review["id"], rs["exercises"][0])
    assert fixed["items"]["p1"]["box"] == 1 and fixed["items"]["p1"]["due"] == "2026-11-14"
    fin = api.c.post(f"/api/learn/session/{review['id']}/finish").json()
    assert fin["xp_bonus"] == 5 and fin["completed"] is True
    assert api.c.get("/api/learn/stats?lang=en").json()["counters"]["reviews"] == 1
    # Nothing is due any more today: an early review of what was seen, earliest due first.
    early, es = start(api, mode="review", lang="en", seed=1)
    assert early["params"] == {"count": 3, "due_total": 0, "early": True} and es["exercises"][0]["refs"] == ["p1"]
    api.clock.forward(1)
    assert api.c.get("/api/learn/review?lang=en").json()["count"] == 1
    api.clock.forward(2)
    due, ds = start(api, mode="review", lang="en", seed=1, count=3)
    assert due["params"]["early"] is False and {ex["refs"][0] for ex in ds["exercises"]} == {"p1", "p2", "p3"}
    # p2 / p3 sit in box 2: review asks for more than recognition now.
    by_ref = {ex["refs"][0]: ex for ex in ds["exercises"]}
    assert by_ref["p2"]["kind"] in ("order", "fill", "dictation", "listen_text", "speak")


def test_quiz_and_unit_test(api: Any) -> None:  # noqa: F811
    quiz, qs = start(api, mode="quiz", lang="ko", seed=5, count=6)
    assert quiz["title_vi"] == "Kiểm tra nhanh" and quiz["params"] == {"count": 6}
    kinds = [ex["kind"] for ex in qs["exercises"]]
    assert kinds.count("match") == 1 and "card" not in kinds and len(kinds) == 7 and len(set(kinds)) >= 4
    run_all(api, qs)
    fin = api.c.post(f"/api/learn/session/{quiz['id']}/finish").json()
    assert fin["pct"] == 100 and fin["xp_bonus"] == 0 and "lesson" not in fin and _lessons(api, "ko")["l-greet"]["state"] == "open"

    bad = api.c.post("/api/learn/session", json={"mode": "unit_test", "lang": "en", "unit_id": "nope"})
    assert bad.status_code == 400 and "Không có chương" in bad.json()["message"]
    test, ts = start(api, mode="unit_test", lang="en", unit_id="u1", seed=5)
    assert test["title_vi"] == "Kiểm tra chương · Tiếp đón" and {ex["refs"][0][0] for ex in ts["exercises"] if ex["kind"] != "match"} == {"g", "p"}
    run_all(api, ts, wrong={ts["exercises"][0]["id"], ts["exercises"][1]["id"]})
    failed = api.c.post(f"/api/learn/session/{test['id']}/finish").json()
    assert failed["pct"] < 80 and failed["passed"] is False and failed["tested_out"] == [] and failed["unit"]["test_best"] == failed["pct"]
    assert _lessons(api)["l-greet"]["state"] == "open"
    test, ts = start(api, mode="unit_test", lang="en", unit_id="u1", seed=6)
    run_all(api, ts)
    passed = api.c.post(f"/api/learn/session/{test['id']}/finish").json()
    assert passed["passed"] is True and passed["tested_out"] == ["l-greet", "l-pain"] and passed["unit_done"] is True and passed["xp_bonus"] == 20
    rows = _lessons(api)
    assert (rows["l-greet"]["state"], rows["l-greet"]["via"], rows["l-greet"]["stars"]) == ("done", "test", 0) and rows["l-med"]["current"] is True
    unit = api.c.get("/api/learn/path?lang=en").json()["units"][0]
    assert unit["state"] == "done" and unit["test"] == {"best_pct": 100, "passed_day": DAY}


def test_placement_check_proposes_and_applies_a_start(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="placement", lang="en", seed=9)
    assert pub["title_vi"] == "Kiểm tra đầu vào" and len(s["exercises"]) == 6 and not any(ex["kind"] in ("speak", "card", "dictation") for ex in s["exercises"])
    for ex in s["exercises"]:
        res = answer(api, pub["id"], ex, right_answer(ex) if ex["checkpoint"] == 0 else wrong_answer(ex))
        assert res["counted"] is False and res["xp_gained"] == 0 and res["items"] == {}
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["placement"] == {
        "lesson_id": "l-pain", "lesson_index": 1, "lesson_vi": "Đau ở đâu", "unit_id": "u1", "known_lessons": ["l-greet"],
        "checked_lessons": ["l-greet", "l-pain", "l-med"], "skipped": 1, "all_known": False,
        "message_vi": "Có thể bỏ qua 1 bài đầu và bắt đầu từ «Đau ở đâu».",
    }
    assert fin["passed"] is None and fin["stars"] is None and fin["xp_total"] == 0
    prog = api.c.get("/api/learn/progress?lang=en").json()
    assert prog["items"] == {} and prog["xp"] == 0  # a placement check records nothing
    applied = api.c.post("/api/learn/placement", json={"lang": "en", "lesson_id": "l-pain"}).json()
    assert applied["ok"] and applied["path"]["current_lesson"] == "l-pain" and applied["path"]["start_lesson"] == "l-pain"
    rows = _lessons(api)
    assert (rows["l-greet"]["state"], rows["l-greet"]["skipped"], rows["l-pain"]["current"], rows["l-med"]["state"]) == ("open", True, True, "locked")
    assert _lessons(api, "zh")["l-pain"]["state"] == "locked"  # per language
    assert api.c.post("/api/learn/placement", json={"lang": "en", "lesson_id": "nope"}).status_code == 400
    assert api.c.post("/api/learn/placement", json={"lesson_id": "l-pain"}).status_code == 400
    cleared = api.c.post("/api/learn/placement", json={"lang": "en", "lesson_id": None}).json()
    assert cleared["path"]["current_lesson"] == "l-greet" and cleared["path"]["start_lesson"] is None


def test_vocabulary_topic_session(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="vocab", lang="en", topic_id="body", seed=3)
    assert pub["title_vi"] == "Từ vựng · Cơ thể" and pub["params"] == {"topic_id": "body", "count": 4}
    kinds = [ex["kind"] for ex in s["exercises"]]
    assert kinds.count("card") == 4 and kinds.count("match") == 1 and all(r.startswith("w:") for ex in s["exercises"] for r in ex["refs"])
    card = next(ex for ex in pub["exercises"] if ex["kind"] == "card")
    assert {k: card[k] for k in ("ref", "text", "meaning", "audio")} == {"ref": "w:head", "text": "headache", "meaning": "đau đầu", "audio": True}
    match = next(ex for ex in pub["exercises"] if ex["kind"] == "match")
    part = api.c.post(f"/api/learn/session/{pub['id']}/speak", json={"exercise_id": match["id"], "part": "l0", "slow": True}).json()
    assert part["ok"] and part["slow"] is True
    assert api.c.post(f"/api/learn/session/{pub['id']}/speak", json={"exercise_id": match["id"], "part": "l9"}).status_code == 400
    run_all(api, s)
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["completed"] and fin["xp_bonus"] == 5
    view = api.c.get("/api/learn/vocab?lang=en").json()
    assert view["totals"]["seen"] == 4 and view["totals"]["learned"] == 4 and view["topics"][0]["mastery"] == 60 and view["topics"][1]["seen"] == 0
    assert api.c.get("/api/learn/overview?lang=en").json()["words"]["seen"] == 4
    assert api.c.get("/api/learn/progress?lang=en").json()["items"] == {}  # the v1 view lists phrases only
    stats = api.c.get("/api/learn/stats?lang=en").json()
    assert [(t["id"], t["seen"]) for t in stats["mastery"]["topics"]] == [("body", 4), ("medicine", 0)]
    again, s2 = start(api, mode="vocab", lang="en", topic_id="body", seed=3, count=3)
    assert not any(ex["kind"] == "card" for ex in s2["exercises"]) and again["params"]["count"] == 3
    for body, msg in (({"topic_id": "nope"}, "Không có chủ đề"), ({"topic_id": "body", "count": "many"}, "count")):
        res = api.c.post("/api/learn/session", json={"mode": "vocab", "lang": "en", **body})
        assert res.status_code == 400 and msg in res.json()["message"]


def test_dialogue_role_play(api: Any) -> None:  # noqa: F811
    for body, msg in (({"dialogue_id": "nope", "role": "staff"}, "Không có hội thoại"), ({"dialogue_id": "d-visit", "role": "doctor"}, "Chọn vai"),
                      ({"dialogue_id": "d-visit", "role": "staff", "reveal": "x"}, "reveal")):
        res = api.c.post("/api/learn/session", json={"mode": "roleplay", "lang": "en", **body})
        assert res.status_code == 400 and msg in res.json()["message"]
    pub, s = start(api, mode="roleplay", lang="en", dialogue_id="d-visit", role="patient", reveal="meaning")
    assert pub["title_vi"] == "Đóng vai · Khám đau đầu" and pub["params"] == {"dialogue_id": "d-visit", "role": "patient", "reveal": "meaning"}
    assert [(ex["kind"], ex["speaker"], ex["turn"]) for ex in pub["exercises"]] == [
        ("line", "staff", 0), ("speak", "patient", 1), ("line", "staff", 2), ("speak", "patient", 3), ("line", "staff", 4)]
    line, mine = pub["exercises"][0], pub["exercises"][1]
    assert line["text"] == "Where does it hurt?" and line["meaning"] == "Anh chị đau ở đâu?" and line["autoplay"] is True and line["audio"] is True
    assert mine["text"] is None and mine["reveal"] == "meaning" and mine["prompt"] == {"text": "Tôi bị đau đầu.", "lang": "vi"}
    # The app speaks the other role's turn through the speak path.
    assert api.c.post(f"/api/learn/session/{pub['id']}/speak", json={"exercise_id": "e1"}).json()["ok"] is True
    results = run_all(api, s)
    assert [r["verdict"] for r in results] == ["seen", "correct", "seen", "correct", "seen"]
    assert results[1]["solution"]["text"] == "I have a headache." and results[1]["items"]["p2"]["stars"] == 3
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["dialogue"] == {"id": "d-visit", "role": "patient", "best": 100, "runs": 1, "day": DAY}
    assert fin["xp_bonus"] == 10 and "roleplay_1" in _ids(fin["new_achievements"]) and fin["graded"] == 2
    best = api.c.get("/api/learn/dialogues?lang=en").json()["dialogues"][0]["best"]
    assert best == {"staff": None, "patient": {"best_pct": 100, "runs": 1, "day": DAY}}
    # Without a microphone the learner picks what to say instead.
    quiet, qs = start(api, mode="roleplay", lang="en", dialogue_id="d-visit", role="staff", skip=["speak"])
    assert [ex["kind"] for ex in qs["exercises"]] == ["meaning_pick", "line", "meaning_pick", "line", "meaning_pick"]


# ------------------------------------------------------------------ profiles
def test_profiles_api(api: Any) -> None:  # noqa: F811
    _lesson(api, "l-greet")
    first = api.c.get("/api/learn/profiles").json()
    assert first["active"] == "default" and first["max"] == 12 and len(first["profiles"]) == 1 and first["profiles"][0]["languages"] == ["en"]
    open_session, _ = start(api, mode="lesson", lang="en", lesson_id="l-pain")
    made = api.c.post("/api/learn/profiles", json={"name": "Chị Lan", "goal_xp": 50, "color": 3}).json()
    lan = made["profile"]
    assert made["ok"] and made["active"] == lan["id"] and (lan["name"], lan["goal_xp"], lan["color"], lan["xp"], lan["active"]) == ("Chị Lan", 50, 3, 0, True)
    assert _lessons(api)["l-greet"]["state"] == "open" and api.c.get("/api/learn/progress?lang=en").json()["xp"] == 0
    # Sessions of the previous learner are gone with the switch.
    assert api.c.get(f"/api/learn/session/{open_session['id']}").status_code == 404
    dup = api.c.post("/api/learn/profiles", json={"name": "chị lan"})
    assert dup.status_code == 400 and "Đã có hồ sơ" in dup.json()["message"]
    assert api.c.post("/api/learn/profiles", json={"name": " "}).status_code == 400
    renamed = api.c.post(f"/api/learn/profiles/{lan['id']}", json={"name": "Lan (lễ tân)"}).json()
    assert renamed["profile"]["name"] == "Lan (lễ tân)" and [p["name"] for p in renamed["profiles"]] == ["Mặc định", "Lan (lễ tân)"]
    assert api.c.post(f"/api/learn/profiles/{lan['id']}", json={}).status_code == 400
    assert api.c.post("/api/learn/profiles/nobody", json={"name": "x"}).status_code == 400
    goal = api.c.post("/api/learn/goal", json={"goal_xp": 150}).json()
    assert goal == {"ok": True, "goal_xp": 150, "today": {"xp": 0, "goal_xp": 150, "streak": 0, "total_xp": 0}}
    assert api.c.post("/api/learn/goal", json={"goal_xp": 3}).status_code == 400
    back = api.c.post("/api/learn/profiles/default/activate").json()
    assert back["active"] == "default" and _lessons(api)["l-greet"]["state"] == "done" and api.c.get("/api/learn/overview?lang=en").json()["today"]["goal_xp"] == 100
    quiet = api.c.post("/api/learn/profiles", json={"name": "Anh Tư", "activate": False}).json()
    assert quiet["active"] == "default" and len(quiet["profiles"]) == 3

    exported = api.c.get("/api/learn/profiles/default/export")
    assert exported.status_code == 200 and "attachment" in exported.headers["content-disposition"] and exported.headers["cache-control"] == "no-store"
    data = exported.json()
    assert data["format"] == "medivoice-learn-profile" and data["profile"]["name"] == "Mặc định" and data["profile"]["lessons"]["en:l-greet"]["done"] == DAY
    imported = api.c.post("/api/learn/profiles/import", json={"data": data, "name": "Bản sao", "activate": True}).json()
    assert imported["profile"]["name"] == "Bản sao" and imported["active"] == imported["profile"]["id"] and _lessons(api)["l-greet"]["stars"] == 3
    assert api.c.post("/api/learn/profiles/import", json=data).json()["profile"]["name"] == "Mặc định (2)"  # the file itself as the body
    assert api.c.post("/api/learn/profiles/import", json={"data": {"hello": 1}}).status_code == 400
    assert api.c.get("/api/learn/profiles/nobody/export").status_code == 400

    refused = api.c.post(f"/api/learn/profiles/{lan['id']}/delete", json={})
    assert refused.status_code == 400 and "xác nhận" in refused.json()["message"]
    assert api.c.post(f"/api/learn/profiles/{lan['id']}/delete", json={"confirm": "true"}).status_code == 400
    gone = api.c.post(f"/api/learn/profiles/{lan['id']}/delete", json={"confirm": True}).json()
    assert gone["ok"] and lan["id"] not in _ids(gone["profiles"]) and gone["active"] == imported["profile"]["id"]
    active = api.c.post(f"/api/learn/profiles/{imported['profile']['id']}/delete", json={"confirm": True}).json()
    assert active["active"] == "default"

    reset = api.c.post("/api/learn/progress/reset").json()
    assert reset["ok"] and reset["profile"]["name"] == "Mặc định" and reset["profile"]["xp"] == 0 and len(api.c.get("/api/learn/profiles").json()["profiles"]) == 3
    assert _lessons(api)["l-greet"]["state"] == "open"


# ------------------------------------------------------------------ own phrases
def test_my_phrases_from_interpreter_turns(api: Any) -> None:  # noqa: F811
    assert api.c.get("/api/learn/my").json() == {"cards": [], "count": 0, "by_lang": {"en": 0, "zh": 0, "ko": 0, "vi": 0}}
    assert api.c.get("/api/learn/my/candidates").json() == {"turns": []}
    add_turn(api, 1, "vi", "en", "Chị có đang dùng thuốc gì không?", "Are you taking any medicine?")
    add_turn(api, 2, "en", "vi", "I take metformin twice a day.", "Tôi uống metformin hai lần một ngày.", codes=("number_mismatch",))
    add_turn(api, 3, "vi", "en", "Tiêm hai mươi đơn vị insulin.", "Inject twenty units of insulin.", safe=False, codes=("quantity_binding_mismatch",))
    add_turn(api, 4, "vi", "ko", "Chị có bị sốt không?", "열이 나세요?")
    add_turn(api, 5, "vi", "en", "dài " * 100, "long " * 100)
    turns = api.c.get("/api/learn/my/candidates").json()["turns"]
    assert [t["request_id"] for t in turns] == [5, 4, 2, 1]  # newest first; the blocked turn is never offered
    assert turns[2]["advisory"] is True and turns[2]["reasons"] and turns[3]["saved"] is False and turns[0]["too_long"] is True
    history_before = api.c.get("/api/history").json()

    saved = api.c.post("/api/learn/my", json={"request_id": 1}).json()
    card = saved["card"]
    assert saved["ok"] and saved["duplicate"] is False and card["texts"] == {"vi": "Chị có đang dùng thuốc gì không?", "en": "Are you taking any medicine?"}
    assert card["langs"] == ["en", "vi"] and card["ref"] == f"my:{card['id']}" and card["advisory"] is False and card["state"] == {}
    assert (card["source_lang"], card["target_lang"], card["created"]) == ("vi", "en", DAY)
    assert api.c.post("/api/learn/my", json={"request_id": 1}).json()["duplicate"] is True
    flagged = api.c.post("/api/learn/my", json={"request_id": 2}).json()["card"]
    assert flagged["advisory"] is True and flagged["reasons"]
    korean = api.c.post("/api/learn/my", json={"request_id": 4}).json()["card"]
    assert korean["langs"] == ["ko", "vi"]
    for rid, msg in ((3, "chặn"), (5, "quá dài"), (99, "Không tìm thấy"), ("abc", "request_id"), (None, "request_id"), (True, "request_id")):
        res = api.c.post("/api/learn/my", json={"request_id": rid})
        assert res.status_code == 400 and msg in res.json()["message"], rid
    listing = api.c.get("/api/learn/my").json()
    assert listing["count"] == 3 and listing["by_lang"] == {"en": 2, "zh": 0, "ko": 1, "vi": 3} and listing["cards"][0]["id"] == korean["id"]
    assert [t["saved"] for t in api.c.get("/api/learn/my/candidates").json()["turns"]] == [False, True, True, True]
    assert api.c.get("/api/history").json() == history_before  # the Translate screen's turns are untouched

    # Practise them like any other item; a two-language card works in both directions.
    pub, s = start(api, mode="my", lang="en", seed=2)
    assert pub["title_vi"] == "Câu của tôi" and pub["params"] == {"count": 2} and {r for ex in s["exercises"] for r in ex["refs"]} == {card["ref"], flagged["ref"]}
    assert sum(ex["kind"] == "card" for ex in s["exercises"]) == 2
    choice = next(ex for ex in pub["exercises"] if ex.get("choices"))
    assert len(choice["choices"]) == 4  # distractors come from the phrasebook as well
    run_all(api, s)
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["completed"] and fin["pct"] == 100 and fin["xp_bonus"] == 5
    state = {c["id"]: c["state"] for c in api.c.get("/api/learn/my").json()["cards"]}
    assert state[card["id"]]["en"]["box"] == 2 and state[korean["id"]] == {}
    ko, ks = start(api, mode="my", lang="ko")
    assert {r for ex in ks["exercises"] for r in ex["refs"]} == {korean["ref"]} and ks["exercises"][0]["public"]["meaning_lang"] == "vi"
    vi, vs = start(api, mode="my", lang="vi", meaning_lang="ko")
    assert len({r for ex in vs["exercises"] for r in ex["refs"]}) == 3
    assert {ex["public"]["meaning_lang"] for ex in vs["exercises"] if ex["refs"] == [card["ref"]]} == {"en"}  # the card's other language
    none = api.c.post("/api/learn/session", json={"mode": "my", "lang": "zh"})
    assert none.status_code == 400 and "chưa có câu nào" in none.json()["message"]
    spoken = api.c.post("/api/learn/speak", json={"lang": "en", "card_id": card["id"]}).json()
    assert spoken["ok"] is True
    assert api.c.post("/api/learn/speak", json={"lang": "zh", "card_id": card["id"]}).status_code == 400

    # Own phrases come back in the review queue and in the overview; deleting forgets them.
    api.clock.forward(3)
    assert api.c.get("/api/learn/review?lang=en").json()["by_type"] == {"phrase": 0, "word": 0, "my": 2}
    assert api.c.get("/api/learn/overview?lang=en").json()["my"] == {"total": 2, "due": 2}
    removed = api.c.delete(f"/api/learn/my/{card['id']}").json()
    assert removed["ok"] and removed["count"] == 2 and api.c.delete(f"/api/learn/my/{card['id']}").status_code == 400
    assert api.c.get("/api/learn/review?lang=en").json()["by_type"]["my"] == 1
    # Another learner has their own deck.
    api.c.post("/api/learn/profiles", json={"name": "Khác"})
    assert api.c.get("/api/learn/my").json()["count"] == 0


def test_my_phrases_read_real_turns_of_the_fake_interpreter(api: Any) -> None:  # noqa: F811
    assert api.c.post("/api/fake/seed", json={"turns": 2}).json()["turns"] == 2
    turns = api.c.get("/api/learn/my/candidates").json()["turns"]
    assert len(turns) == 2 and {turns[0]["source_lang"], turns[0]["target_lang"]} == {"vi", "en"} and turns[0]["translated_text"]
    saved = api.c.post("/api/learn/my", json={"request_id": turns[0]["request_id"]}).json()
    assert saved["ok"] and set(saved["card"]["texts"]) == {"vi", "en"}
    snap = api.c.get("/api/state").json()
    assert snap["history_count"] == 2 and snap["outcome"]["request_id"] == turns[0]["request_id"]


# ------------------------------------------------------------------ robustness
def test_bad_input_gets_a_vietnamese_message(api: Any) -> None:  # noqa: F811
    cases = [
        ({"mode": "lesson"}, "không có trong phần học"),
        ({"mode": "nope", "lang": "en"}, "Chế độ học không hợp lệ"),
        ({"mode": "lesson", "lang": "en"}, "Không có bài"),
        ({"mode": "lesson", "lang": "en", "lesson_id": "l-greet", "size": "huge"}, "size"),
        ({"mode": "lesson", "lang": "en", "lesson_id": "l-greet", "seed": "x"}, "seed"),
        ({"mode": "lesson", "lang": "en", "lesson_id": "l-greet", "skip": ["sleep"]}, "skip"),
        ({"mode": "lesson", "lang": "vi", "lesson_id": "l-greet", "meaning_lang": "vi"}, "meaning_lang"),
        ({"mode": "practice", "lang": "en"}, "refs"),
        ({"mode": "practice", "lang": "en", "refs": ["nope"]}, "Không có mục"),
        ({"mode": "practice", "lang": "en", "refs": ["p1"], "kinds": ["juggle"]}, "kinds"),
        ({"mode": "practice", "lang": "en", "refs": ["p1"] * 31}, "refs"),
        ({"mode": "quiz", "lang": "en", "count": True}, "count"),
    ]
    for body, msg in cases:
        res = api.c.post("/api/learn/session", json=body)
        assert res.status_code == 400 and res.json()["ok"] is False and msg in res.json()["message"], body
    raw = api.c.post("/api/learn/session", content=b"{ nope", headers={"Content-Type": "application/json"})
    assert raw.status_code == 400 and raw.json() == {"ok": False, "message": "JSON không hợp lệ.", "reason": "bad_json"}
    assert api.c.post("/api/learn/session", content=b"[1]").json()["message"] == "Cần một đối tượng JSON."
    big = api.c.post("/api/learn/session", content=b'{"x": "' + b"a" * 70_000 + b'"}')
    assert big.status_code == 413 and big.json()["reason"] == "too_large"

    gone = api.c.get("/api/learn/session/deadbeef")
    assert gone.status_code == 404 and gone.json()["reason"] == "session_gone" and "bắt đầu lại" in gone.json()["message"]
    for method, url in (("post", "answer"), ("post", "speak"), ("post", "finish")):
        assert getattr(api.c, method)(f"/api/learn/session/deadbeef/{url}", json={}).status_code == 404
    assert api.c.delete("/api/learn/session/deadbeef").json() == {"ok": True, "dropped": False}

    pub, s = start(api, mode="practice", lang="en", refs=["p4"], kinds=["meaning_pick", "order", "dictation", "fill_type"])
    pick, order, dictation, _fill = s["exercises"]
    sid = pub["id"]
    bad_answers = [
        ({"exercise_id": "e99", "answer": {}}, "Không có bài tập này"),
        ({"answer": {}}, "Không có bài tập này"),
        ({"exercise_id": pick["id"], "answer": "c1"}, "đối tượng JSON"),
        ({"exercise_id": pick["id"], "answer": {"choice": "c9"}}, "Lựa chọn không hợp lệ"),
        ({"exercise_id": pick["id"], "answer": {}}, "Lựa chọn không hợp lệ"),
        ({"exercise_id": order["id"], "answer": {"order": ["t0"]}}, "Thứ tự không hợp lệ"),
        ({"exercise_id": dictation["id"], "answer": {"text": "x" * 401}}, "quá dài"),
        ({"exercise_id": dictation["id"], "answer": {"text": ["a"]}}, "phải là chữ"),
    ]
    for body, msg in bad_answers:
        res = api.c.post(f"/api/learn/session/{sid}/answer", json=body)
        assert res.status_code == 400 and msg in res.json()["message"], body
    assert all(ex["state"]["tries"] == 0 for ex in s["exercises"])  # a rejected answer is not a try
    no_sound = api.c.post(f"/api/learn/session/{sid}/speak", json={"exercise_id": pick["id"]})
    assert no_sound.status_code == 400 and "không có âm thanh" in no_sound.json()["message"]  # it would give the answer away
    answer(api, sid, pick)
    assert api.c.post(f"/api/learn/session/{sid}/speak", json={"exercise_id": pick["id"]}).json()["ok"] is True  # after answering: the solution
    assert api.c.delete(f"/api/learn/session/{sid}").json() == {"ok": True, "dropped": True}
    assert api.c.post("/api/learn/lesson/done", json={"lang": "en", "lesson_id": "nope"}).status_code == 400
    assert api.c.get("/api/learn/stats?lang=en&days=100000").json()["history"].__len__() == 366
    assert len(api.c.get("/api/learn/history?days=7").json()["days"]) == 7
    for url in ("/api/learn/history?days=week", "/api/learn/stats?lang=en&days=x"):
        res = api.c.get(url)
        assert res.status_code == 400 and res.json() == {"ok": False, "message": "days phải là một số nguyên (số ngày, 1-366).", "reason": "bad_number"}
    assert api.c.post("/api/learn/quiz/answer", json={"lang": "en", "phrase_id": "nope", "correct": True}).status_code == 400


def test_a_session_belongs_to_the_profile_that_started_it(api: Any) -> None:  # noqa: F811
    pub, s = start(api, mode="practice", lang="en", refs=["p1"], kinds=["meaning_pick"])
    api.learn.progress.create_profile("Khác")  # switched behind the session's back
    res = api.c.post(f"/api/learn/session/{pub['id']}/answer", json={"exercise_id": "e1", "answer": right_answer(s["exercises"][0])})
    assert res.status_code == 400 and "hồ sơ người học khác" in res.json()["message"]
    assert api.c.post(f"/api/learn/session/{pub['id']}/finish").status_code == 400


def test_old_sessions_are_dropped_and_missing_content_is_reported(api: Any, tmp_path: Path) -> None:  # noqa: F811
    from src.web.learn_content import Content
    from src.web.learn_sessions import MAX_SESSIONS

    first, _ = start(api, mode="practice", lang="en", refs=["p1"])
    for _ in range(MAX_SESSIONS):
        start(api, mode="practice", lang="en", refs=["p1"])
    assert api.c.get(f"/api/learn/session/{first['id']}").status_code == 404
    api.learn.content = Content(tmp_path / "nowhere" / "phrasebook.json")
    for url in ("/api/learn/phrasebook", "/api/learn/overview?lang=en", "/api/learn/path?lang=en"):
        res = api.c.get(url)
        assert res.status_code == 404 and res.json() == {"ok": False, "message": "Chưa có sổ tay câu (data/phrasebook/phrasebook.json).", "reason": "no_phrasebook"}
    assert api.c.get("/api/learn/status").status_code == 200 and api.c.get("/api/learn/profiles").status_code == 200


def test_content_reload_endpoint(api: Any) -> None:  # noqa: F811
    before = api.c.get("/api/learn/overview?lang=en").json()["content"]["version"]
    book = phrasebook()
    book["phrases"][0]["en"] = "Hello there."
    api.book_path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    res = api.c.post("/api/learn/reload").json()
    assert res["ok"] and res["phrases"] == 14 and res["lessons"] == 3 and res["dialogues"] == 1 and res["warnings"] == []
    assert res["version"] != before or api.c.get("/api/learn/phrasebook").json()["phrases"][0]["en"] == "Hello there."
    assert api.c.get("/api/learn/phrasebook").json()["phrases"][0]["en"] == "Hello there."
    (api.book_path.parent / "dialogues.json").write_text("{ broken", encoding="utf-8")
    broken = api.c.post("/api/learn/reload").json()
    assert broken["ok"] and broken["dialogues"] == 1 and any("dialogues.json" in w for w in broken["warnings"])  # last good version kept


def test_practice_never_reaches_the_benchmark_logs(api: Any) -> None:  # noqa: F811
    api.c.post("/api/learn/practice", json={"lang": "en", "phrase_id": "m3"})
    api.c.post("/api/learn/practice", json={"lang": "en", "text": "my secret symptom"})
    _lesson(api, "l-med")
    add_turn(api, 1, "vi", "en", "Câu riêng của tôi.", "My own sentence.")
    card = api.c.post("/api/learn/my", json={"request_id": 1}).json()["card"]
    api.c.post("/api/learn/practice", json={"lang": "en", "card_id": card["id"]})
    logs = api.root / "logs"
    texts = [p.read_text(encoding="utf-8", errors="ignore") for p in logs.rglob("*") if p.is_file()] if logs.exists() else []
    assert not (logs / "benchmark").exists() or not list((logs / "benchmark").rglob("*.jsonl"))
    assert not any("penicillin" in t or "secret symptom" in t or "My own sentence" in t for t in texts)


def test_concurrent_answers_keep_the_progress_file_consistent(api: Any) -> None:  # noqa: F811
    sessions = [start(api, mode="practice", lang="en", refs=["p1", "p2", "p3", "p4"], kinds=["meaning_pick", "order"])[1] for _ in range(6)]
    errors: list[BaseException] = []

    def work(session: dict[str, Any]) -> None:
        try:
            for ex in session["exercises"]:
                api.learn.sessions.answer(session["id"], ex["id"], right_answer(ex))
                api.learn.sessions.answer(session["id"], ex["id"], right_answer(ex))  # a double submit
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in sessions]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    n = sum(len(s["exercises"]) for s in sessions)
    data = json.loads((api.root / "data" / "learn_progress" / "fake_progress.json").read_text(encoding="utf-8"))
    profile = data["profiles"]["default"]
    assert sum(it["attempts"] for it in profile["items"].values()) == n == profile["days"][DAY]["n"]  # each exercise counted once
    assert all(ex["state"]["tries"] == 2 for s in sessions for ex in s["exercises"])


# ------------------------------------------------------------------ fake mode
def test_fake_seed_fills_two_weeks_of_progress(api: Any) -> None:  # noqa: F811
    api.clock.day = api.clock.day.replace(day=28)
    res = api.c.post("/api/learn/fake/seed", json={"days": 14}).json()
    assert res["ok"] and res["profiles"] == 2 and res["profile"]["name"] == "Bác sĩ Minh" and res["my"] == 3 and res["achievements"] >= 5
    o = api.c.get("/api/learn/overview?lang=en").json()
    assert o["profile"]["streak"] >= 5 and o["level"]["level"] >= 3 and o["new_learner"] is False and o["path"]["lessons_done"] >= 2 and o["my"]["total"] == 2
    history = api.c.get("/api/learn/stats?lang=en&days=30").json()
    assert sum(1 for d in history["history"] if d["xp"]) >= 8 and history["history"][-1]["xp"] > 0 and history["missed"]
    assert all(history["skills"][s]["answers"] > 0 for s in ("listen", "speak", "read", "write"))
    assert {p["name"] for p in api.c.get("/api/learn/profiles").json()["profiles"]} == {"Bác sĩ Minh", "Chị Lan (lễ tân)"}
    unlocked = {a["id"] for a in api.c.get("/api/learn/achievements").json()["achievements"] if a["unlocked"]}
    assert {"first_lesson", "streak_3", "lang_en", "lang_zh", "lang_ko", "polyglot", "roleplay_1"} <= unlocked
    assert api.c.post("/api/learn/fake/seed", json={}).json()["profiles"] == 2  # running it again starts over
    assert api.c.post("/api/learn/fake/seed", json={"days": "x"}).status_code == 400
    api.learn.fake = False
    with pytest.raises(ValueError, match="giả lập"):
        seed_demo(api.learn)
    api.learn.fake = True
    api.backend.fake = False
    assert api.c.post("/api/learn/fake/seed", json={}).status_code == 404
    api.backend.fake = True


# ------------------------------------------------------------------ the non-fake code paths, with stubs
class _StubClient:
    """Stands in for the pipeline client where the adapter is NOT in fake mode: no model is loaded,
    but the adapter runs the same branches it runs with real engines."""

    def __init__(self) -> None:
        self.model_states = {"asr": "READY", "tts": "READY"}
        self.language_pair = ("vi", "en")
        self.is_busy = False
        self.last_tts_stats: Any = None
        self.heard = ""
        self.response: dict[str, Any] | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def supported_pairs(self) -> list[str]:
        return ["vi-en", "vi-zh"]

    def speak_text(self, text: str, lang: str) -> float:
        from types import SimpleNamespace

        self.last_tts_stats = SimpleNamespace(audio_seconds=2.0, first_audio_ms=120.0)
        return 120.0

    def transcribe_audio(self, audio: Any, lang: str, **kw: Any) -> dict[str, Any]:
        self.calls.append((lang, kw))
        return self.response or {"ok": True, "text": self.heard, "asr_ms": 80.0}

    def _ensure_tts_engine(self) -> Any:
        import numpy as np
        from types import SimpleNamespace

        tone = (0.2 * np.sin(2 * np.pi * 200 * np.arange(22050) / 22050)).astype(np.float32)
        return SimpleNamespace(is_ready=True, synthesize=lambda text, language: SimpleNamespace(audio=tone, sample_rate=22050))


def test_real_mode_branches_with_a_stub_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import SimpleNamespace

    import numpy as np

    from src.web.learn_adapter import FIRST_LOAD_TIMEOUT_S, ActivityGuard, Busy, LearnAdapter
    from test_learn_fixtures import Clock, write_content

    client = _StubClient()
    state = SimpleNamespace(stage="IDLE", continuous_active=False, tts_degraded_reason="")
    controller = SimpleNamespace(client=client, state=state, project_root=tmp_path, worker_lock=threading.RLock(), recorder=None)
    learn = LearnAdapter(controller, ActivityGuard(controller), fake=False, phrasebook_path=write_content(tmp_path / "content"), today=Clock())
    played: list[tuple[int, int]] = []
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(play=lambda audio, rate: played.append((len(audio), rate)), wait=lambda: None))
    assert learn.progress.path == tmp_path / "data" / "learn_progress" / "progress.json"
    status = learn.lang_status()
    assert status["zh"] == {"speak": True, "listen": True, "loaded": False, "note": ""} and status["ko"]["listen"] is False

    said = learn.speak("Tôi bị đau đầu.", "vi")
    assert said == {"ok": True, "first_audio_ms": 120.0, "slow": False, "seconds": 2.0}  # the sample's length is the pace reference
    slow = learn.speak("Tôi bị đau bụng.", "vi", slow=True)
    assert slow["ok"] and slow["slow"] is True and slow["seconds"] == 1.0  # the normal-speed length of what was stretched
    assert played and played[-1][1] == 22050 and abs(played[-1][0] - 22050 / 0.75) < 600  # 75 % speed
    assert learn.speak("안녕하세요.", "ko") == {"ok": False, "message": "Giọng đọc KO đang chuẩn bị."}

    audio = (0.2 * np.sin(2 * np.pi * 180 * np.arange(16000 * 3) / 16000)).astype(np.float32)
    client.heard = "tôi bị đau đầu"
    res = learn.practice_audio(audio, "vi", phrase_id="p2")
    assert res["ok"] and res["score"] == 100 and res["simulated"] is False and res["xp_gained"] == 20
    assert res["pace"] == {"attempt_s": 3.0, "reference_s": 2.0, "ratio": 1.5, "label": "slower", "hint": res["pace"]["hint"], "simulated": False}
    assert res["attempt"]["available"] and res["attempt"]["seconds"] == 3.0 and res["attempt"]["simulated"] is False
    assert learn.play_attempt() == {"ok": True, "seconds": 3.0} and played[-1] == (48000, 16000)  # the kept recording, 16 kHz
    assert client.calls[-1] == ("vi", {})

    client.heard = "我是一生"
    zh = learn.practice_audio(audio, "zh", phrase_id="g4")
    assert zh["score"] == 100 and client.calls[-1] == ("zh", {"pair": ("vi", "zh"), "timeout": FIRST_LOAD_TIMEOUT_S})
    learn.practice_audio(audio, "zh", phrase_id="g4")
    assert client.calls[-1] == ("zh", {"pair": ("vi", "zh")}) and learn.lang_status()["zh"]["loaded"] is True  # warm now

    client.response = {"ok": False, "text": "", "error_code": "audio_too_quiet"}
    assert learn.practice_audio(audio, "vi", phrase_id="p2")["reason"] == "no_speech"
    client.response = {"ok": False, "text": "", "error_code": "worker_timeout", "error_message": "Quá thời gian chờ."}
    assert learn.practice_audio(audio, "vi", phrase_id="p2") == {"ok": False, "reason": "asr_error", "message": "Quá thời gian chờ."}
    assert learn.practice("ko", phrase_id="g1")["reason"] == "not_ready"
    assert learn.progress.items("vi")["p2"]["attempts"] == 1  # failures recorded nothing

    state.stage = "TRANSLATING_MT"
    for call in (lambda: learn.speak("Xin chào.", "vi"), lambda: learn.practice_audio(audio, "vi", phrase_id="p2"), learn.play_attempt):
        with pytest.raises(Busy, match="đang phiên dịch"):
            call()
    state.stage = "IDLE"
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(play=lambda *_a: (_ for _ in ()).throw(RuntimeError("no device")), wait=lambda: None))
    assert learn.play_attempt() == {"ok": False, "reason": "audio_error", "message": "Không phát lại được: RuntimeError."}
    assert not [p for p in tmp_path.rglob("*") if p.suffix.lower() in (".wav", ".npy", ".flac", ".ogg", ".mp3")]


# ------------------------------------------------------------------ curriculum shapes
def _rewrite(api: Any, name: str, data: dict[str, Any]) -> None:  # noqa: F811
    (api.book_path.parent / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert api.c.post("/api/learn/reload").json()["ok"] is True


def test_a_phrase_in_two_lessons_counts_for_each_lesson_separately(api: Any) -> None:  # noqa: F811
    book = phrasebook()
    book["lessons"][1]["phrases"].append("g6")  # "Please speak slowly." is taught in l-greet and again in l-pain
    _rewrite(api, "phrasebook.json", book)
    assert api.c.get("/api/learn/overview?lang=en").json()["phrases"]["total"] == 14  # counted once
    first = _lesson(api, "l-greet")
    assert first["passed"] and first["unit_done"] is False
    rows = _lessons(api)
    assert (rows["l-greet"]["state"], rows["l-greet"]["seen"], rows["l-greet"]["mastery"]) == ("done", 6, 60)
    # The second lesson is not done because one of its phrases was learned elsewhere ...
    assert (rows["l-pain"]["state"], rows["l-pain"]["current"], rows["l-pain"]["count"], rows["l-pain"]["seen"], rows["l-pain"]["stars"]) == ("open", True, 5, 1, 0)
    assert rows["l-pain"]["mastery"] == 12  # ... but that phrase's strength shows in its mastery (60 / 5)
    pub, s = start(api, mode="lesson", lang="en", lesson_id="l-pain", seed=1)
    cards = [ex["ref"] for ex in pub["exercises"] if ex["kind"] == "card"]
    assert cards == ["p1", "p2", "p3", "p4"] and any(ex["refs"] == ["g6"] for ex in s["exercises"])  # no card for the known phrase
    run_all(api, s)
    second = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert second["passed"] and second["unit_done"] is True and second["lesson"]["id"] == "l-pain"
    rows = _lessons(api)
    assert rows["l-pain"]["state"] == "done" and rows["l-pain"]["seen"] == 5 and rows["l-greet"]["runs"] == 1 and rows["l-pain"]["runs"] == 1
    stats = api.c.get("/api/learn/stats?lang=en").json()
    assert [(c["id"], c["total"], c["seen"]) for c in stats["mastery"]["categories"]] == [("greetings", 6, 6), ("pain", 4, 4), ("medicine", 4, 0)]
    # The v1 completion rule is per lesson as well.
    v1 = api.c.post("/api/learn/lesson/done", json={"lang": "ko", "lesson_id": "l-pain"}).json()
    assert v1["ok"] is False and v1["missing"] == ["p1", "p2", "p3", "p4", "g6"]
    test, ts = start(api, mode="unit_test", lang="ko", unit_id="u1", seed=3)
    singles = [ex["refs"][0] for ex in ts["exercises"] if ex["kind"] != "match"]
    assert len(singles) == len(set(singles))  # a shared phrase is asked once


def test_role_play_of_a_dialogue_the_patient_opens(api: Any) -> None:  # noqa: F811
    _rewrite(api, "dialogues.json", {"dialogues": [{
        "id": "d-help", "vi": "Người bệnh hỏi trước", "en": "The patient asks first", "level": 2,
        "turns": [{"speaker": "patient", "phrase_id": "p2"}, {"speaker": "staff", "phrase_id": "p1"},
                  {"speaker": "patient", "phrase_id": "p3"}, {"speaker": "staff", "phrase_id": "m1"}],
    }]})
    view = api.c.get("/api/learn/dialogues?lang=en").json()["dialogues"][0]
    assert view["turns"][0]["speaker"] == "patient" and view["roles"] == {"staff": 2, "patient": 2} and view["level"] == 2
    pub, s = start(api, mode="roleplay", lang="en", dialogue_id="d-help", role="patient")
    assert [(ex["kind"], ex["speaker"]) for ex in pub["exercises"]] == [("speak", "patient"), ("line", "staff"), ("speak", "patient"), ("line", "staff")]
    assert pub["exercises"][0]["text"] == "I have a headache."  # the learner speaks first
    results = run_all(api, s)
    assert [r["verdict"] for r in results] == ["correct", "seen", "correct", "seen"]
    fin = api.c.post(f"/api/learn/session/{pub['id']}/finish").json()
    assert fin["completed"] and fin["dialogue"]["best"] == 100 and fin["dialogue"]["role"] == "patient"
    other, _ = start(api, mode="roleplay", lang="en", dialogue_id="d-help", role="staff")
    assert [(ex["kind"], ex["speaker"]) for ex in other["exercises"]] == [("line", "patient"), ("speak", "staff"), ("line", "patient"), ("speak", "staff")]
    assert api.c.post(f"/api/learn/session/{other['id']}/speak", json={"exercise_id": "e1"}).json()["ok"] is True  # the app opens


def test_vocabulary_homonyms_and_example_sentences(api: Any) -> None:  # noqa: F811
    from test_learn_fixtures import vocab

    view = api.c.get("/api/learn/vocab?lang=en").json()["topics"][0]["words"][0]
    assert view["examples"] == [{"ref": "p2", "text": "I have a headache.", "roman": "", "meaning": "Tôi bị đau đầu."}] and view["homonyms"] == []
    ko = api.c.get("/api/learn/vocab?lang=ko").json()["topics"][0]["words"][0]
    assert ko["phrases"] == ["p2"] and ko["examples"] == []  # linked, but 두통 is not in the Korean line
    data = vocab()
    data["words"] += [
        {"id": "five", "topic": "medicine", "vi": "năm", "en": "five", "zh": "五", "zh_pinyin": "wǔ", "ko": "오", "ko_rr": "o", "phrases": []},
        {"id": "year", "topic": "medicine", "vi": "năm", "en": "year", "zh": "年", "zh_pinyin": "nián", "ko": "년", "ko_rr": "nyeon", "phrases": []},
    ]
    data["homonyms"] = [{"lang": "vi", "text": "năm", "ids": ["five", "year"]}]
    _rewrite(api, "vocab.json", data)
    words = {w["id"]: w for t in api.c.get("/api/learn/vocab?lang=en").json()["topics"] for w in t["words"]}
    assert words["five"]["homonyms"] == ["w:year"] and words["year"]["homonyms"] == ["w:five"]
    pub, s = start(api, mode="practice", lang="en", refs=["w:five"], kinds=["speak", "listen_meaning", "meaning_pick"])
    for ex in pub["exercises"][1:]:
        assert sum(c["text"] in ("năm", "five", "year") for c in ex["choices"]) == 1  # never both as different answers
    api.learn.fake_heard = lambda _e, _l: "year"  # the other meaning of «năm»
    said = answer(api, pub["id"], s["exercises"][0], {})
    assert said["verdict"] == "correct" and said["detail"]["accepted_as"] == "year" and said["solution"]["text"] == "five"
    assert said["solution"]["also"] == [{"ref": "w:year", "text": "year", "roman": ""}] and said["items"]["w:five"]["stars"] == 3
    api.learn.fake_heard = lambda _e, _l: "month"
    assert answer(api, pub["id"], s["exercises"][0], {})["verdict"] == "wrong"
