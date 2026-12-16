"""Learning progress v2: migration from v1, safe writes, profiles, spaced repetition for every
exercise kind, skills, history, achievements, own phrases, export / import, concurrency."""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path

import pytest

from src.web import learn_progress as lp
from src.web.learn_achievements import ACHIEVEMENTS, LEVELS, level_for
from src.web.learn_progress import ProgressStore, sanitize_profile
from test_learn_fixtures import Clock

V1 = {
    "version": 1,
    "xp": 137,
    "days": {"2026-11-10": 37, "2026-11-11": 100},
    "items": {
        "en:greetings-01": {"best": 100, "last": 100, "attempts": 2, "box": 3, "due": "2026-11-18", "stars": 3},
        "en:greetings-02": {"best": 70, "last": 40, "attempts": 3, "box": 0, "due": "2026-11-11", "stars": 2},
        "zh:pain-01": {"best": 90, "last": 90, "attempts": 1, "box": 2, "due": "2026-11-14", "stars": 3},
    },
    "lessons_done": {"en:chao-hoi": "2026-11-11"},
    "quiz": {"en": {"answered": 5, "correct": 4}},
}


def _store(tmp_path: Path, clock: Clock | None = None) -> ProgressStore:
    return ProgressStore(tmp_path / "progress.json", today=clock or Clock())


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.iterdir())


# ------------------------------------------------------------------ migration and safe files
def test_v1_file_becomes_the_default_profile_with_a_one_time_backup(tmp_path: Path) -> None:
    path = tmp_path / "progress.json"
    raw = json.dumps(V1, ensure_ascii=False, indent=1).encode("utf-8")
    path.write_bytes(raw)
    store = ProgressStore(path, today=Clock())
    assert store.migrated_from_v1 is True and store.status()["backup"] == "progress.v1.bak.json"
    assert (tmp_path / "progress.v1.bak.json").read_bytes() == raw  # the v1 file, byte for byte
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["version"] == 2 and on_disk["active"] == "default" and list(on_disk["profiles"]) == ["default"]
    profiles = store.profiles()
    assert [p["name"] for p in profiles["profiles"]] == ["Mặc định"] and profiles["profiles"][0]["xp"] == 137
    s = store.summary("en")
    assert s["xp"] == 137 and s["items"]["greetings-01"] == {"stars": 3, "best": 100, "last": 100, "attempts": 2, "box": 3, "due": "2026-11-18"}
    assert s["lessons_done"] == {"chao-hoi": "2026-11-11"} and s["quiz"] == {"answered": 5, "correct": 4}
    assert s["review"] == ["greetings-02"] and store.summary("zh")["items"]["pain-01"]["stars"] == 3
    assert store.history(4)[1:3] == [
        {"day": "2026-11-11", "xp": 100, "answers": 0, "correct": 0, "goal_met": True, "skills": {k: [0, 0] for k in lp.SKILLS}, "langs": {}},
        {"day": "2026-11-12", "xp": 0, "answers": 0, "correct": 0, "goal_met": False, "skills": {k: [0, 0] for k in lp.SKILLS}, "langs": {}},
    ]
    # What the v1 data already earned is unlocked quietly, not announced as new later.
    unlocked = {a["id"] for a in store.achievements() if a["unlocked"]}
    assert {"first_lesson", "lang_en", "lang_zh"} <= unlocked
    assert store.record_attempt("en", "greetings-02", 90)["new_achievements"] == []
    # The backup is written once: later loads and saves leave it alone.
    (tmp_path / "progress.v1.bak.json").write_bytes(b"kept")
    again = ProgressStore(path, today=Clock())
    again.record_attempt("en", "greetings-02", 90)
    assert again.migrated_from_v1 is False and (tmp_path / "progress.v1.bak.json").read_bytes() == b"kept"
    assert again.summary("en")["items"]["greetings-02"]["attempts"] == 5


def test_v1_migration_survives_odd_values(tmp_path: Path) -> None:
    bad = {
        "version": 1, "xp": "12", "days": {"not-a-day": 5, "2026-11-10": "x", "2026-11-11": 7},
        "items": {"en:a": {"best": 500, "box": 99, "due": "soon", "stars": -3}, "fr:b": {}, "en:": {}, 5: {}, "en:c": "junk"},
        "lessons_done": ["oops"], "quiz": {"en": {"answered": 2, "correct": 9}, "xx": {}},
    }
    (tmp_path / "progress.json").write_text(json.dumps(bad), encoding="utf-8")
    store = _store(tmp_path)
    s = store.summary("en")
    assert s["xp"] == 12 and s["items"] == {"a": {"stars": 0, "best": 100, "last": 0, "attempts": 0, "box": 4, "due": "2026-11-13"}}
    assert s["quiz"] == {"answered": 2, "correct": 2} and s["lessons_done"] == {}
    assert [d["xp"] for d in store.history(3)] == [7, 0, 0]


@pytest.mark.parametrize("content", [b"{ this is not json", b"\xff\xfe\x00garbage", b"[1, 2, 3]", b'{"version": 7, "profiles": {}}', b'{"version": 2, "profiles": {}}'])
def test_unreadable_file_is_set_aside_never_overwritten(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "progress.json"
    path.write_bytes(content)
    store = ProgressStore(path, today=Clock())
    aside = [n for n in _files(tmp_path) if ".corrupt-" in n]
    assert len(aside) == 1 and (tmp_path / aside[0]).read_bytes() == content
    assert store.status()["recovered"]["file"] == aside[0] and store.summary("en")["xp"] == 0
    store.record_attempt("en", "p1", 90)
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2
    assert (tmp_path / aside[0]).read_bytes() == content


def test_a_file_that_cannot_be_moved_is_not_written_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "progress.json"
    path.write_bytes(b"{ broken")
    real_replace = os.replace
    monkeypatch.setattr(lp.os, "replace", lambda *a, **k: (_ for _ in ()).throw(PermissionError("locked")))
    store = ProgressStore(path, today=Clock())
    out = store.record_attempt("en", "p1", 90)  # still works, in memory
    assert out["xp_gained"] > 0 and store.summary("en")["xp"] == out["xp_gained"]
    assert store.status()["saved"] is False and "Không ghi đè" in store.status()["save_error"]
    monkeypatch.setattr(lp.os, "replace", real_replace)
    store.record_attempt("en", "p1", 90)
    assert path.read_bytes() == b"{ broken"  # blocked for the whole run


def test_failed_write_keeps_the_previous_file_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _store(tmp_path)
    store.record_attempt("en", "p1", 95)
    before = (tmp_path / "progress.json").read_bytes()
    real_replace = os.replace

    def full_disk(*_a: object, **_k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(lp.os, "replace", full_disk)
    out = store.record_attempt("en", "p2", 95)
    assert out["xp_gained"] > 0 and store.status()["saved"] is False and "Chưa lưu được" in store.status()["save_error"]
    assert (tmp_path / "progress.json").read_bytes() == before and _files(tmp_path) == ["progress.json"]  # no stray temp file
    monkeypatch.setattr(lp.os, "replace", real_replace)
    store.record_attempt("en", "p3", 95)
    assert store.status()["saved"] is True
    assert set(ProgressStore(tmp_path / "progress.json", today=Clock()).summary("en")["items"]) == {"p1", "p2", "p3"}


def test_backup_failure_does_not_replace_the_v1_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "progress.json"
    raw = json.dumps(V1).encode("utf-8")
    path.write_bytes(raw)
    real_replace = os.replace

    def no_backup(src: object, dst: object) -> None:
        if str(dst).endswith(".v1.bak.json"):
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(lp.os, "replace", no_backup)
    store = ProgressStore(path, today=Clock())
    assert path.read_bytes() == raw and store.status()["saved"] is False  # v1 untouched, nothing lost
    assert store.summary("en")["xp"] == 137
    monkeypatch.setattr(lp.os, "replace", real_replace)
    store.record_attempt("en", "greetings-02", 90)
    assert (tmp_path / "progress.v1.bak.json").read_bytes() == raw and json.loads(path.read_text(encoding="utf-8"))["version"] == 2


def test_file_is_compact_utf8_and_reloads_identically(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.record("vi", "p2", 70, kind="dictation", skills=("listen", "write"), production=True, xp=2, missed=["đầu"])
    text = (tmp_path / "progress.json").read_text(encoding="utf-8")
    assert "đầu" in text and "\n" not in text
    again = _store(tmp_path)
    assert again.items("vi") == store.items("vi") and again.stats("vi") == store.stats("vi")


# ------------------------------------------------------------------ spaced repetition
def test_leitner_rules_for_every_kind(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)

    def rec(score: int, production: bool = True, ref: str = "a") -> dict:
        return store.record("en", ref, score, kind="order" if production else "meaning_pick", production=production,
                            skills=("write",) if production else ("read",), xp=3)["item"]

    first = rec(100)
    assert (first["box"], first["due"]) == (2, "2026-11-16")  # a first answer >= 85 starts in box 2
    assert rec(100)["box"] == 2  # at most one box up per day
    clock.forward(3)
    assert rec(90)["box"] == 3 and store.items("en")["a"]["due"] == "2026-11-23"
    clock.forward(7)
    assert rec(85)["box"] == 4 and store.items("en")["a"]["due"] == "2026-12-09"
    clock.forward(16)
    assert rec(100)["box"] == 4  # the top box
    assert rec(70)["box"] == 4 and store.items("en")["a"]["due"] == (clock.day + dt.timedelta(days=16)).isoformat()  # 65..84 keeps
    dropped = rec(64)
    assert (dropped["box"], dropped["due"]) == (0, clock.day.isoformat())  # below 65: back today
    assert rec(100)["box"] == 1  # recovered the same day: one step
    assert rec(100)["box"] == 1
    weak = rec(50, ref="b")
    assert (weak["box"], weak["due"]) == (0, clock.day.isoformat())
    assert rec(70, ref="c")["box"] == 1  # first answer 65..84: box 1


def test_recognition_cannot_lift_an_item_above_box_two(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    for _ in range(4):
        item = store.record("en", "a", 100, kind="listen_meaning", skills=("listen",), production=False, xp=2)["item"]
        clock.forward(5)
    assert item["box"] == 2
    assert store.record("en", "a", 100, kind="order", skills=("write",), production=True, xp=3)["item"]["box"] == 3
    clock.forward(8)
    # ... and never lowers a box that production earned.
    assert store.record("en", "a", 100, kind="meaning_pick", skills=("read",), production=False, xp=2)["item"]["box"] == 3


def test_only_speaking_earns_stars_and_the_review_queue_covers_every_item_type(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    assert store.record("en", "p1", 100, kind="dictation", skills=("listen", "write"), production=True, xp=4)["item"]["stars"] == 0
    spoken = store.record_attempt("en", "p1", 70)
    assert spoken["item"]["stars"] == 2 and spoken["new_best"] is True and spoken["xp_gained"] == 2 + 10
    store.record("en", "w:head", 30, kind="meaning_pick", skills=("read",), production=False, xp=0)
    store.record("en", "my:c1", 50, kind="speak", skills=("speak",), speak=True)
    store.record("en", "p2", 60, kind="order", skills=("write",), xp=0)
    assert store.due("en") == ["w:head", "my:c1", "p2"]  # weakest first
    assert store.due("en", ["p1", "p2", "w:head"], limit=1) == ["w:head"]
    s = store.summary("en", {"p1", "p2"})
    assert set(s["items"]) == {"p1", "p2"} and s["review"] == ["p2"] and s["due_count"] == 3  # v1 view: phrases only
    clock.forward(3)  # p1 sits in box 2: due three days after its last answer
    assert store.due("en") == ["w:head", "my:c1", "p2", "p1"]


def test_skills_kinds_missed_words_and_history(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    store.record("en", "p1", 100, kind="listen_meaning", skills=("listen",), production=False, xp=2)
    store.record("en", "p1", 40, kind="dictation", skills=("listen", "write"), xp=0, missed=["hurt", "where"])
    store.record("en", "p2", 90, kind="dictation", skills=("listen", "write"), xp=4, missed=["hurt"])
    store.record_attempt("zh", "p1", 100)
    st = store.stats("en")
    assert st["skills"]["listen"] == {"answers": 3, "correct": 2, "accuracy": 67}
    assert st["skills"]["write"] == {"answers": 2, "correct": 1, "accuracy": 50} and st["skills"]["speak"]["accuracy"] is None
    assert st["kinds"]["dictation"] == {"answers": 2, "correct": 1, "accuracy": 50}
    assert st["missed"] == [{"token": "hurt", "count": 2, "last": "2026-11-13"}, {"token": "where", "count": 1, "last": "2026-11-13"}]
    assert st["counters"]["dictations"] == 1 and store.stats("zh")["missed"] == [] and store.stats("zh")["counters"]["speak_good"] == 1
    clock.forward(2)
    store.record("en", "p3", 100, kind="order", skills=("write",), xp=3)
    days = store.history(4)
    assert [d["day"] for d in days] == ["2026-11-12", "2026-11-13", "2026-11-14", "2026-11-15"]
    assert days[1]["answers"] == 4 and days[1]["correct"] == 3 and days[1]["skills"]["listen"] == [3, 2]
    assert days[1]["langs"] == {"en": 6, "zh": 20} and days[1]["xp"] == 26 and days[2]["xp"] == 0 and days[3]["xp"] == 3
    assert len(store.history(1)) == 1 and len(store.history(10_000)) == 366


def test_missed_words_are_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "MAX_MISSED", 5)
    store = _store(tmp_path)
    store.record("en", "p1", 0, missed=["keep"] * 3)
    for i in range(12):
        store.record("en", "p1", 0, missed=[f"w{i}"])
    missed = store.stats("en", missed_limit=50)["missed"]
    assert len(missed) == 5 and missed[0] == {"token": "keep", "count": 3, "last": "2026-11-13"}


# ------------------------------------------------------------------ XP, streak, goal, levels
def test_streak_goal_and_level_events(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    assert store.set_goal(30) == 30
    a = store.record("en", "p1", 100, kind="order", xp=20)
    assert a["goal_reached"] is False and a["level_up"] is None and a["today"] == {"xp": 20, "goal_xp": 30, "streak": 1, "total_xp": 20}
    b = store.record("en", "p2", 100, kind="order", xp=15)
    assert b["goal_reached"] is True and [x["id"] for x in b["new_achievements"]] == ["goal_1"]
    assert store.record("en", "p3", 100, kind="order", xp=15)["goal_reached"] is False  # once per day
    c = store.record("en", "p4", 100, kind="order", xp=60)
    assert c["level_up"]["level"] == 2 and c["level_up"]["title_vi"] == "Làm quen"
    for _ in range(2):
        clock.forward(1)
        last = store.record("en", "p1", 100, kind="order", xp=5)
    assert last["today"]["streak"] == 3 and [x["id"] for x in last["new_achievements"]] == ["streak_3"]
    clock.forward(2)
    assert store.streak() == 0 and store.stats("en")["counters"]["best_streak"] == 3
    assert next(a for a in store.achievements() if a["id"] == "streak_3")["unlocked"] == "2026-11-15"  # stays unlocked
    for bad in (5, 5000, "abc", None, True):
        with pytest.raises(ValueError, match="Mục tiêu"):
            store.set_goal(bad)


def test_levels_have_vietnamese_titles() -> None:
    assert level_for(0) == {"level": 1, "title_vi": "Mới bắt đầu", "title_en": "Newcomer", "xp": 0, "floor": 0, "next": 100,
                            "to_next": 100, "progress": 0.0, "max_level": 10}
    assert level_for(175)["level"] == 2 and level_for(175)["progress"] == 0.5 and level_for(175)["to_next"] == 75
    top = level_for(10**6)
    assert top["level"] == len(LEVELS) == 10 and top["next"] is None and top["progress"] == 1.0
    assert all(vi and en for _xp, vi, en in LEVELS) and [x for x, _, _ in LEVELS] == sorted({x for x, _, _ in LEVELS})


def test_achievement_rules(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    assert len({a["id"] for a in ACHIEVEMENTS}) == len(ACHIEVEMENTS) and all(a["title_vi"] and a["desc_vi"] and a["icon"] for a in ACHIEVEMENTS)
    store.set_goal(1000)  # keep the daily-goal achievement out of this test
    first = store.record("ko", "p1", 100, kind="listen_meaning", skills=("listen",), production=False, xp=2)
    assert [a["id"] for a in first["new_achievements"]] == ["lang_ko"] and first["new_achievements"][0]["unlocked"] == "2026-11-13"

    def new(out: dict) -> list[str]:
        return [a["id"] for a in out["new_achievements"]]

    got: list[str] = []
    for i in range(10):
        got += new(store.record("ko", f"d{i}", 90, kind="dictation", skills=("listen", "write"), xp=4))
    assert got == ["phrases_10", "dictation_10"]  # the 10th phrase with a best >= 65, the 10th good dictation
    assert new(store.record("ko", "d0", 20, kind="dictation", skills=("listen", "write"), xp=0)) == []
    got = []
    for i in range(20):
        got += new(store.record("ko", f"w:{i}", 100, kind="meaning_pick", skills=("read",), production=False, xp=2))
    assert got == ["words_20"]
    done = store.finish_lesson("ko", "l1", pct=100, stars=3, passed=True, perfect=True, unit_id="u1", unit_lessons=["l1", "l2"])
    assert new(done) == ["first_lesson", "perfect_lesson"] and done["xp_gained"] == 25 and done["unit_done"] is False
    failed = store.finish_lesson("ko", "l2", pct=40, stars=0, passed=False, unit_id="u1", unit_lessons=["l1", "l2"])
    assert failed["ok"] is False and failed["xp_gained"] == 0 and failed["lesson"] == {"stars": 0, "best": 40, "runs": 1}
    unit = store.finish_lesson("ko", "l2", pct=70, stars=1, passed=True, unit_id="u1", unit_lessons=["l1", "l2"])
    assert new(unit) == ["unit_done"] and unit["unit_done"] is True and unit["first_time"] is True and unit["xp_gained"] == 20
    again = store.finish_lesson("ko", "l2", pct=96, stars=3, passed=True, unit_id="u1", unit_lessons=["l1", "l2"])
    assert again["xp_gained"] == 0 and again["first_time"] is False and again["lesson"]["stars"] == 3 and again["lesson"]["runs"] == 3
    assert new(store.record_dialogue("ko", "d1", "staff", 80, completed=True)) == ["roleplay_1"]
    assert new(store.record_dialogue("ko", "d1", "staff", 90, completed=False)) == []
    assert store.dialogues_state("ko")["d1|staff"] == {"best": 90, "runs": 2, "day": "2026-11-13"}
    store.record("en", "p1", 100, xp=1)
    assert new(store.record("zh", "p1", 100, xp=1)) == ["lang_zh", "polyglot"]
    for _ in range(9):
        last = store.award("ko", 5, counter="reviews")
    assert new(last) == [] and new(store.award("ko", 5, counter="reviews")) == ["review_10"]
    listing = {a["id"]: a for a in store.achievements()}
    assert listing["dictation_50"]["unlocked"] is None and listing["dictation_50"]["value"] == 10 and listing["dictation_50"]["target"] == 50
    assert listing["first_lesson"]["value"] == listing["first_lesson"]["target"] == 1


def test_unit_test_marks_lessons_done_when_passed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.finish_lesson("en", "a", pct=100, stars=3, passed=True)
    failed = store.finish_unit_test("en", "u1", pct=60, passed=False, unit_lessons=["a", "b", "c"])
    assert failed["ok"] is False and failed["tested_out"] == [] and failed["unit"] == {"test_best": 60}
    passed = store.finish_unit_test("en", "u1", pct=90, passed=True, unit_lessons=["a", "b", "c"])
    assert passed["tested_out"] == ["b", "c"] and passed["unit_done"] is True and passed["xp_gained"] == 20
    lessons = store.lessons_state("en")
    assert lessons["a"]["via"] == "session" and lessons["b"] == {"stars": 0, "best": 0, "runs": 0, "done": "2026-11-13", "via": "test"}
    assert store.units_state("en")["u1"] == {"test_best": 90, "test_passed": "2026-11-13", "done": "2026-11-13"}
    assert store.finish_unit_test("en", "u1", pct=100, passed=True, unit_lessons=["a", "b", "c"])["xp_gained"] == 0


# ------------------------------------------------------------------ profiles
def test_profiles_create_rename_switch_delete(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.record_attempt("en", "p1", 95)
    lan = store.create_profile("  Chị   Lan ", goal_xp=50)
    assert lan["name"] == "Chị Lan" and lan["active"] is True and lan["goal_xp"] == 50 and lan["xp"] == 0 and lan["color"] == 1
    assert store.summary("en")["items"] == {} and store.summary("en")["profile"]["name"] == "Chị Lan"
    store.record_attempt("ko", "p1", 95)
    for bad, msg in (("", "trống"), ("   ", "trống"), ("chị lan", "Đã có"), ("Mặc định", "Đã có")):
        with pytest.raises(ValueError, match=msg):
            store.create_profile(bad)
    assert store.update_profile(lan["id"], name="Lan (lễ tân)", color=5)["name"] == "Lan (lễ tân)"
    with pytest.raises(ValueError, match="Đã có"):
        store.update_profile(lan["id"], name="mặc định")
    with pytest.raises(ValueError, match="Mục tiêu"):
        store.update_profile(lan["id"], goal_xp=5)
    assert store.update_profile(lan["id"], name="Lan (lễ tân)")["color"] == 5  # its own name is not a clash
    assert store.activate("default")["active"] is True and set(store.summary("en")["items"]) == {"p1"}
    listed = store.profiles()
    assert listed["active"] == "default" and [(p["name"], p["languages"]) for p in listed["profiles"]] == [("Mặc định", ["en"]), ("Lan (lễ tân)", ["ko"])]
    with pytest.raises(ValueError, match="Không tìm thấy hồ sơ"):
        store.activate("nobody")
    with pytest.raises(ValueError, match="xác nhận"):
        store.delete_profile(lan["id"])
    with pytest.raises(ValueError, match="xác nhận"):
        store.delete_profile(lan["id"], confirm="yes")  # type: ignore[arg-type]
    store.activate(lan["id"])
    after = store.delete_profile(lan["id"], confirm=True)
    assert after["active"] == "default" and len(after["profiles"]) == 1
    with pytest.raises(ValueError, match="duy nhất"):
        store.delete_profile("default", confirm=True)
    reopened = _store(tmp_path)
    assert reopened.profiles()["active"] == "default" and len(reopened.profiles()["profiles"]) == 1


def test_profile_limit_and_reset_keeps_the_profile(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for i in range(lp.MAX_PROFILES - 1):
        store.create_profile(f"Người học {i}", activate=False)
    with pytest.raises(ValueError, match="Xoá bớt"):
        store.create_profile("Thêm một")
    store.set_goal(60)
    store.record_attempt("en", "p1", 95)
    store.my_add({"vi": "a b", "en": "c d"}, source_lang="vi", target_lang="en")
    store.reset()
    view = store.active_profile()
    assert (view["xp"], view["goal_xp"], view["name"]) == (0, 60, "Mặc định") and store.my_cards() == [] and store.items("en") == {}
    assert len(store.profiles()["profiles"]) == lp.MAX_PROFILES


def test_export_and_import_round_trip(tmp_path: Path) -> None:
    clock = Clock()
    store = _store(tmp_path, clock)
    store.record_attempt("en", "p1", 95, missed=["hurt"])
    store.finish_lesson("en", "l1", pct=90, stars=2, passed=True)
    store.my_add({"vi": "Chị có sốt không?", "en": "Do you have a fever?"}, source_lang="vi", target_lang="en", advisory=True, reasons=["số"])
    exported = json.loads(json.dumps(store.export_profile("default"), ensure_ascii=False))  # as a downloaded file
    assert exported["format"] == "medivoice-learn-profile" and exported["version"] == 2 and exported["exported"] == "2026-11-13"
    other = ProgressStore(tmp_path / "other" / "progress.json", today=clock)
    imported = other.import_profile(exported, activate=True)
    assert imported["name"] == "Mặc định (2)" and imported["id"] != "default" and imported["active"] is True
    assert other.items("en") == store.items("en") and other.lessons_state("en") == store.lessons_state("en")
    assert other.my_cards() == store.my_cards() and other.stats("en") == store.stats("en") and other.achievements() == store.achievements()
    named = other.import_profile(exported, name="Bản sao")
    assert named["name"] == "Bản sao" and named["active"] is False and len(other.profiles()["profiles"]) == 3
    # A version-1 progress file (for example the migration backup) can be imported as a profile.
    old = other.import_profile(V1)
    assert old["name"] == "Hồ sơ cũ" and old["xp"] == 137
    for bad, msg in (([], "đối tượng JSON"), ({"format": "x"}, "không phải hồ sơ"), ({"format": "medivoice-learn-profile", "version": 9, "profile": {}}, "bản mới hơn")):
        with pytest.raises(ValueError, match=msg):
            other.import_profile(bad)


def test_import_drops_anything_malformed() -> None:
    raw = {
        "name": "  x" * 40, "color": 99, "goal_xp": -5, "xp": -10, "created": "yesterday",
        "days": {"2026-11-13": {"xp": 5, "n": 3, "ok": 9, "sk": {"listen": [2, 5], "fly": [1, 1]}, "l": {"en": 5, "xx": 1}}, "bad": {}},
        "items": {"en:p1": {"best": 80, "box": 2, "due": "2026-11-14", "seen": "nope"}, "en:" + "x" * 200: {}, "en:p2": 7},
        "lessons": {"en:l1": {"done": "2026-11-13", "stars": 9, "via": "x" * 50}, "bad": {}},
        "achievements": {"first_lesson": "2026-11-13", "made_up": "2026-11-13"},
        "missed": {"en": {"hurt": [3, "2026-11-13"], "junk": "x"}, "xx": {}},
        "my": [{"id": "c1", "texts": {"vi": "a", "en": "b"}}, {"id": "c1", "texts": {"vi": "a", "en": "b"}}, {"id": "bad id!", "texts": {"vi": "a", "en": "b"}},
               {"id": "c2", "texts": {"vi": "only one"}}, "junk"],
        "counters": {"perfect": "3", "x": []}, "skills": {"en": {"listen": [4, 9], "fly": [1, 1]}}, "start": {"en": "l1", "xx": "l2"},
    }
    p = sanitize_profile(raw, "p1", "2026-11-13")
    assert len(p["name"]) <= lp.NAME_MAX and p["color"] == lp.COLORS - 1 and p["goal_xp"] == lp.GOAL_MIN and p["xp"] == 0 and p["created"] == "2026-11-13"
    assert p["days"] == {"2026-11-13": {"xp": 5, "n": 3, "ok": 3, "l": {"en": 5}, "sk": {"listen": [2, 2]}}}
    assert p["items"] == {"en:p1": {"best": 80, "last": 0, "attempts": 0, "box": 2, "due": "2026-11-14", "stars": 0}}
    assert p["lessons"] == {"en:l1": {"stars": 3, "best": 0, "runs": 0, "done": "2026-11-13", "via": "x" * 12}}
    assert p["achievements"] == {"first_lesson": "2026-11-13"} and p["missed"] == {"en": {"hurt": [3, "2026-11-13"]}}
    assert [c["id"] for c in p["my"]] == ["c1"] and p["counters"] == {"perfect": 3, "x": 0} and p["skills"] == {"en": {"listen": [4, 4]}}
    assert p["start"] == {"en": "l1"} and p["langs"] == {"en": "2026-11-13"}
    assert sanitize_profile("garbage", "p2", "2026-11-13")["name"] == "Mặc định"


# ------------------------------------------------------------------ own phrases
def test_own_phrases_are_per_profile_and_deleting_one_forgets_its_progress(tmp_path: Path) -> None:
    store = _store(tmp_path)
    card = store.my_add({"vi": "  Chị có   sốt không? ", "ko": "열이 나세요?"}, source_lang="vi", target_lang="ko")
    assert card["texts"] == {"vi": "Chị có sốt không?", "ko": "열이 나세요?"} and card["duplicate"] is False and card["advisory"] is False
    assert store.my_add({"vi": "Chị có sốt không?", "ko": "열이 나세요?"}, source_lang="vi", target_lang="ko")["duplicate"] is True
    with pytest.raises(ValueError, match="hai ngôn ngữ"):
        store.my_add({"vi": "một mình"}, source_lang="vi", target_lang="en")
    ref = f"my:{card['id']}"
    store.record("ko", ref, 90, kind="speak", speak=True)
    store.record("vi", ref, 90, kind="speak", speak=True)
    assert ref in store.items("ko") and store.my_card(card["id"])["source_lang"] == "vi"
    store.create_profile("Khác")
    assert store.my_cards() == [] and store.my_card(card["id"]) is None
    store.activate("default")
    assert store.my_delete(card["id"]) is True and store.my_delete(card["id"]) is False
    assert store.my_cards() == [] and ref not in store.items("ko") and ref not in store.items("vi")
    for i in range(4):
        got = store.my_add({"vi": f"câu {i}", "en": f"phrase {i}"}, source_lang="vi", target_lang="en")
    assert [a["id"] for a in got["new_achievements"]] == ["my_5"]  # five saved in total (one was deleted)


# ------------------------------------------------------------------ concurrency
def test_concurrent_writers_do_not_corrupt_the_file(tmp_path: Path) -> None:
    store = _store(tmp_path)
    errors: list[BaseException] = []

    def work(n: int) -> None:
        try:
            for i in range(25):
                store.record("en", f"p{i % 5}", 100, kind="order", skills=("write",), xp=1)
                store.record_many("zh", [{"ref": f"q{n}", "score": 100, "kind": "match", "skills": ("read",), "production": False, "xp": 1}])
                if i % 5 == 0:
                    store.summary("en")
                    store.history(7)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    data = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    profile = data["profiles"]["default"]
    assert profile["xp"] == 8 * 25 * 2 and sum(it["attempts"] for k, it in profile["items"].items() if k.startswith("en:")) == 200
    assert all(profile["items"][f"zh:q{n}"]["attempts"] == 25 for n in range(8))
    assert profile["days"]["2026-11-13"]["n"] == 400 and _files(tmp_path) == ["progress.json"]
    assert ProgressStore(tmp_path / "progress.json", today=Clock()).summary("en")["xp"] == 400
