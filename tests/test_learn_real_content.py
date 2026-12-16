"""Smoke test of the learning engine on the real curriculum in data/phrasebook (as it is today):
every exercise kind is generated and graded for every lesson and every language, every
vocabulary topic and dialogue builds, and every session mode runs through the API on the fake
backend. No expectation here depends on a particular number of lessons or phrases."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.web import learn_exercises as lx
from src.web.learn_adapter import PHRASEBOOK_PATH
from src.web.learn_content import Content, ContentData
from src.web.learn_scoring import grade_typed, score_attempt
from src.web.learn_zh import align_pinyin
from test_learn_fixtures import Clock, right_answer, wrong_answer

LANGS = ("en", "zh", "ko", "vi")
KINDS = (*lx.CHOICE_KINDS, "order", "fill_choose", "fill_type", "dictation", "speak", "card")
MAY_BE_IMPOSSIBLE = ("order", "fill_choose", "fill_type")  # a one- or two-unit phrase cannot be arranged / blanked


@pytest.fixture(scope="module")
def data() -> ContentData:
    return Content(PHRASEBOOK_PATH).get()


def _check(ex: dict[str, Any], lang: str, data: ContentData) -> None:  # noqa: F811
    """One exercise: serialisable, the right answer is right, a wrong one is not."""
    lx.number([ex])
    public = ex["public"]
    assert json.dumps(public, ensure_ascii=False)
    kind = ex["kind"]
    if kind in ("listen_meaning", "listen_text", "dictation"):
        # The heard phrase is not shown: no text, no id, no prompt.
        assert "text" not in public and "ref" not in public and "roman" not in public and not public.get("prompt"), (kind, ex["refs"])
        assert public["audio"] is True and public["autoplay"] is True
    if kind == "card":
        assert lx.grade(ex, {})["verdict"] == "seen"
        return
    if kind == "speak":
        key = ex["key"]
        said = score_attempt(key["text"], key["text"], lang, zh=data.zh, pinyin=key["roman"] if lang == "zh" else None)
        assert lx.grade_spoken(ex, said)["verdict"] == "correct", key["text"]
        return
    good = lx.grade(ex, right_answer(ex), zh=data.zh)
    assert good["verdict"] == "correct" and good["score"] == 100, (kind, ex["refs"], good["detail"])
    bad = lx.grade(ex, wrong_answer(ex), zh=data.zh)
    assert bad["correct"] is False and bad["verdict"] in ("wrong", "near"), (kind, ex["refs"])
    if "choices" in ex["public"]:
        texts = [lx.norm(c["text"]) for c in ex["public"]["choices"]]
        assert len(texts) == len(set(texts)) >= 2, (kind, ex["refs"], texts)


def test_content_is_loaded_and_consistent(data: ContentData) -> None:  # noqa: F811
    assert data.phrases and data.lessons and data.units and data.warnings == [], data.warnings
    in_units = [lid for u in data.units for lid in u["lessons"]]
    assert sorted(in_units) == sorted(x["id"] for x in data.lessons)  # every lesson is on the path exactly once
    assert all(x["level"] in (1, 2, 3) and x["unit"] for x in data.lessons)
    for lesson in data.lessons:
        for ref in lesson["phrases"]:
            item = data.item(ref)
            assert item is not None and all(item.has(lang) for lang in LANGS), ref
    for word_ref in data.word_refs():
        assert all(data.item(word_ref).has(lang) for lang in LANGS), word_ref


def test_every_chinese_line_aligns_with_its_pinyin(data: ContentData) -> None:  # noqa: F811
    """If this fails after a content change, the listed lines need their pinyin checked (or the
    aligner taught a new spelling): a line that does not align only loses its tone feedback."""
    rows = [(pid, p.get("zh", ""), p.get("zh_pinyin", "")) for pid, p in data.phrases.items()]
    rows += [("w:" + wid, w.get("zh", ""), w.get("zh_pinyin", "")) for wid, w in data.words.items()]
    failed = [(ref, zh, pinyin) for ref, zh, pinyin in rows if zh and align_pinyin(zh, pinyin) is None]
    assert failed == [], failed[:10]
    assert data.zh.failed == 0 and len(data.zh) > 200


@pytest.mark.parametrize("lang", LANGS)
def test_every_kind_generates_and_grades_for_every_lesson(data: ContentData, lang: str) -> None:  # noqa: F811
    env = lx.Env(data=data, lang=lang)
    made: Counter[str] = Counter()
    phrases = 0
    for lesson in data.path_lessons():
        for ref in lesson["phrases"]:
            item = env.item(ref)
            assert env.usable(item), ref
            phrases += 1
            for kind in KINDS:
                ex = lx.make(kind, env, item, random.Random(f"{lesson['id']}|{ref}|{kind}"))
                if ex is None:
                    assert kind in MAY_BE_IMPOSSIBLE, (lesson["id"], ref, kind)
                    continue
                made[kind] += 1
                _check(ex, lang, data)
        session = lx.number(lx.build_lesson(env, lesson["phrases"], random.Random(lesson["id"])))
        graded = [ex for ex in session if ex["kind"] not in lx.UNGRADED]
        unique = list(dict.fromkeys(lesson["phrases"]))
        assert len(graded) >= 2 * len(unique) and {r for ex in session for r in ex["refs"]} == set(unique), lesson["id"]
        assert sum(ex["kind"] == "card" for ex in session) == len(unique), lesson["id"]
        for ex in graded:
            if ex["kind"] != "speak":
                assert lx.grade(ex, right_answer(ex), zh=data.zh)["verdict"] == "correct", (lesson["id"], ex["kind"], ex["refs"])
    for kind in KINDS:
        assert made[kind] > 0, kind
    for kind in (*lx.CHOICE_KINDS, "dictation", "speak", "card"):
        assert made[kind] == phrases, (kind, made[kind], phrases)  # always possible
    assert made["order"] >= phrases // 3 and made["fill_choose"] >= phrases // 2, made


@pytest.mark.parametrize("lang", ("zh", "ko"))
def test_romanised_typing_is_accepted_for_every_lesson_phrase(data: ContentData, lang: str) -> None:  # noqa: F811
    for lesson in data.path_lessons():
        for ref in lesson["phrases"]:
            item = data.item(ref)
            res = grade_typed(item.text(lang), item.roman[lang], lang, roman=item.roman[lang], zh=data.zh)
            assert res["mode"] == "roman" and res["score"] == 100, (ref, item.text(lang), item.roman[lang], [t["s"] for t in res["tokens"]])


@pytest.mark.parametrize("lang", LANGS)
def test_vocabulary_topics_and_homonyms(data: ContentData, lang: str) -> None:  # noqa: F811
    if not data.words:
        pytest.skip("no vocab.json")
    env = lx.Env(data=data, lang=lang)
    filled = 0
    for topic in data.topics:
        refs = data.topic_words(topic["id"])
        assert refs, topic["id"]
        session = lx.number(lx.build_vocab(env, refs[:8], random.Random(topic["id"])))
        assert sum(ex["kind"] == "card" for ex in session) == len(refs[:8]) and any(ex["kind"] == "match" for ex in session), topic["id"]
        for ref in refs:
            item = env.item(ref)
            twins = data.homonym_partners(ref)
            for kind in (*lx.CHOICE_KINDS, "dictation", "speak"):
                ex = lx.make(kind, env, item, random.Random(f"{ref}|{kind}"))
                assert ex is not None, (ref, kind)
                _check(ex, lang, data)
                if twins and "choices" in ex["public"]:
                    shown = {c["text"] for c in ex["public"]["choices"]}
                    by_meaning = kind in ("listen_meaning", "text_meaning")
                    for twin in twins:
                        other = env.item(twin)
                        same = (env.meaning(other) if by_meaning else other.text(lang))
                        assert same not in shown or same == (env.meaning(item) if by_meaning else item.text(lang)), (ref, twin, kind)
            fill = lx.make_word_fill(env, item, random.Random(ref), "choose")
            if fill is not None:
                filled += 1
                _check(fill, lang, data)
                pub = fill["public"]
                phrase = env.item(pub["context"]["ref"])
                assert pub["before"] + fill["key"]["answer"] + pub["after"] == phrase.text(lang)
        match = lx.make_match(env, [env.item(r) for r in refs], random.Random(topic["id"]), n=8)
        assert match is not None
        for ref in match["refs"]:
            assert not data.homonym_partners(ref) & set(match["refs"]), (topic["id"], match["refs"])
    assert filled > 0  # some word is shown inside a sentence in every language


@pytest.mark.parametrize("lang", LANGS)
def test_every_dialogue_can_be_played_in_both_roles(data: ContentData, lang: str) -> None:  # noqa: F811
    if not data.dialogues:
        pytest.skip("no dialogues.json")
    env = lx.Env(data=data, lang=lang)
    openers = set()
    for d in data.dialogues:
        openers.add(d["turns"][0]["speaker"])
        for role in ("staff", "patient"):
            steps = lx.number(lx.build_roleplay(env, d["turns"], role, random.Random(d["id"])))
            assert [ex["public"]["turn"] for ex in steps] == list(range(len(d["turns"]))), d["id"]
            for ex, turn in zip(steps, d["turns"]):
                assert ex["kind"] == ("speak" if turn["speaker"] == role else "line") and ex["public"]["speaker"] == turn["speaker"], (d["id"], role)
                assert ex["refs"] == [turn["phrase_id"]]
            assert sum(ex["kind"] == "speak" for ex in steps) >= 1
            quiet = lx.build_roleplay(lx.Env(data=data, lang=lang, asr=False), d["turns"], role, random.Random(d["id"]))
            assert len(quiet) == len(steps) and not any(ex["kind"] == "speak" for ex in quiet)
    assert openers  # a dialogue may be opened by either role; both orders went through the builder above


def test_every_session_mode_runs_on_the_real_curriculum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: ContentData) -> None:  # noqa: F811
    from src.web.backend import WebBackend
    from src.web.server import create_app

    monkeypatch.setenv("MEDIVOICE_FAKE_LEARN_SPEED", "0")
    monkeypatch.delenv("MEDIVOICE_LEARN_PROGRESS", raising=False)
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")
    holder: dict[str, Any] = {}

    def make() -> Any:
        backend = WebBackend(fake=True, project_root=tmp_path)
        backend.learn.progress.set_clock(Clock())
        backend.learn.fake_heard = lambda expected, _lang: expected
        holder["backend"] = backend
        return backend

    with TestClient(create_app(make, dist=dist)) as client:
        learn = holder["backend"].learn
        first_lesson = data.path_lessons()[0]["id"]
        bodies: list[dict[str, Any]] = [
            {"mode": "placement"},
            {"mode": "lesson", "lesson_id": first_lesson},
            {"mode": "quiz"},
            {"mode": "review"},
            {"mode": "unit_test", "unit_id": data.units[0]["id"]},
            {"mode": "practice", "refs": list(data.path_lessons()[-1]["phrases"][:3])},
        ]
        if data.words:
            bodies.append({"mode": "vocab", "topic_id": data.topics[0]["id"]})
        for d in data.dialogues[:1] + [x for x in data.dialogues if x["turns"][0]["speaker"] == "patient"][:1]:
            bodies.append({"mode": "roleplay", "dialogue_id": d["id"], "role": "patient"})
            bodies.append({"mode": "roleplay", "dialogue_id": d["id"], "role": "staff"})
        for lang in LANGS:
            for body in bodies:
                res = client.post("/api/learn/session", json={**body, "lang": lang, "seed": 4})
                assert res.status_code == 200, (lang, body, res.text)
                sid = res.json()["id"]
                session = learn.sessions._all[sid]  # noqa: SLF001
                assert res.json()["state"]["graded"] >= 1
                for ex in session["exercises"]:
                    out = client.post(f"/api/learn/session/{sid}/answer", json={"exercise_id": ex["id"], "answer": right_answer(ex)})
                    assert out.status_code == 200 and out.json()["verdict"] in ("correct", "seen"), (lang, body, ex["kind"], ex["refs"], out.text[:300])
                fin = client.post(f"/api/learn/session/{sid}/finish").json()
                assert fin["ok"] and fin["completed"] and fin["pct"] == 100, (lang, body, fin)
            path = client.get(f"/api/learn/path?lang={lang}").json()
            unit = path["units"][0]
            assert unit["state"] == "done" and unit["test"]["passed_day"] and path["totals"]["lessons_done"] == unit["lessons_total"]
            assert path["totals"]["current_lesson"] == (path["units"][1]["lessons"][0]["id"] if len(path["units"]) > 1 else None)
            overview = client.get(f"/api/learn/overview?lang={lang}").json()
            assert overview["content"]["warnings"] == [] and overview["phrases"]["seen"] > 0
            stats = client.get(f"/api/learn/stats?lang={lang}").json()
            assert all(stats["skills"][s]["answers"] > 0 for s in ("listen", "speak", "read", "write"))
            assert client.get(f"/api/learn/vocab?lang={lang}").status_code == 200
            assert client.get(f"/api/learn/dialogues?lang={lang}").status_code == 200
            assert client.get(f"/api/learn/sounds?lang={lang}").status_code == 200
        # The first Learn screen's calls still work on the grown curriculum.
        book = client.get("/api/learn/phrasebook").json()
        assert book["lessons"][0]["id"] == first_lesson and len(book["phrases"]) == len(data.phrases)
        assert len(client.get("/api/learn/quiz?lang=en&seed=1").json()["questions"]) == 5
