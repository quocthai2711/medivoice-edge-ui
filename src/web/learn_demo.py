"""Fake mode only: fill the learning progress with two weeks of scripted activity, so the path,
charts, achievements, review queue, "Câu của tôi" and the profile switcher have something to
show in screenshots and UI work (``POST /api/learn/fake/seed``).

Everything written here is synthetic and goes to ``fake_progress.json`` (never the real
``progress.json``): the adapter refuses to run this outside fake mode. It uses only the public
recording calls of ``ProgressStore``, so the numbers obey the same rules as real use.
"""

from __future__ import annotations

import datetime as _dt
import random
from typing import TYPE_CHECKING, Any

from src.web import learn_exercises as lx
from src.web.learn_scoring import expected_tokens

if TYPE_CHECKING:  # pragma: no cover
    from src.web.learn_adapter import LearnAdapter

MAIN_NAME = "Bác sĩ Minh"
SECOND_NAME = "Chị Lan (lễ tân)"
OWN_PHRASES = (
    {"vi": "Chị có đang dùng thuốc gì không?", "en": "Are you taking any medicine?"},
    {"vi": "Tôi sẽ đo huyết áp cho chị, chị ngồi yên nhé.", "en": "I will take your blood pressure, please sit still."},
    {"vi": "Chị có bị sốt hay buồn nôn không?", "ko": "열이 나거나 메스꺼우세요?"},
)
_KINDS = (
    ("listen_meaning", ""), ("meaning_pick", ""), ("order", ""), ("speak", ""), ("dictation", ""),
    ("fill", "choose"), ("text_meaning", ""), ("fill", "type"), ("speak", ""),
)


def _rows(rng: random.Random, refs: list[str], texts: dict[str, str], lang: str, n: int, accuracy: float) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        ref = refs[i % len(refs)]
        kind, mode = _KINDS[rng.randrange(len(_KINDS))]
        roll = rng.random()
        score = 100 if roll < accuracy else (rng.choice((70, 75, 80)) if roll < accuracy + 0.12 else rng.choice((0, 30, 50)))
        missed: list[str] = []
        if score < 85 and kind in ("speak", "dictation"):
            toks = [t["t"] for t in expected_tokens(texts.get(ref, ""), lang)]
            missed = rng.sample(toks, k=min(len(toks), 1 + (score < 60)))
        rows.append({
            "ref": ref, "score": score, "kind": kind, "skills": lx.skills_of(kind, mode),
            "production": lx.is_production(kind, mode), "speak": kind == "speak",
            "xp": None if kind == "speak" else (lx.XP_BY_KIND.get(f"fill:{mode}" if kind == "fill" else kind, 4) if score >= 85 else 0),
            "missed": missed,
        })
    return rows


def seed_demo(learn: "LearnAdapter", *, days: int = 14, seed: int = 7) -> dict[str, Any]:
    if not learn.fake:
        raise ValueError("Chỉ dùng ở chế độ giả lập.")
    days = max(3, min(60, int(days)))
    store = learn.progress
    data = learn.data()
    rng = random.Random(seed)
    today = _dt.date.fromisoformat(store.day())
    lessons = data.path_lessons()
    if not lessons:
        raise ValueError("Chưa có bài học để tạo dữ liệu mẫu.")

    # Start from a clean main profile.
    profiles = store.profiles()["profiles"]
    main = next((p for p in profiles if p["name"] == MAIN_NAME), None)
    if main is None:
        main = store.update_profile(store.active_id, name=MAIN_NAME) if len(profiles) == 1 else store.create_profile(MAIN_NAME)
    store.activate(main["id"])
    store.reset()
    learn.sessions.clear()

    def texts(lang: str, refs: list[str]) -> dict[str, str]:
        return {r: it.text(lang) for r in refs if (it := data.item(r)) is not None}

    # Days off: a gap in the first week; the last five days are all active (a 5-day streak).
    off = {back for back in range(6, days + 1) if rng.random() < 0.3}
    lesson_i = 0
    for back in range(days, -1, -1):
        if back in off:
            continue
        with store.at(today - _dt.timedelta(days=back)):
            lesson = lessons[min(lesson_i, len(lessons) - 1)]
            refs = [r for r in lesson["phrases"] if (it := data.item(r)) is not None and it.has("en")]
            if refs:
                n = rng.randrange(14, 24) if back else 9  # today is only half done
                store.record_many("en", _rows(rng, refs, texts("en", refs), "en", n, 0.82))
                if back and lesson_i < len(lessons) and rng.random() < 0.75:
                    pct = rng.choice((72, 84, 91, 96, 100))
                    unit = data.unit_of(lesson["id"])
                    store.finish_lesson(
                        "en", lesson["id"], pct=pct, stars=lx.lesson_stars(pct), passed=True, perfect=pct == 100,
                        unit_id=unit["id"] if unit else None, unit_lessons=unit["lessons"] if unit else (),
                    )
                    lesson_i += 1
            if back % 4 == 1:
                store.award("en", 5, counter="reviews")
            if back in (9, 3) and data.dialogues:
                d = data.dialogues[0]
                store.record_dialogue("en", d["id"], "staff", rng.choice((78, 92)), completed=True)
            for lang, when in (("zh", (6, 2)), ("ko", (4,))):
                refs_l = [r for r in lessons[0]["phrases"] if (it := data.item(r)) is not None and it.has(lang)]
                if back in when and refs_l:
                    store.record_many(lang, _rows(rng, refs_l, texts(lang, refs_l), lang, 6, 0.7))
            words = [r for r in data.word_refs() if (it := data.item(r)) is not None and it.has("en")][:12]
            if words and back % 3 == 0:
                store.record_many("en", _rows(rng, words, texts("en", words), "en", 6, 0.85))
    for own in OWN_PHRASES:
        langs = list(own)
        store.my_add(dict(own), source_lang=langs[0], target_lang=langs[1])

    # A second learner with a little progress, then back to the main one.
    if not any(p["name"] == SECOND_NAME for p in store.profiles()["profiles"]):
        store.create_profile(SECOND_NAME, goal_xp=50, activate=True)
    else:
        store.activate(next(p["id"] for p in store.profiles()["profiles"] if p["name"] == SECOND_NAME))
        store.reset()
    refs = [r for r in lessons[0]["phrases"] if (it := data.item(r)) is not None and it.has("ko")]
    for back in (2, 1):
        with store.at(today - _dt.timedelta(days=back)):
            if refs:
                store.record_many("ko", _rows(rng, refs, texts("ko", refs), "ko", 8, 0.7))
    store.activate(main["id"])
    learn.forget_attempt()
    profile = store.active_profile()
    return {
        "ok": True,
        "profile": profile,
        "profiles": len(store.profiles()["profiles"]),
        "days": days,
        "lessons_done": sum(1 for rec in store.lessons_state("en").values() if rec.get("done")),
        "achievements": sum(1 for a in store.achievements() if a["unlocked"]),
        "my": len(store.my_cards()),
    }
