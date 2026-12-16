"""Read-only views of the learning module for one learner: the path (units -> lessons with
locked / open / done, stars, mastery), vocabulary by topic, dialogues, the pronunciation primer,
the home overview and the statistics page. Each combines the curriculum (``learn_content``)
with the active profile (``learn_progress``); nothing here changes state.

Lesson state on the path
------------------------
Lessons are walked in learning order. ``done``: finished (a lesson session passed at >= 60 %,
the v1 rule "every phrase has a star", or tested out by a unit test). The first lesson that is
not done at or after the learner's start point (placement; default the first lesson) is the
``current`` one; it and everything before it is ``open``, everything after it ``locked``.
The lock is a display state: the server does not refuse a session for a locked lesson, so the
UI can offer "học trước" if it wants to.

Stars: 3 per lesson. A lesson shows the best of its session stars and, for lessons completed
on the first Learn screen, the rounded-down average of its phrases' speaking stars.
Mastery (0-100): the average over the lesson's phrases of a strength by spaced-repetition box
(not answered 0, box 0 -> 10, 1 -> 35, 2 -> 60, 3 -> 80, 4 -> 100).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.web.learn_content import WORD_PREFIX, ContentData, meaning_lang_for
from src.web.learn_exercises import find_word
from src.web.learn_progress import BOX_STRENGTH, LANGS

if TYPE_CHECKING:  # pragma: no cover
    from src.web.learn_adapter import LearnAdapter

ITEM_FIELDS = ("box", "due", "best", "last", "attempts", "stars")


def strength(state: dict[str, Any] | None) -> int:
    if not state:
        return 0
    return BOX_STRENGTH[max(0, min(len(BOX_STRENGTH) - 1, int(state.get("box", 0))))]


def _avg(values: list[int]) -> int:
    return round(sum(values) / len(values)) if values else 0


def _meaning_pref(meaning_lang: str | None) -> str:
    return meaning_lang if meaning_lang in ("en", "zh", "ko") else "en"


def path(learn: "LearnAdapter", lang: str) -> dict[str, Any]:
    learn.check_lang(lang)
    data = learn.data()
    items = learn.progress.items(lang)
    lessons_state = learn.progress.lessons_state(lang)
    units_state = learn.progress.units_state(lang)
    today = learn.progress.day()
    ordered = data.path_lessons()
    start_id = learn.progress.start(lang)
    start_idx = next((i for i, x in enumerate(ordered) if x["id"] == start_id), 0)
    done = [bool(lessons_state.get(x["id"], {}).get("done")) for x in ordered]
    frontier = next((i for i in range(start_idx, len(ordered)) if not done[i]), None)
    if frontier is None:
        frontier = next((i for i in range(len(ordered)) if not done[i]), None)
    index_of = {x["id"]: i for i, x in enumerate(ordered)}

    units_out = []
    for ui, unit in enumerate(data.units):
        rows = []
        for lid in unit["lessons"]:
            lesson = data.lesson(lid)
            if lesson is None:
                continue
            i = index_of[lid]
            rec = lessons_state.get(lid, {})
            phrase_states = [items.get(pid) for pid in lesson["phrases"]]
            seen = [st for st in phrase_states if st]
            spoken = [int(st.get("stars", 0)) if st else 0 for st in phrase_states]
            derived = (sum(spoken) // len(spoken)) if (done[i] and spoken and min(spoken) >= 1) else 0
            if done[i]:
                state = "done"
            elif frontier is not None and i <= frontier or i < start_idx:
                state = "open"
            else:
                state = "locked"
            rows.append({
                "id": lid,
                "index": i,
                "vi": lesson["vi"],
                "en": lesson["en"],
                "icon": lesson.get("icon", ""),
                "use_vi": lesson.get("use_vi", ""),
                "level": lesson.get("level", 1),
                "unit": unit["id"],
                "phrases": list(lesson["phrases"]),
                "count": len(lesson["phrases"]),
                "state": state,
                "current": frontier == i,
                "skipped": i < start_idx and not done[i],
                "stars": max(int(rec.get("stars", 0)), derived),
                "stars_max": 3,
                "mastery": _avg([strength(st) for st in phrase_states]),
                "seen": len(seen),
                "due": sum(1 for st in seen if str(st.get("due", today)) <= today),
                "best_pct": int(rec.get("best", 0)),
                "runs": int(rec.get("runs", 0)),
                "done_day": rec.get("done"),
                "via": rec.get("via"),
            })
        urec = units_state.get(unit["id"], {})
        n_done = sum(1 for r in rows if r["state"] == "done")
        if rows and n_done == len(rows):
            ustate = "done"
        elif any(r["state"] != "locked" for r in rows):
            ustate = "open"
        else:
            ustate = "locked"
        units_out.append({
            "id": unit["id"],
            "index": ui,
            "vi": unit["vi"],
            "en": unit["en"],
            "state": ustate,
            "lessons": rows,
            "lessons_total": len(rows),
            "lessons_done": n_done,
            "stars": sum(r["stars"] for r in rows),
            "stars_max": 3 * len(rows),
            "mastery": _avg([r["mastery"] for r in rows]),
            "done_day": urec.get("done"),
            "test": {"best_pct": int(urec.get("test_best", 0)), "passed_day": urec.get("test_passed")},
        })
    all_rows = [r for u in units_out for r in u["lessons"]]
    current = ordered[frontier] if frontier is not None else None
    return {
        "lang": lang,
        "content_version": data.version,
        "units": units_out,
        "totals": {
            "units_total": len(units_out),
            "units_done": sum(1 for u in units_out if u["state"] == "done"),
            "lessons_total": len(all_rows),
            "lessons_done": sum(1 for r in all_rows if r["state"] == "done"),
            "stars": sum(r["stars"] for r in all_rows),
            "stars_max": 3 * len(all_rows),
            "mastery": _avg([r["mastery"] for r in all_rows]),
            "current_lesson": current["id"] if current else None,
            "current_lesson_vi": current["vi"] if current else "",
            "current_unit": (current.get("unit") or None) if current else None,
            "start_lesson": start_id if start_id in index_of else None,
        },
        "status": learn.lang_status(),
    }


def vocab(learn: "LearnAdapter", lang: str, meaning_lang: str | None = None) -> dict[str, Any]:
    learn.check_lang(lang)
    data = learn.data()
    items = learn.progress.items(lang)
    today = learn.progress.day()
    pref = _meaning_pref(meaning_lang)
    topics = []
    for topic in data.topics:
        words = []
        for wid, word in data.words.items():
            if word.get("topic") != topic["id"]:
                continue
            ref = WORD_PREFIX + wid
            item = data.item(ref)
            if item is None or not item.has(lang):
                continue
            mlang = meaning_lang_for(item.texts, lang, pref)
            st = items.get(ref)
            # "See it in a sentence": only linked phrases that contain the word in this language.
            examples = []
            for pid in item.examples:
                phrase = data.item(pid)
                if phrase is not None and phrase.has(lang) and find_word(phrase.text(lang), item.text(lang), lang) >= 0:
                    examples.append({
                        "ref": pid, "text": phrase.text(lang), "roman": phrase.roman.get(lang, ""),
                        "meaning": phrase.text(meaning_lang_for(phrase.texts, lang, pref)),
                    })
                if len(examples) == 3:
                    break
            words.append({
                "id": wid,
                "ref": ref,
                "topic": topic["id"],
                "text": item.text(lang),
                "roman": item.roman.get(lang, ""),
                "meaning": item.text(mlang),
                "meaning_lang": mlang,
                "texts": dict(item.texts),
                "romans": dict(item.roman),
                "phrases": list(item.examples),
                "examples": examples,
                "homonyms": sorted(data.homonym_partners(ref, (lang, mlang))),
                "state": {k: st.get(k) for k in ITEM_FIELDS} if st else None,
                "strength": strength(st),
                "due": bool(st) and str(st.get("due", today)) <= today,
            })
        if not words:
            continue
        topics.append({
            "id": topic["id"],
            "vi": topic["vi"],
            "en": topic["en"],
            "words": words,
            "total": len(words),
            "seen": sum(1 for w in words if w["state"]),
            "learned": sum(1 for w in words if w["state"] and int(w["state"].get("best") or 0) >= 65),
            "due": sum(1 for w in words if w["due"]),
            "mastery": _avg([w["strength"] for w in words]),
        })
    return {
        "lang": lang,
        "meaning_lang": "vi" if lang != "vi" else pref,
        "available": bool(topics),
        "topics": topics,
        "totals": {
            "topics": len(topics),
            "words": sum(t["total"] for t in topics),
            "seen": sum(t["seen"] for t in topics),
            "learned": sum(t["learned"] for t in topics),
            "due": sum(t["due"] for t in topics),
        },
        "content_version": data.version,
        "status": learn.lang_status(),
    }


def dialogues(learn: "LearnAdapter", lang: str, meaning_lang: str | None = None) -> dict[str, Any]:
    learn.check_lang(lang)
    data = learn.data()
    pref = _meaning_pref(meaning_lang)
    state = learn.progress.dialogues_state(lang)
    out = []
    for d in data.dialogues:
        turns = []
        for turn in d["turns"]:
            item = data.item(turn["phrase_id"])
            if item is None or not item.has(lang):
                continue
            mlang = meaning_lang_for(item.texts, lang, pref)
            turns.append({
                "speaker": turn["speaker"],
                "phrase_id": turn["phrase_id"],
                "text": item.text(lang),
                "roman": item.roman.get(lang, ""),
                "meaning": item.text(mlang),
                "meaning_lang": mlang,
            })
        roles = {role: sum(1 for t in turns if t["speaker"] == role) for role in ("staff", "patient")}
        out.append({
            "id": d["id"],
            "vi": d["vi"],
            "en": d["en"],
            "use_vi": d.get("use_vi", ""),
            "icon": d.get("icon", ""),
            "level": d.get("level", 1),
            "turns": turns,
            "roles": roles,
            "playable": len(turns) == len(d["turns"]) and all(roles.values()),
            "best": {
                role: ({"best_pct": int(rec.get("best", 0)), "runs": int(rec.get("runs", 0)), "day": rec.get("day")} if rec else None)
                for role in ("staff", "patient")
                for rec in [state.get(f"{d['id']}|{role}")]
            },
        })
    return {"lang": lang, "available": bool(out), "dialogues": out, "content_version": data.version, "status": learn.lang_status()}


def sounds(learn: "LearnAdapter", lang: str | None = None) -> dict[str, Any]:
    data = learn.data()
    if lang:
        learn.check_lang(lang)
        primer = data.sounds.get(lang)
        return {
            "lang": lang,
            "available": primer is not None,
            **(primer or {"intro_vi": "", "intro_en": "", "groups": []}),
            "status": learn.lang_status(),
            "content_version": data.version,
        }
    return {"available": bool(data.sounds), "languages": data.sounds, "status": learn.lang_status(), "content_version": data.version}


def _counts(data: ContentData, lang: str, items: dict[str, dict[str, Any]], today: str) -> dict[str, Any]:
    phrases = [r for r in data.phrase_refs() if (it := data.item(r)) is not None and it.has(lang)]
    words = [r for r in data.word_refs() if (it := data.item(r)) is not None and it.has(lang)]

    def block(refs: list[str]) -> dict[str, int]:
        seen = [items[r] for r in refs if r in items]
        return {
            "total": len(refs),
            "seen": len(seen),
            "learned": sum(1 for st in seen if int(st.get("best", 0)) >= 65),
            "due": sum(1 for st in seen if str(st.get("due", today)) <= today),
            "mastery": _avg([strength(items.get(r)) for r in refs]),
        }

    return {"phrases": block(phrases), "words": block(words)}


def overview(learn: "LearnAdapter", lang: str) -> dict[str, Any]:
    """Everything the Learn home screen needs in one call."""
    learn.check_lang(lang)
    data = learn.data()
    items = learn.progress.items(lang)
    today = learn.progress.day()
    p = path(learn, lang)
    counts = _counts(data, lang, items, today)
    my = [c for c in learn.progress.my_cards() if lang in c["texts"]]
    my_due = sum(1 for c in my if (st := items.get("my:" + c["id"])) and str(st.get("due", today)) <= today)
    profile = learn.progress.active_profile()
    achievements = learn.progress.achievements()
    return {
        "lang": lang,
        "fake": learn.fake,
        "profile": profile,
        "level": profile["level"],
        "today": {**learn.progress.today(), "goal_met": profile["today_xp"] >= profile["goal_xp"]},
        "status": p["status"],
        "path": p["totals"],
        "continue": (
            {"lesson_id": p["totals"]["current_lesson"], "lesson_vi": p["totals"]["current_lesson_vi"], "unit_id": p["totals"]["current_unit"]}
            if p["totals"]["current_lesson"] else None
        ),
        "due": {
            "count": counts["phrases"]["due"] + counts["words"]["due"] + my_due,
            "phrases": counts["phrases"]["due"],
            "words": counts["words"]["due"],
            "my": my_due,
        },
        "phrases": counts["phrases"],
        "words": counts["words"],
        "my": {"total": len(my), "due": my_due},
        "dialogues": len(data.dialogues),
        "new_learner": not items,
        "placement": {"suggested": not items and len(p["units"]) > 0 and p["totals"]["lessons_total"] > 3, "start_lesson": p["totals"]["start_lesson"]},
        "content": {
            "version": data.version,
            "phrases": len(data.phrases),
            "lessons": len(data.lessons),
            "units": len(data.units),
            "words": len(data.words),
            "topics": len(data.topics),
            "dialogues": len(data.dialogues),
            "sounds": sorted(data.sounds),
            "warnings": list(data.warnings),
        },
        "storage": learn.progress.status(),
        "achievements": {"unlocked": sum(1 for a in achievements if a["unlocked"]), "total": len(achievements)},
    }


def stats(learn: "LearnAdapter", lang: str, days: int = 30) -> dict[str, Any]:
    """The statistics page: skills, history, missed words, mastery per category / unit / topic."""
    learn.check_lang(lang)
    data = learn.data()
    items = learn.progress.items(lang)
    today = learn.progress.day()
    base = learn.progress.stats(lang)
    categories = []
    for cat in data.categories:
        refs = [pid for pid, p in data.phrases.items() if p.get("category") == cat["id"] and str(p.get(lang, "")).strip()]
        if not refs:
            continue
        seen = [items[r] for r in refs if r in items]
        categories.append({
            "id": cat["id"], "vi": cat["vi"], "en": cat["en"], "total": len(refs), "seen": len(seen),
            "learned": sum(1 for st in seen if int(st.get("best", 0)) >= 65),
            "mastery": _avg([strength(items.get(r)) for r in refs]),
        })
    topics = []
    for topic in data.topics:
        refs = [r for r in data.topic_words(topic["id"]) if (it := data.item(r)) is not None and it.has(lang)]
        if not refs:
            continue
        seen = [items[r] for r in refs if r in items]
        topics.append({
            "id": topic["id"], "vi": topic["vi"], "en": topic["en"], "total": len(refs), "seen": len(seen),
            "learned": sum(1 for st in seen if int(st.get("best", 0)) >= 65),
            "mastery": _avg([strength(items.get(r)) for r in refs]),
        })
    p = path(learn, lang)
    profile = learn.progress.active_profile()
    return {
        **base,
        "profile": profile,
        "level": profile["level"],
        "today": learn.progress.today(),
        "history": learn.progress.history(days),
        "mastery": {
            "categories": categories,
            "units": [
                {k: u[k] for k in ("id", "vi", "en", "state", "lessons_total", "lessons_done", "stars", "stars_max", "mastery")}
                for u in p["units"]
            ],
            "topics": topics,
        },
        "totals": {**_counts(data, lang, items, today), "path": p["totals"]},
        "languages": {x: learn.progress.summary(x)["due_count"] for x in LANGS if x in profile["languages"]},
    }


def review_info(learn: "LearnAdapter", lang: str) -> dict[str, Any]:
    """What is due now, by type, with the texts of the first items (for the review card)."""
    learn.check_lang(lang)
    data = learn.data()
    my = learn.my_items()
    due = learn.progress.due(lang)
    rows = []
    for ref in due:
        item = my.get(ref) if ref.startswith("my:") else data.item(ref)
        if item is None or not item.has(lang):
            continue
        rows.append({"ref": ref, "type": item.type, "text": item.text(lang)})
    return {
        "lang": lang,
        "count": len(rows),
        "by_type": {t: sum(1 for r in rows if r["type"] == t) for t in ("phrase", "word", "my")},
        "items": rows[:20],
    }
