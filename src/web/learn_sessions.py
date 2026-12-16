"""Learning sessions: a lesson, a review, a quiz, a unit test, a vocabulary topic, a placement
check, a dialogue role-play, the learner's own phrases, or free practice of chosen items.

A session is built once on the server (``learn_exercises``; deterministic for a seed), kept in
memory with its grading keys, answered one exercise at a time and finished once. Sessions are
not written to disk: after a server restart the client gets 404 and starts a new one (nothing
of the learner's progress is lost, each counted answer was saved when it was given).

What counts
-----------
* The first answer to an exercise is recorded (spaced repetition, skills, XP). Answering the
  same exercise again is graded and explained but not recorded, so the UI may re-ask what was
  wrong without inflating the numbers. Speaking is the exception: every spoken attempt is
  recorded (as "nói theo" always did) and the session keeps the best one.
* ``{"skip": true}`` marks an exercise skipped: nothing is recorded, it scores 0 in the session.
* A placement check records nothing at all; it only proposes where to start.
* ``finish`` closes the session: lesson stars / done, unit completion, unit test, role-play
  result, review counters, and the bonus XP of each. It is idempotent.
"""

from __future__ import annotations

import random
import threading
import time
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from src.web import learn_exercises as lx
from src.web.learn_scoring import stars_for

if TYPE_CHECKING:  # pragma: no cover
    from src.web.learn_adapter import LearnAdapter

MAX_SESSIONS = 24
EVENT_KEYS = ("new_achievements", "level_up", "goal_reached", "today")
REVIEW_BONUS_XP = 5
TITLES = {
    "review": "Ôn lại",
    "quiz": "Kiểm tra nhanh",
    "placement": "Kiểm tra đầu vào",
    "my": "Câu của tôi",
    "practice": "Luyện tập",
}
PRACTICE_KINDS = (*lx.CHOICE_KINDS, "order", "fill_choose", "fill_type", "dictation", "speak", "card")


class SessionGone(ValueError):
    """A learning session id the server no longer has (restart, or too many newer sessions)."""


def _count(body: dict[str, Any], default: int, lo: int, hi: int) -> int:
    raw = body.get("count")
    if raw is None or raw == "":
        return default
    try:
        if isinstance(raw, bool):
            raise ValueError
        return max(lo, min(hi, int(raw)))
    except (TypeError, ValueError):
        raise ValueError("count phải là một số nguyên.") from None


def _seed(raw: Any) -> int:
    if raw is None or raw == "":
        return random.SystemRandom().randrange(1, 2**31)
    try:
        if isinstance(raw, bool):
            raise ValueError
        return int(raw) % (2**31)
    except (TypeError, ValueError):
        raise ValueError("seed phải là một số nguyên.") from None


class Sessions:
    def __init__(self, learn: "LearnAdapter") -> None:
        self.learn = learn
        self._lock = threading.RLock()
        self._all: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._all.clear()

    # -- start ------------------------------------------------------------------
    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        learn = self.learn
        mode = str(body.get("mode") or "")
        if mode not in lx.MODES:
            raise ValueError("Chế độ học không hợp lệ (mode). Dùng: " + ", ".join(lx.MODES) + ".")
        lang = learn.check_lang(str(body.get("lang") or ""))
        meaning_pref = str(body.get("meaning_lang") or "en")
        if meaning_pref not in ("en", "zh", "ko"):
            raise ValueError("Ngôn ngữ của nghĩa (meaning_lang) phải là en, zh hoặc ko.")
        seed = _seed(body.get("seed"))
        skip = body.get("skip") or []
        if not isinstance(skip, list) or any(x not in lx.SKIPPABLE for x in skip):
            raise ValueError("skip phải là danh sách gồm: " + ", ".join(lx.SKIPPABLE) + ".")
        data = learn.data()
        status = learn.lang_status().get(lang, {})
        env = lx.Env(
            data=data,
            lang=lang,
            meaning_pref=meaning_pref,
            state=learn.progress.items(lang),
            my=learn.my_items(),
            tts=bool(status.get("speak")),
            asr=bool(status.get("listen")),
            skip=frozenset(skip),
        )
        rng = random.Random(f"{seed}|{mode}|{lang}")
        title, params, exercises, private = getattr(self, f"_build_{mode}")(env, body, rng)
        exercises = lx.number(exercises)
        if not any(ex["kind"] not in lx.UNGRADED for ex in exercises):
            raise ValueError(
                "Chưa tạo được bài tập cho lựa chọn này: nội dung của ngôn ngữ đang học chưa đủ, "
                "hoặc máy chưa có giọng đọc / nhận dạng cho ngôn ngữ đó."
            )
        sid = uuid.uuid4().hex[:16]
        session = {
            "id": sid,
            "mode": mode,
            "lang": lang,
            "meaning_lang": meaning_pref,
            "seed": seed,
            "title_vi": title,
            "params": params,
            "private": private,
            "created": time.time(),
            "profile": learn.progress.active_id,
            "content_version": data.version,
            "caps": {"tts": env.tts, "asr": env.asr, "skip": sorted(skip)},
            "exercises": exercises,
            "by_id": {ex["id"]: ex for ex in exercises},
            "xp": 0,
            "achievements": [],
            "finished": None,
            "lock": threading.Lock(),
        }
        with self._lock:
            self._all[sid] = session
            while len(self._all) > MAX_SESSIONS:
                self._all.popitem(last=False)
        return self._public(session)

    def _valid_refs(self, env: lx.Env) -> list[str]:
        refs = [*env.data.phrase_refs(), *env.data.word_refs(), *sorted(env.my)]
        return [r for r in refs if env.usable(env.item(r))]

    def _build_lesson(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        lesson = env.data.lesson(str(body.get("lesson_id") or ""))
        if lesson is None:
            raise ValueError(f"Không có bài {body.get('lesson_id')!r}.")
        size = str(body.get("size") or "normal")
        if size not in ("normal", "short"):
            raise ValueError("size phải là normal hoặc short.")
        exercises = lx.build_lesson(env, lesson["phrases"], rng, size=size)
        return lesson["vi"], {"lesson_id": lesson["id"], "unit_id": lesson.get("unit") or None, "size": size}, exercises, {}

    def _build_review(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        count = _count(body, 10, 3, 30)
        valid = self._valid_refs(env)
        due = self.learn.progress.due(env.lang, valid)
        refs, early = due[:count], False
        if not refs:
            seen = [(str(env.state[r].get("due", "")), int(env.state[r].get("last", 0)), r) for r in valid if r in env.state]
            refs, early = [r for _, _, r in sorted(seen)[:count]], True
        if not refs:
            raise ValueError("Chưa có gì để ôn. Hãy học một bài trước.")
        return TITLES["review"], {"count": len(refs), "due_total": len(due), "early": early}, lx.build_review(env, refs, rng), {}

    def _build_quiz(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        count = _count(body, 10, 5, 20)
        valid = set(self._valid_refs(env))
        seen = sorted((int(it.get("best", 0)), ref) for ref, it in env.state.items() if ref in valid)
        pool = [ref for _, ref in seen[:8]]
        for lesson in env.data.path_lessons():
            for ref in lesson["phrases"]:
                if ref in valid and ref not in pool:
                    pool.append(ref)
            if len(pool) >= max(14, count + 4):
                break
        picks = rng.sample(pool, k=min(count, len(pool)))
        return TITLES["quiz"], {"count": len(picks)}, lx.build_mixed(env, picks, rng), {}

    def _build_unit_test(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        unit = env.data.unit(str(body.get("unit_id") or ""))
        if unit is None:
            raise ValueError(f"Không có chương {body.get('unit_id')!r}.")
        refs: list[str] = []
        for lid in unit["lessons"]:
            lesson = env.data.lesson(lid)
            usable = [r for r in (lesson["phrases"] if lesson else []) if env.usable(env.item(r))]
            refs.extend(rng.sample(usable, k=min(2, len(usable))))
        if len(refs) > 16:
            refs = rng.sample(refs, k=16)
        return f"Kiểm tra chương · {unit['vi']}", {"unit_id": unit["id"]}, lx.build_mixed(env, refs, rng), {}

    def _build_vocab(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        if not env.data.words:
            raise ValueError("Chưa có dữ liệu từ vựng (data/phrasebook/vocab.json).")
        topic = env.data.topic(str(body.get("topic_id") or ""))
        if topic is None:
            raise ValueError(f"Không có chủ đề từ vựng {body.get('topic_id')!r}.")
        count = _count(body, 8, 3, 20)
        refs = [r for r in env.data.topic_words(topic["id"]) if env.usable(env.item(r))]
        fresh = [r for r in refs if env.is_new(r)]
        old = sorted((r for r in refs if not env.is_new(r)), key=lambda r: (int(env.state[r].get("last", 0)), int(env.state[r].get("box", 0)), r))
        chosen = (fresh + old)[:count]
        return f"Từ vựng · {topic['vi']}", {"topic_id": topic["id"], "count": len(chosen)}, lx.build_vocab(env, chosen, rng), {}

    def _build_placement(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        lessons = [{"id": x["id"], "vi": x["vi"], "unit": x.get("unit"), "phrases": list(x["phrases"])} for x in env.data.path_lessons()]
        if not lessons:
            raise ValueError("Chưa có bài học nào để kiểm tra đầu vào.")
        blocks = lx.placement_blocks(env.data.units, lessons)
        by_unit = any(len(b) > 1 for b in blocks)
        params = {"lessons": len(lessons), "steps": len(blocks), "by": "unit" if by_unit else "lesson"}
        return TITLES["placement"], params, lx.build_placement(env, lessons, rng, blocks), {"lessons": lessons, "blocks": blocks}

    def _build_roleplay(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        if not env.data.dialogues:
            raise ValueError("Chưa có dữ liệu hội thoại (data/phrasebook/dialogues.json).")
        dialogue = env.data.dialogue(str(body.get("dialogue_id") or ""))
        if dialogue is None:
            raise ValueError(f"Không có hội thoại {body.get('dialogue_id')!r}.")
        role = str(body.get("role") or "")
        if role not in ("staff", "patient"):
            raise ValueError("Chọn vai (role): staff (nhân viên y tế) hoặc patient (người bệnh).")
        reveal = str(body.get("reveal") or "full")
        if reveal not in ("full", "meaning"):
            raise ValueError("reveal phải là full hoặc meaning.")
        exercises = lx.build_roleplay(env, dialogue["turns"], role, rng, reveal=reveal)
        return f"Đóng vai · {dialogue['vi']}", {"dialogue_id": dialogue["id"], "role": role, "reveal": reveal}, exercises, {}

    def _build_my(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        count = _count(body, 10, 1, 30)
        mine = [r for r in reversed(list(env.my)) if env.usable(env.my[r])]  # newest first
        if not mine:
            raise ValueError("Sổ «Câu của tôi» chưa có câu nào cho ngôn ngữ này. Lưu câu từ màn hình Phiên dịch trước.")
        due = self.learn.progress.due(env.lang, mine)
        fresh = [r for r in mine if env.is_new(r)]
        rest = [r for r in mine if r not in due and r not in fresh]
        refs = (due + fresh + rest)[:count]
        if any(env.is_new(r) for r in refs):
            exercises = lx.build_lesson(env, refs, rng, size="short")
        else:
            exercises = lx.build_review(env, refs, rng)
        return TITLES["my"], {"count": len(refs)}, exercises, {}

    def _build_practice(self, env: lx.Env, body: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        raw = body.get("refs")
        if not isinstance(raw, list) or not raw or len(raw) > 30 or any(not isinstance(r, str) for r in raw):
            raise ValueError("refs phải là danh sách từ 1 đến 30 mục cần luyện.")
        refs: list[str] = []
        for ref in dict.fromkeys(raw):
            self.learn.item(ref)  # ValueError for an unknown item
            if env.usable(env.item(ref)):
                refs.append(ref)
        if not refs:
            raise ValueError("Các mục đã chọn chưa có bản của ngôn ngữ đang học.")
        kinds = body.get("kinds")
        if kinds is None:
            return TITLES["practice"], {"refs": refs}, lx.build_review(env, refs, rng), {}
        if not isinstance(kinds, list) or not kinds or any(k not in PRACTICE_KINDS for k in kinds):
            raise ValueError("kinds phải là danh sách gồm: " + ", ".join(PRACTICE_KINDS) + ".")
        exercises = []
        for ref in refs:
            item = env.item(ref)
            for kind in dict.fromkeys(kinds):
                ex = lx.make(kind, env, item, rng) if item is not None else None
                if ex is not None:
                    exercises.append(ex)
        return TITLES["practice"], {"refs": refs, "kinds": list(dict.fromkeys(kinds))}, exercises, {}

    # -- access -----------------------------------------------------------------
    def _session(self, sid: str) -> dict[str, Any]:
        with self._lock:
            session = self._all.get(str(sid))
        if session is None:
            raise SessionGone("Phiên học này không còn trên máy (ứng dụng đã khởi động lại hoặc phiên đã cũ). Hãy bắt đầu lại.")
        return session

    def _exercise(self, session: dict[str, Any], exercise_id: Any) -> dict[str, Any]:
        ex = session["by_id"].get(str(exercise_id or ""))
        if ex is None:
            raise ValueError("Không có bài tập này trong phiên học.")
        return ex

    def _check_open(self, session: dict[str, Any]) -> None:
        if session["finished"] is not None:
            raise ValueError("Phiên học này đã kết thúc.")
        if self.learn.progress.active_id != session["profile"]:
            raise ValueError("Phiên học này thuộc hồ sơ người học khác. Hãy bắt đầu lại.")

    def _public(self, session: dict[str, Any]) -> dict[str, Any]:
        exercises = []
        for ex in session["exercises"]:
            st = ex["state"]
            exercises.append({**ex["public"], "done": st["tries"] > 0, "skipped": bool(st["skipped"] and st["tries"] == 0), "verdict": st["verdict"] if st["tries"] else None})
        return {
            "id": session["id"],
            "mode": session["mode"],
            "lang": session["lang"],
            # The learner's own language: Vietnamese, or for learners of Vietnamese their choice.
            "meaning_lang": session["meaning_lang"] if session["lang"] == "vi" else "vi",
            "seed": session["seed"],
            "title_vi": session["title_vi"],
            "params": session["params"],
            "profile_id": session["profile"],
            "content_version": session["content_version"],
            "caps": session["caps"],
            "exercises": exercises,
            "state": lx.tally(session["exercises"]),
            "xp": session["xp"],
            "finished": session["finished"] is not None,
            "result": session["finished"],
            "simulated": self.learn.fake,
        }

    def get(self, sid: str) -> dict[str, Any]:
        session = self._session(sid)
        with session["lock"]:
            return self._public(session)

    def drop(self, sid: str) -> dict[str, Any]:
        with self._lock:
            found = self._all.pop(str(sid), None) is not None
        return {"ok": True, "dropped": found}

    # -- answer -----------------------------------------------------------------
    def answer(self, sid: str, exercise_id: Any, answer: Any) -> dict[str, Any]:
        learn = self.learn
        session = self._session(sid)
        ex = self._exercise(session, exercise_id)
        self._check_open(session)
        if answer is None:
            answer = {}
        if not isinstance(answer, dict):
            raise ValueError("answer phải là một đối tượng JSON.")
        base = {"session_id": session["id"], "exercise_id": ex["id"], "kind": ex["kind"]}
        if answer.get("skip") is True:
            with session["lock"]:
                if ex["state"]["tries"] == 0:
                    ex["state"]["skipped"] = True
                return {"ok": True, "skipped": True, **base, "session": lx.tally(session["exercises"]), "xp_gained": 0}
        attempt: dict[str, Any] | None = None
        if ex["kind"] == "speak":
            attempt = learn.attempt(
                session["lang"], ex["key"]["text"], roman=ex["key"]["roman"], ref=ex["refs"][0], alternatives=ex["key"].get("alt") or (),
            )
            if not attempt.get("ok"):
                # No speech / recogniser not ready: not an answer, the learner may try again.
                return {**attempt, **base, "session": lx.tally(session["exercises"])}
            graded = lx.grade_spoken(ex, attempt)
        else:
            graded = lx.grade(ex, answer, zh=learn.data().zh)
        with session["lock"]:
            self._check_open(session)
            info = lx.note_answer(ex, graded)
            xp = 0
            items: dict[str, Any] = {}
            events: dict[str, Any] = {"new_achievements": [], "level_up": None, "goal_reached": False, "today": None}
            if info["counted"] and graded["outcomes"]:
                rec = learn.progress.record_many(session["lang"], self._rows(ex, graded))
                xp = rec["xp_gained"]
                items = rec["items"]
                events = {k: rec[k] for k in EVENT_KEYS}
                session["xp"] += xp
                session["achievements"].extend(rec["new_achievements"])
            if events["today"] is None:
                events["today"] = learn.progress.today()
            out = {
                "ok": True,
                **base,
                "mode": ex["mode"],
                "verdict": graded["verdict"],
                "correct": graded["correct"],
                "score": graded["score"],
                "stars": stars_for(graded["score"]) if ex["kind"] in ("speak", "dictation") else None,
                "first_try": info["first_try"],
                "counted": info["counted"],
                "xp_gained": xp,
                "detail": graded["detail"],
                "solution": ex["solution"],
                "items": items,
                **events,
                "session": lx.tally(session["exercises"]),
                "simulated": learn.fake,
            }
            if attempt is not None:
                out["attempt"] = attempt.get("attempt")
                out["pace"] = attempt.get("pace")
            return out

    @staticmethod
    def _rows(ex: dict[str, Any], graded: dict[str, Any]) -> list[dict[str, Any]]:
        kind, mode = ex["kind"], ex["mode"]
        spoken = kind == "speak"
        total_xp = None if spoken else lx.xp_for(ex, graded)
        return [
            {
                "ref": o["ref"],
                "score": o["score"],
                "kind": kind,
                "skills": lx.skills_of(kind, mode),
                "production": lx.is_production(kind, mode),
                "speak": spoken,
                "xp": None if spoken else (total_xp if i == 0 else 0),
                "missed": o["missed"],
            }
            for i, o in enumerate(graded["outcomes"])
        ]

    def speak(self, sid: str, exercise_id: Any, *, slow: bool = False, part: str | None = None) -> dict[str, Any]:
        """Play an exercise's sound: the phrase to recognise / write / say, one item of a match
        (``part`` = its left id), or, once answered, the solution of any exercise."""
        session = self._session(sid)
        ex = self._exercise(session, exercise_id)
        if part:
            text = ex["parts"].get(str(part))
            if text is None:
                raise ValueError("Bài tập này không có phần âm thanh đó.")
        else:
            text = ex.get("speak_text")
            if not text and ex["state"]["tries"] > 0:
                text = ex["solution"].get("text")
            if not text:
                raise ValueError("Bài tập này không có âm thanh để nghe trước khi trả lời.")
        return self.learn.speak(text, session["lang"], slow=bool(slow))

    # -- finish -----------------------------------------------------------------
    def finish(self, sid: str) -> dict[str, Any]:
        learn = self.learn
        session = self._session(sid)
        with session["lock"]:
            if session["finished"] is not None:
                return session["finished"]
            self._check_open(session)
            t = lx.tally(session["exercises"])
            mode, lang, params = session["mode"], session["lang"], session["params"]
            result: dict[str, Any] = {
                "ok": True,
                "session_id": session["id"],
                "mode": mode,
                "lang": lang,
                "title_vi": session["title_vi"],
                "params": params,
                **{k: t[k] for k in ("total", "graded", "answered", "skipped", "correct", "pct", "completed", "perfect", "stars")},
                "passed": t["completed"] and t["pct"] >= lx.LESSON_PASS_PCT,
                "xp_answers": session["xp"],
                "xp_bonus": 0,
                "new_achievements": [],
                "level_up": None,
                "goal_reached": False,
            }
            rec: dict[str, Any] | None = None
            data = learn.data()
            if mode == "lesson" and t["completed"]:
                unit = data.unit_of(params["lesson_id"])
                rec = learn.progress.finish_lesson(
                    lang, params["lesson_id"], pct=t["pct"], stars=t["stars"], passed=result["passed"], perfect=t["perfect"],
                    unit_id=unit["id"] if unit else None, unit_lessons=unit["lessons"] if unit else (),
                )
                result.update(lesson={"id": params["lesson_id"], **rec["lesson"]}, first_time=rec["first_time"], unit_done=rec["unit_done"])
            elif mode == "unit_test" and t["completed"]:
                unit = data.unit(params["unit_id"])
                result["passed"] = t["pct"] >= lx.UNIT_TEST_PASS_PCT
                rec = learn.progress.finish_unit_test(
                    lang, params["unit_id"], pct=t["pct"], passed=result["passed"], unit_lessons=unit["lessons"] if unit else (),
                )
                result.update(unit={"id": params["unit_id"], **rec["unit"]}, tested_out=rec["tested_out"], unit_done=rec["unit_done"])
            elif mode == "roleplay":
                rec = learn.progress.record_dialogue(lang, params["dialogue_id"], params["role"], t["pct"], completed=t["completed"])
                result["dialogue"] = {"id": params["dialogue_id"], "role": params["role"], **rec["dialogue"]}
            elif mode == "placement":
                result["placement"] = lx.placement_result(session["exercises"], session["private"]["lessons"], session["private"]["blocks"])
                result["passed"] = None
                result["stars"] = None
            elif mode in ("review", "my", "vocab", "quiz") and t["completed"]:
                counter = {"review": "reviews", "my": "my_sessions", "vocab": "vocab_sessions", "quiz": "quizzes"}[mode]
                rec = learn.progress.award(lang, 0 if mode == "quiz" else REVIEW_BONUS_XP, counter=counter)
            if rec is not None:
                result["xp_bonus"] = rec["xp_gained"]
                for key in ("new_achievements", "level_up", "goal_reached"):
                    result[key] = rec[key]
            result["xp_total"] = result["xp_answers"] + result["xp_bonus"]
            result["today"] = learn.progress.today()
            result["session_achievements"] = [*session["achievements"], *result["new_achievements"]]
            review = []
            weak: list[str] = []
            for ex in session["exercises"]:
                if ex["kind"] in lx.UNGRADED:
                    continue
                st = ex["state"]
                sol = ex["solution"]
                review.append({
                    "id": ex["id"], "kind": ex["kind"], "mode": ex["mode"], "refs": list(ex["refs"]),
                    "text": sol.get("text"), "meaning": sol.get("meaning"),
                    "verdict": st["verdict"] if st["tries"] else ("skipped" if st["skipped"] else None),
                    "score": st["best"], "credit": st["credit"], "tries": st["tries"],
                })
                if st["credit"] < 1.0:
                    weak.extend(r for r in ex["refs"] if r not in weak)
            result["review"] = review
            result["weak_refs"] = weak
            session["finished"] = result
            return result
