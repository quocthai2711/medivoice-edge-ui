"""Learning progress for "Học câu cơ bản": profiles, spaced repetition, XP, streak, history.

One small JSON file on this laptop (``data/learn_progress/progress.json``, git-ignored; the
fake/demo backend writes ``fake_progress.json`` beside it). A server-side file rather than
browser localStorage because the app is opened at http://127.0.0.1:<port> in an Edge app window:
localStorage is per origin (a different MEDIVOICE_WEB_PORT would lose it) and per browser profile,
and a file can be inspected, reset and tested. Nothing here leaves the machine, no audio is kept
and the text the recogniser heard is never stored (only which expected words were missed).

File format, version 2
----------------------
``{"version": 2, "active": <profile id>, "order": [ids], "profiles": {id: profile}}``. Several
people share one clinic laptop, so every learner has a profile; all calls act on the active one.
A profile holds: ``xp``, ``goal_xp``, ``days`` (per day: xp, answers, correct, per skill, per
language), ``items`` (spaced-repetition state per ``"<lang>:<ref>"``), ``lessons`` / ``units``
(done, stars), ``skills`` and ``kinds`` (answers / correct per skill and exercise kind, per
language), ``counters``, ``achievements`` (id -> day), ``missed`` (expected words the learner
most often misses, per language), ``my`` (own saved phrases), ``start`` (placement), ``dialogues``.

Version 1 (one learner: ``{"version": 1, "xp", "days", "items", "lessons_done", "quiz"}``) is
migrated on first load: the v1 data becomes the profile "Mặc định" and the untouched v1 file is
copied once to ``progress.v1.bak.json`` before version 2 is written. A file that cannot be parsed
or has an unknown shape is never overwritten: it is moved aside to
``progress.corrupt-<time>.json`` and the app starts with an empty profile (``status()`` reports
it). Writes are atomic (temporary file + ``os.replace``) under one lock, so concurrent requests
cannot interleave; if the disk is full the previous file stays intact, progress continues in
memory and ``status()["save_error"]`` says so.

Spaced repetition (Leitner boxes, per target language and item; items are phrasebook phrases,
vocabulary words ``w:<id>`` and own phrases ``my:<id>``):
  box 0 -> due today, 1 -> +1 day, 2 -> +3 days, 3 -> +7 days, 4 -> +16 days.
  score >= 85 moves the item up one box (a first answer >= 85 starts in box 2);
  65..84 keeps the box (at least 1); below 65 drops it to box 0 (due again today).
Applied to every exercise kind with two additions that keep the long intervals honest:
  * an item moves up at most one box per day (answering it three times in one lesson is one
    success, not three);
  * recognition exercises (pick, match) cannot lift an item above box 2; boxes 3 and 4 are
    reached by producing the phrase (say it, order it, type it).
The review queue is every answered item that is due, weakest first.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import json
import os
import random
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from src.web.learn_achievements import BY_ID as ACH_BY_ID
from src.web.learn_achievements import level_for, listing as ach_listing, newly_unlocked, public as ach_public
from src.web.learn_scoring import stars_for

VERSION = 2
BOX_DAYS = (0, 1, 3, 7, 16)
RECOGNITION_MAX_BOX = 2
BOX_STRENGTH = (10, 35, 60, 80, 100)  # mastery % shown for an answered item, by box
DAILY_GOAL_XP = 100  # about one lesson
GOAL_MIN, GOAL_MAX = 10, 1000
LESSON_BONUS_XP = 20
PERFECT_BONUS_XP = 5
QUIZ_CORRECT_XP = 5
REVIEW_LIMIT = 8
QUIZ_LEN = 5
LANGS = ("en", "zh", "ko", "vi")
SKILLS = ("listen", "speak", "read", "write")
PASS_SCORE = 85
LEARNED_SCORE = 65
MAX_PROFILES = 12
MAX_MY = 300
MAX_MISSED = 200
KEEP_DAYS = 730
NAME_MAX = 40
COLORS = 8
DEFAULT_PROFILE_ID = "default"
DEFAULT_PROFILE_NAME = "Mặc định"
EXPORT_FORMAT = "medivoice-learn-profile"

_ITEM_KEY = re.compile(r"^(en|zh|ko|vi):[^\s:][^\n]{0,95}$")
_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


def _empty() -> dict[str, Any]:
    """The v1 shape (kept for callers and tests that build a v1 file)."""
    return {"version": 1, "xp": 0, "days": {}, "items": {}, "lessons_done": {}, "quiz": {}}


def _learning() -> dict[str, Any]:
    return {
        "xp": 0, "days": {}, "items": {}, "lessons": {}, "units": {}, "quiz": {}, "skills": {}, "kinds": {},
        "counters": {}, "achievements": {}, "missed": {}, "my": [], "start": {}, "dialogues": {}, "langs": {},
    }


def _new_profile(pid: str, name: str, day: str, *, color: int = 0, goal: int = DAILY_GOAL_XP) -> dict[str, Any]:
    return {"id": pid, "name": name, "color": color, "created": day, "goal_xp": goal, **_learning()}


# --------------------------------------------------------------------------- sanitising
def _int(value: Any, lo: int, hi: int, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return default
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def _date(value: Any) -> str | None:
    try:
        return _dt.date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def _pair(value: Any) -> list[int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        n = _int(value[0], 0, 10**9)
        return [n, _int(value[1], 0, n)]
    return [0, 0]


def clean_name(name: Any) -> str:
    text = " ".join(str(name or "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:NAME_MAX].strip()


def _clean_card(raw: Any, today: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("texts"), dict):
        return None
    texts = {k: " ".join(str(v).split())[:400] for k, v in raw["texts"].items() if k in LANGS and str(v).strip()}
    if len(texts) < 2 or not _ID.match(str(raw.get("id", ""))):
        return None
    src = raw.get("source_lang") if raw.get("source_lang") in texts else next(iter(texts))
    tgt = raw.get("target_lang") if raw.get("target_lang") in texts and raw.get("target_lang") != src else next(k for k in texts if k != src)
    card = {
        "id": str(raw["id"]),
        "created": _date(raw.get("created")) or today,
        "texts": texts,
        "source_lang": src,
        "target_lang": tgt,
        "advisory": bool(raw.get("advisory", False)),
    }
    if isinstance(raw.get("reasons"), list):
        card["reasons"] = [str(x)[:200] for x in raw["reasons"][:6]]
    return card


def sanitize_profile(raw: Any, pid: str, today: str, *, name: str | None = None) -> dict[str, Any]:
    """A profile with exactly the fields this version knows, every value type- and range-checked.
    Used when loading the file, migrating v1 and importing: bad entries are dropped, not fatal."""
    raw = raw if isinstance(raw, dict) else {}
    p = _new_profile(
        pid,
        clean_name(name if name is not None else raw.get("name")) or DEFAULT_PROFILE_NAME,
        _date(raw.get("created")) or today,
        color=_int(raw.get("color"), 0, COLORS - 1),
        goal=_int(raw.get("goal_xp"), GOAL_MIN, GOAL_MAX, DAILY_GOAL_XP),
    )
    p["xp"] = _int(raw.get("xp"), 0, 10**9)
    for day, val in (raw.get("days") or {}).items() if isinstance(raw.get("days"), dict) else ():
        d = _date(day)
        if d is None:
            continue
        if not isinstance(val, dict):
            val = {"xp": val}
        entry: dict[str, Any] = {"xp": _int(val.get("xp"), 0, 10**7)}
        n = _int(val.get("n"), 0, 10**6)
        if n:
            entry["n"] = n
            entry["ok"] = _int(val.get("ok"), 0, n)
        if isinstance(val.get("l"), dict):
            langs = {k: _int(v, 0, 10**7) for k, v in val["l"].items() if k in LANGS}
            if langs:
                entry["l"] = langs
        if isinstance(val.get("sk"), dict):
            sk = {k: _pair(v) for k, v in val["sk"].items() if k in SKILLS}
            if sk:
                entry["sk"] = sk
        if entry["xp"] or n:
            p["days"][d] = entry
    for key, it in (raw.get("items") or {}).items() if isinstance(raw.get("items"), dict) else ():
        if not isinstance(key, str) or not _ITEM_KEY.match(key) or not isinstance(it, dict):
            continue
        item: dict[str, Any] = {
            "best": _int(it.get("best"), 0, 100),
            "last": _int(it.get("last"), 0, 100),
            "attempts": _int(it.get("attempts"), 0, 10**6),
            "box": _int(it.get("box"), 0, len(BOX_DAYS) - 1),
            "due": _date(it.get("due")) or today,
            "stars": _int(it.get("stars"), 0, 3),
        }
        for opt in ("seen", "day", "up"):
            got = _date(it.get(opt)) if it.get(opt) else None
            if got:
                item[opt] = got
        if _int(it.get("ok"), 0, 10**6):
            item["ok"] = _int(it.get("ok"), 0, 10**6)
        p["items"][key] = item
    for key, rec in (raw.get("lessons") or {}).items() if isinstance(raw.get("lessons"), dict) else ():
        if not isinstance(key, str) or not _ITEM_KEY.match(key):
            continue
        rec = rec if isinstance(rec, dict) else {"done": rec}
        entry = {"stars": _int(rec.get("stars"), 0, 3), "best": _int(rec.get("best"), 0, 100), "runs": _int(rec.get("runs"), 0, 10**6)}
        if rec.get("done") and _date(rec["done"]):
            entry["done"] = _date(rec["done"])
            entry["via"] = str(rec.get("via") or "session")[:12]
        p["lessons"][key] = entry
    for key, rec in (raw.get("units") or {}).items() if isinstance(raw.get("units"), dict) else ():
        if not isinstance(key, str) or not _ITEM_KEY.match(key) or not isinstance(rec, dict):
            continue
        entry = {"test_best": _int(rec.get("test_best"), 0, 100)}
        for opt in ("done", "test_passed"):
            if rec.get(opt) and _date(rec[opt]):
                entry[opt] = _date(rec[opt])
        p["units"][key] = entry
    for lang, q in (raw.get("quiz") or {}).items() if isinstance(raw.get("quiz"), dict) else ():
        if lang in LANGS and isinstance(q, dict):
            answered = _int(q.get("answered"), 0, 10**7)
            p["quiz"][lang] = {"answered": answered, "correct": _int(q.get("correct"), 0, answered)}
    for field in ("skills", "kinds"):
        for lang, table in (raw.get(field) or {}).items() if isinstance(raw.get(field), dict) else ():
            if lang in LANGS and isinstance(table, dict):
                clean = {str(k)[:24]: _pair(v) for k, v in table.items() if field == "kinds" or k in SKILLS}
                if clean:
                    p[field][lang] = clean
    if isinstance(raw.get("counters"), dict):
        p["counters"] = {str(k)[:24]: _int(v, 0, 10**9) for k, v in raw["counters"].items()}
    if isinstance(raw.get("achievements"), dict):
        p["achievements"] = {k: _date(v) or today for k, v in raw["achievements"].items() if k in ACH_BY_ID}
    for lang, table in (raw.get("missed") or {}).items() if isinstance(raw.get("missed"), dict) else ():
        if lang in LANGS and isinstance(table, dict):
            clean = {}
            for tok, val in list(table.items())[: MAX_MISSED * 2]:
                if isinstance(val, (list, tuple)) and len(val) == 2 and str(tok).strip():
                    clean[str(tok)[:40]] = [_int(val[0], 1, 10**6, 1), _date(val[1]) or today]
            if clean:
                p["missed"][lang] = clean
    seen_cards: set[str] = set()
    for raw_card in (raw.get("my") or [])[:MAX_MY] if isinstance(raw.get("my"), list) else ():
        card = _clean_card(raw_card, today)
        if card and card["id"] not in seen_cards:
            seen_cards.add(card["id"])
            p["my"].append(card)
    if isinstance(raw.get("start"), dict):
        p["start"] = {k: str(v)[:80] for k, v in raw["start"].items() if k in LANGS and v}
    for key, rec in (raw.get("dialogues") or {}).items() if isinstance(raw.get("dialogues"), dict) else ():
        if isinstance(key, str) and _ITEM_KEY.match(key) and isinstance(rec, dict):
            p["dialogues"][key] = {"best": _int(rec.get("best"), 0, 100), "runs": _int(rec.get("runs"), 0, 10**6), "day": _date(rec.get("day")) or today}
    if isinstance(raw.get("langs"), dict):
        p["langs"] = {k: _date(v) or today for k, v in raw["langs"].items() if k in LANGS}
    for key in p["items"]:
        p["langs"].setdefault(key.partition(":")[0], p["created"])
    return p


def v1_to_profile(v1: dict[str, Any], today: str, *, pid: str = DEFAULT_PROFILE_ID, name: str = DEFAULT_PROFILE_NAME) -> dict[str, Any]:
    """The single learner of a version-1 file as a version-2 profile."""
    days = v1.get("days") if isinstance(v1.get("days"), dict) else {}
    first = min((d for d in (_date(k) for k in days) if d), default=today)
    raw = {
        "name": name,
        "created": first,
        "xp": v1.get("xp"),
        "days": {k: {"xp": v} for k, v in days.items()},
        "items": v1.get("items"),
        "lessons": {k: {"done": v, "via": "v1"} for k, v in (v1.get("lessons_done") or {}).items()}
        if isinstance(v1.get("lessons_done"), dict) else {},
        "quiz": v1.get("quiz"),
    }
    return sanitize_profile(raw, pid, today, name=name)


class ProgressStore:
    def __init__(self, path: Path, *, today: Callable[[], _dt.date] | None = None) -> None:
        self.path = Path(path)
        self._today = today or _dt.date.today
        self._lock = threading.RLock()
        self.save_error = ""
        self.recovered: dict[str, str] | None = None  # a corrupt file that was moved aside
        self.migrated_from_v1 = False
        self._pending_backup: bytes | None = None
        self._save_blocked = ""
        self._data = self._load()

    # -- file -------------------------------------------------------------------
    @property
    def backup_path(self) -> Path:
        return self.path.with_name(self.path.stem + ".v1.bak.json")

    def _fresh(self) -> dict[str, Any]:
        day = self._day()
        return {
            "version": VERSION,
            "active": DEFAULT_PROFILE_ID,
            "order": [DEFAULT_PROFILE_ID],
            "profiles": {DEFAULT_PROFILE_ID: _new_profile(DEFAULT_PROFILE_ID, DEFAULT_PROFILE_NAME, day)},
        }

    def _set_aside(self, reason: str) -> None:
        """Keep an unreadable file under another name instead of overwriting it."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self.path.with_name(f"{self.path.stem}.corrupt-{stamp}.json")
        try:
            os.replace(self.path, target)
            self.recovered = {"file": target.name, "reason": reason}
        except OSError as exc:
            # Could not move it: never write over it in this run.
            self._save_blocked = f"Không ghi đè file tiến độ bị lỗi ({self.path.name}): {exc}"
            self.recovered = {"file": self.path.name, "reason": reason}

    def _load(self) -> dict[str, Any]:
        try:
            raw_bytes = self.path.read_bytes()
        except FileNotFoundError:
            return self._fresh()
        except OSError as exc:
            self._save_blocked = f"Không đọc được file tiến độ ({self.path.name}): {exc}"
            self.recovered = {"file": self.path.name, "reason": "unreadable"}
            return self._fresh()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._set_aside("invalid_json")
            return self._fresh()
        today = self._day()
        if isinstance(data, dict) and data.get("version") == 1:
            profile = v1_to_profile(data, today)
            profile["achievements"] = {a: today for a in newly_unlocked(self._facts(profile), {})}
            self.migrated_from_v1 = True
            self._pending_backup = raw_bytes
            out = self._fresh()
            out["profiles"] = {DEFAULT_PROFILE_ID: profile}
            self._data = out
            self._save()
            return out
        if isinstance(data, dict) and data.get("version") == VERSION and isinstance(data.get("profiles"), dict):
            profiles = {}
            for pid, raw in data["profiles"].items():
                if isinstance(pid, str) and _ID.match(pid) and isinstance(raw, dict) and len(profiles) < MAX_PROFILES:
                    profiles[pid] = sanitize_profile(raw, pid, today)
            if profiles:
                order = [p for p in data.get("order", []) if p in profiles] if isinstance(data.get("order"), list) else []
                order += [p for p in profiles if p not in order]
                active = data.get("active") if data.get("active") in profiles else order[0]
                return {"version": VERSION, "active": active, "order": order, "profiles": profiles}
        self._set_aside("unknown_format")
        return self._fresh()

    def _save(self) -> bool:
        if self._save_blocked:
            self.save_error = self._save_blocked
            return False
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._pending_backup is not None:
                if not self.backup_path.exists():
                    btmp = self.backup_path.with_name(self.backup_path.name + ".tmp")
                    btmp.write_bytes(self._pending_backup)
                    os.replace(btmp, self.backup_path)
                self._pending_backup = None
            payload = json.dumps(self._data, ensure_ascii=False, separators=(",", ":"))
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(6):
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:  # Windows: a scanner holds the file for a moment
                    if attempt == 5:
                        raise
                    time.sleep(0.03)
            self.save_error = ""
            return True
        except OSError as exc:
            self.save_error = f"Chưa lưu được tiến độ học ({type(exc).__name__}). Kiểm tra dung lượng ổ đĩa."
            try:
                tmp.unlink()
            except OSError:
                pass
            return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "file": self.path.name,
                "version": VERSION,
                "saved": not self.save_error,
                "save_error": self.save_error,
                "recovered": dict(self.recovered) if self.recovered else None,
                "migrated_from_v1": self.migrated_from_v1,
                "backup": self.backup_path.name if self.backup_path.exists() else None,
            }

    # -- helpers ----------------------------------------------------------------
    def _day(self, offset: int = 0) -> str:
        return (self._today() + _dt.timedelta(days=offset)).isoformat()

    def day(self, offset: int = 0) -> str:
        """Today (plus ``offset`` days) as the store's clock sees it, ISO format."""
        return self._day(offset)

    def set_clock(self, today: Callable[[], _dt.date] | None) -> None:
        """Replace the date source (tests, demo data)."""
        with self._lock:
            self._today = today or _dt.date.today

    @contextlib.contextmanager
    def at(self, day: _dt.date) -> Iterator[None]:
        """Pretend it is ``day`` inside the block (demo data in fake mode, tests). Holds the lock."""
        with self._lock:
            real = self._today
            self._today = lambda: day
            try:
                yield
            finally:
                self._today = real

    @property
    def active_id(self) -> str:
        return str(self._data["active"])

    def today(self) -> dict[str, Any]:
        """Today's numbers of the active learner (the ``today`` block of every recorded answer)."""
        with self._lock:
            p = self._p()
            return {"xp": self._today_xp(p), "goal_xp": int(p["goal_xp"]), "streak": self._streak(p), "total_xp": int(p["xp"])}

    def _p(self, profile_id: str | None = None) -> dict[str, Any]:
        pid = profile_id or self._data["active"]
        try:
            return self._data["profiles"][pid]
        except KeyError:
            raise ValueError("Không tìm thấy hồ sơ người học này.") from None

    def _streak(self, p: dict[str, Any]) -> int:
        """Consecutive days with any XP, ending today (or yesterday if today has none yet)."""
        days = p.get("days", {})
        d = self._today()
        if not days.get(d.isoformat(), {}).get("xp"):
            d -= _dt.timedelta(days=1)
        n = 0
        while days.get(d.isoformat(), {}).get("xp"):
            n += 1
            d -= _dt.timedelta(days=1)
        return n

    def streak(self) -> int:
        with self._lock:
            return self._streak(self._p())

    def _today_xp(self, p: dict[str, Any]) -> int:
        return int(p["days"].get(self._day(), {}).get("xp", 0))

    def _add_xp(self, p: dict[str, Any], xp: int, lang: str | None = None) -> None:
        if xp <= 0:
            return
        goal = int(p.get("goal_xp", DAILY_GOAL_XP))
        entry = p["days"].setdefault(self._day(), {"xp": 0})
        before = int(entry.get("xp", 0))
        entry["xp"] = before + xp
        if lang in LANGS:
            by = entry.setdefault("l", {})
            by[lang] = int(by.get(lang, 0)) + xp
        p["xp"] = int(p.get("xp", 0)) + xp
        counters = p["counters"]
        if before < goal <= before + xp:
            counters["goal_days"] = int(counters.get("goal_days", 0)) + 1
        counters["best_streak"] = max(int(counters.get("best_streak", 0)), self._streak(p))
        if len(p["days"]) > KEEP_DAYS:
            for old in sorted(p["days"])[: len(p["days"]) - KEEP_DAYS]:
                del p["days"][old]

    def _count_answer(self, p: dict[str, Any], lang: str, skills: Iterable[str], kind: str, passed: bool) -> None:
        entry = p["days"].setdefault(self._day(), {"xp": 0})
        entry["n"] = int(entry.get("n", 0)) + 1
        entry["ok"] = int(entry.get("ok", 0)) + (1 if passed else 0)
        day_sk = entry.setdefault("sk", {})
        lang_sk = p["skills"].setdefault(lang, {})
        for skill in skills:
            if skill not in SKILLS:
                continue
            for table in (day_sk, lang_sk):
                pair = table.setdefault(skill, [0, 0])
                pair[0] += 1
                pair[1] += 1 if passed else 0
        pair = p["kinds"].setdefault(lang, {}).setdefault(kind, [0, 0])
        pair[0] += 1
        pair[1] += 1 if passed else 0
        p["langs"].setdefault(lang, self._day())

    @staticmethod
    def _facts(p: dict[str, Any]) -> dict[str, int]:
        c = p.get("counters", {})
        phrases = words = 0
        for key, it in p.get("items", {}).items():
            if int(it.get("best", 0)) < LEARNED_SCORE:
                continue
            ref = key.partition(":")[2]
            if ref.startswith("w:"):
                words += 1
            elif not ref.startswith("my:"):
                phrases += 1
        langs = p.get("langs", {})
        facts = {
            "lessons": sum(1 for rec in p.get("lessons", {}).values() if rec.get("done")),
            "perfect_lessons": int(c.get("perfect", 0)),
            "units": sum(1 for rec in p.get("units", {}).values() if rec.get("done")),
            "best_streak": int(c.get("best_streak", 0)),
            "phrases": phrases,
            "words": words,
            "dictations": int(c.get("dictations", 0)),
            "roleplays": int(c.get("roleplays", 0)),
            "reviews": int(c.get("reviews", 0)),
            "speak_good": int(c.get("speak_good", 0)),
            "goal_days": int(c.get("goal_days", 0)),
            "my_phrases": max(len(p.get("my", [])), int(c.get("my_saved", 0))),
            "xp": int(p.get("xp", 0)),
            "languages": len(langs),
        }
        for lang in LANGS:
            facts[f"lang_{lang}"] = 1 if lang in langs else 0
        return facts

    def _begin(self, p: dict[str, Any]) -> dict[str, Any]:
        return {"level": level_for(p["xp"])["level"], "goal": self._today_xp(p) >= int(p["goal_xp"])}

    def _end(self, p: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
        """What this call changed for the learner: new achievements, a new level, goal reached."""
        today = self._day()
        fresh = newly_unlocked(self._facts(p), p["achievements"])
        for ach in fresh:
            p["achievements"][ach] = today
        level = level_for(p["xp"])
        return {
            "new_achievements": [ach_public(a, today) for a in fresh],
            "level_up": level if level["level"] > before["level"] else None,
            "goal_reached": (not before["goal"]) and self._today_xp(p) >= int(p["goal_xp"]),
            "today": {"xp": self._today_xp(p), "goal_xp": int(p["goal_xp"]), "streak": self._streak(p), "total_xp": int(p["xp"])},
        }

    # -- events -----------------------------------------------------------------
    def record(
        self,
        lang: str,
        ref: str,
        score: int,
        *,
        kind: str = "speak",
        skills: Iterable[str] = ("speak",),
        production: bool = True,
        speak: bool = False,
        xp: int | None = None,
        missed: Iterable[str] = (),
    ) -> dict[str, Any]:
        """One graded answer about one item, from any exercise kind.

        ``speak`` marks a spoken attempt (the only kind that earns the item's stars);
        ``production`` says whether the learner produced the phrase (may reach boxes 3-4);
        ``xp`` is decided by the exercise engine (``None``: the spoken-attempt rule: trying earns
        2, each new best star 5, a 3-star attempt 3 more); ``missed`` are expected words the
        learner got wrong (kept as counts per language)."""
        with self._lock:
            p = self._p()
            before = self._begin(p)
            out = self._apply(p, lang, ref, score, kind=kind, skills=skills, production=production, speak=speak, xp=xp, missed=missed)
            out.update(self._end(p, before))
            self._save()
            return out

    def record_many(self, lang: str, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Several graded answers from one exercise (match pairs) in one write. Each row holds the
        arguments of ``record`` (``ref``, ``score`` and the keyword options). Returns the summed
        ``xp_gained``, the items by ref and the events of the whole batch."""
        with self._lock:
            p = self._p()
            before = self._begin(p)
            xp = 0
            items: dict[str, Any] = {}
            new_best = False
            for row in rows:
                row = dict(row)
                got = self._apply(p, lang, str(row.pop("ref")), int(row.pop("score")), **row)
                xp += got["xp_gained"]
                items[got["ref"]] = got["item"]
                new_best = new_best or got["new_best"]
            out = {"xp_gained": xp, "items": items, "new_best": new_best, **self._end(p, before)}
            self._save()
            return out

    def _apply(
        self,
        p: dict[str, Any],
        lang: str,
        ref: str,
        score: int,
        *,
        kind: str = "speak",
        skills: Iterable[str] = ("speak",),
        production: bool = True,
        speak: bool = False,
        xp: int | None = None,
        missed: Iterable[str] = (),
    ) -> dict[str, Any]:
        score = max(0, min(100, int(score)))
        stars = stars_for(score)
        today = self._day()
        key = f"{lang}:{ref}"
        items = p["items"]
        it = items.get(key)
        first = it is None
        it = it or {"best": 0, "last": 0, "attempts": 0, "box": 0, "due": today, "stars": 0}
        prev_stars = int(it.get("stars", 0))
        it["attempts"] = int(it["attempts"]) + 1
        it["last"] = score
        it["best"] = max(int(it["best"]), score)
        if speak:
            it["stars"] = max(prev_stars, stars)
        old_box = box = int(it.get("box", 0))
        if score >= PASS_SCORE:
            it["ok"] = int(it.get("ok", 0)) + 1
            if first:
                box = 2
            elif it.get("up") != today:
                box = min(box + 1, len(BOX_DAYS) - 1)
            if not production:
                box = max(old_box, min(box, RECOGNITION_MAX_BOX))
            if first or box > old_box:
                it["up"] = today
        elif score >= LEARNED_SCORE:
            box = max(box, 1)
        else:
            box = 0
        it["box"] = box
        it["due"] = self._day(BOX_DAYS[box])
        it["day"] = today
        it.setdefault("seen", today)
        items[key] = it
        if xp is None:
            # Trying earns a little; a new best star earns more (no farming by repetition).
            xp = 2 + 5 * max(0, it["stars"] - prev_stars) + (3 if stars == 3 else 0)
        xp = max(0, int(xp))
        self._count_answer(p, lang, skills, kind, score >= PASS_SCORE)
        counters = p["counters"]
        if score >= PASS_SCORE and kind == "dictation":
            counters["dictations"] = int(counters.get("dictations", 0)) + 1
        if score >= PASS_SCORE and speak:
            counters["speak_good"] = int(counters.get("speak_good", 0)) + 1
        self._note_missed(p, lang, missed)
        self._add_xp(p, xp, lang)
        return {"ref": ref, "xp_gained": xp, "item": dict(it), "new_best": it["stars"] > prev_stars, "first": first}

    def record_attempt(self, lang: str, phrase_id: str, score: int, *, missed: Iterable[str] = ()) -> dict[str, Any]:
        """One scored "nói theo" attempt. Returns xp gained and the phrase's new state."""
        return self.record(lang, phrase_id, score, kind="speak", skills=("speak",), production=True, speak=True, missed=missed)

    def _note_missed(self, p: dict[str, Any], lang: str, tokens: Iterable[str]) -> None:
        table = p["missed"].setdefault(lang, {})
        today = self._day()
        for tok in tokens:
            tok = str(tok).strip()[:40]
            if not tok:
                continue
            if tok != "I" and tok[:1].isupper() and tok[1:] == tok[1:].lower():
                tok = tok[:1].lower() + tok[1:]  # "Here" at the start of a sentence is the word "here"
            cur = table.get(tok)
            table[tok] = [int(cur[0]) + 1 if cur else 1, today]
        if len(table) > MAX_MISSED:
            # Keep the most frequent; among equals the most recent.
            rows = sorted(table.items(), key=lambda kv: kv[1][1], reverse=True)
            rows.sort(key=lambda kv: -kv[1][0])
            p["missed"][lang] = dict(rows[:MAX_MISSED])
        if not table:
            p["missed"].pop(lang, None)

    def award(self, lang: str | None, xp: int, *, counter: str | None = None) -> dict[str, Any]:
        """XP that is not tied to one item (a finished review, a role-play) and/or a counter."""
        with self._lock:
            p = self._p()
            before = self._begin(p)
            if counter:
                p["counters"][counter] = int(p["counters"].get(counter, 0)) + 1
            self._add_xp(p, max(0, int(xp)), lang)
            out = {"xp_gained": max(0, int(xp)), **self._end(p, before)}
            self._save()
            return out

    def record_quiz_answer(self, lang: str, phrase_id: str, correct: bool) -> dict[str, Any]:
        with self._lock:
            p = self._p()
            before = self._begin(p)
            xp = QUIZ_CORRECT_XP if correct else 0
            self._add_xp(p, xp, lang)
            q = p["quiz"].setdefault(lang, {"answered": 0, "correct": 0})
            q["answered"] += 1
            q["correct"] += 1 if correct else 0
            p["langs"].setdefault(lang, self._day())
            if not correct:
                # A missed meaning comes back in "Ôn lại" today.
                items = p["items"]
                it = items.get(f"{lang}:{phrase_id}") or {
                    "best": 0, "last": 0, "attempts": 0, "box": 0, "due": self._day(), "stars": 0,
                }
                it["box"] = 0
                it["due"] = self._day()
                items[f"{lang}:{phrase_id}"] = it
            out = {"xp_gained": xp, **self._end(p, before)}
            self._save()
            return out

    def complete_lesson(self, lang: str, lesson_id: str, phrase_ids: list[str]) -> dict[str, Any]:
        """Mark a lesson done when every phrase has at least one star. Bonus XP once."""
        with self._lock:
            p = self._p()
            items = p["items"]
            missing = [x for x in phrase_ids if int(items.get(f"{lang}:{x}", {}).get("stars", 0)) < 1]
            if missing:
                return {"ok": False, "missing": missing, "xp_gained": 0}
            before = self._begin(p)
            rec = p["lessons"].setdefault(f"{lang}:{lesson_id}", {"stars": 0, "best": 0, "runs": 0})
            xp = 0
            if not rec.get("done"):
                rec["done"] = self._day()
                rec["via"] = "stars"
                xp = LESSON_BONUS_XP
                self._add_xp(p, xp, lang)
            out = {"ok": True, "missing": [], "xp_gained": xp, **self._end(p, before)}
            self._save()
            return out

    def finish_lesson(
        self,
        lang: str,
        lesson_id: str,
        *,
        pct: int,
        stars: int,
        passed: bool,
        perfect: bool = False,
        unit_id: str | None = None,
        unit_lessons: Iterable[str] = (),
    ) -> dict[str, Any]:
        """A lesson session ended: keep the best result, mark it done when passed (bonus XP the
        first time), count a perfect run and mark the unit done once all its lessons are."""
        with self._lock:
            p = self._p()
            before = self._begin(p)
            today = self._day()
            rec = p["lessons"].setdefault(f"{lang}:{lesson_id}", {"stars": 0, "best": 0, "runs": 0})
            rec["runs"] = int(rec.get("runs", 0)) + 1
            rec["best"] = max(int(rec.get("best", 0)), _int(pct, 0, 100))
            rec["stars"] = max(int(rec.get("stars", 0)), _int(stars, 0, 3) if passed else 0)
            xp = 0
            first_time = False
            if passed and not rec.get("done"):
                rec["done"] = today
                rec["via"] = "session"
                first_time = True
                xp += LESSON_BONUS_XP
            if passed and perfect:
                p["counters"]["perfect"] = int(p["counters"].get("perfect", 0)) + 1
                xp += PERFECT_BONUS_XP
            unit_done_now = False
            if unit_id and passed:
                lessons = list(unit_lessons)
                if lessons and all(p["lessons"].get(f"{lang}:{x}", {}).get("done") for x in lessons):
                    urec = p["units"].setdefault(f"{lang}:{unit_id}", {"test_best": 0})
                    if not urec.get("done"):
                        urec["done"] = today
                        unit_done_now = True
            self._add_xp(p, xp, lang)
            out = {
                "ok": bool(passed), "xp_gained": xp, "first_time": first_time, "unit_done": unit_done_now,
                "lesson": dict(rec), **self._end(p, before),
            }
            self._save()
            return out

    def finish_unit_test(self, lang: str, unit_id: str, *, pct: int, passed: bool, unit_lessons: Iterable[str] = ()) -> dict[str, Any]:
        """A unit test ended. Passing it also marks the unit's unfinished lessons done ("test
        out"); those keep 0 stars until the lesson itself is done."""
        with self._lock:
            p = self._p()
            before = self._begin(p)
            today = self._day()
            urec = p["units"].setdefault(f"{lang}:{unit_id}", {"test_best": 0})
            urec["test_best"] = max(int(urec.get("test_best", 0)), _int(pct, 0, 100))
            tested_out: list[str] = []
            xp = 0
            if passed:
                first_pass = not urec.get("test_passed")
                urec.setdefault("test_passed", today)
                for lid in unit_lessons:
                    rec = p["lessons"].setdefault(f"{lang}:{lid}", {"stars": 0, "best": 0, "runs": 0})
                    if not rec.get("done"):
                        rec["done"] = today
                        rec["via"] = "test"
                        tested_out.append(lid)
                unit_done_now = not urec.get("done")
                urec.setdefault("done", today)
                xp = LESSON_BONUS_XP if first_pass else 0
            else:
                unit_done_now = False
            self._add_xp(p, xp, lang)
            out = {
                "ok": bool(passed), "xp_gained": xp, "tested_out": tested_out, "unit_done": unit_done_now,
                "unit": dict(urec), **self._end(p, before),
            }
            self._save()
            return out

    def record_dialogue(self, lang: str, dialogue_id: str, role: str, pct: int, *, completed: bool) -> dict[str, Any]:
        with self._lock:
            p = self._p()
            before = self._begin(p)
            rec = p["dialogues"].setdefault(f"{lang}:{dialogue_id}|{role}", {"best": 0, "runs": 0, "day": self._day()})
            rec["runs"] = int(rec.get("runs", 0)) + 1
            rec["best"] = max(int(rec.get("best", 0)), _int(pct, 0, 100))
            rec["day"] = self._day()
            xp = 0
            if completed:
                p["counters"]["roleplays"] = int(p["counters"].get("roleplays", 0)) + 1
                xp = 10
            self._add_xp(p, xp, lang)
            out = {"xp_gained": xp, "dialogue": dict(rec), **self._end(p, before)}
            self._save()
            return out

    # -- settings ---------------------------------------------------------------
    def set_goal(self, goal_xp: Any) -> int:
        try:
            if isinstance(goal_xp, bool):
                raise ValueError
            goal = int(goal_xp)
        except (TypeError, ValueError):
            raise ValueError("Mục tiêu mỗi ngày phải là một số XP.") from None
        if not GOAL_MIN <= goal <= GOAL_MAX:
            raise ValueError(f"Mục tiêu mỗi ngày phải từ {GOAL_MIN} đến {GOAL_MAX} XP.")
        with self._lock:
            self._p()["goal_xp"] = goal
            self._save()
            return goal

    def set_start(self, lang: str, lesson_id: str | None) -> None:
        with self._lock:
            p = self._p()
            if lesson_id:
                p["start"][lang] = str(lesson_id)
            else:
                p["start"].pop(lang, None)
            self._save()

    def reset(self) -> None:
        """Erase the active learner's progress (name, colour and daily goal stay)."""
        with self._lock:
            p = self._p()
            p.update(copy.deepcopy(_learning()))
            self._save()

    # -- profiles ---------------------------------------------------------------
    def _profile_view(self, p: dict[str, Any]) -> dict[str, Any]:
        last = max(p["days"], default=None)
        return {
            "id": p["id"],
            "name": p["name"],
            "color": int(p.get("color", 0)),
            "created": p.get("created"),
            "goal_xp": int(p.get("goal_xp", DAILY_GOAL_XP)),
            "xp": int(p.get("xp", 0)),
            "today_xp": self._today_xp(p),
            "streak": self._streak(p),
            "level": level_for(p.get("xp", 0)),
            "last_day": last,
            "languages": [x for x in LANGS if x in p.get("langs", {})],
            "active": p["id"] == self._data["active"],
        }

    def profiles(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._data["active"],
                "profiles": [self._profile_view(self._data["profiles"][pid]) for pid in self._data["order"]],
                "max": MAX_PROFILES,
            }

    def active_profile(self) -> dict[str, Any]:
        with self._lock:
            return self._profile_view(self._p())

    def _check_name(self, name: Any, *, skip: str | None = None) -> str:
        clean = clean_name(name)
        if not clean:
            raise ValueError("Tên hồ sơ không được để trống.")
        for pid, p in self._data["profiles"].items():
            if pid != skip and p["name"].casefold() == clean.casefold():
                raise ValueError(f"Đã có hồ sơ tên «{clean}». Chọn tên khác.")
        return clean

    def _unique_name(self, name: str) -> str:
        base = clean_name(name) or "Người học"
        taken = {p["name"].casefold() for p in self._data["profiles"].values()}
        if base.casefold() not in taken:
            return base
        n = 2
        while f"{base[: NAME_MAX - 5]} ({n})".casefold() in taken:
            n += 1
        return f"{base[: NAME_MAX - 5]} ({n})"

    def _new_id(self) -> str:
        while True:
            pid = "p" + uuid.uuid4().hex[:8]
            if pid not in self._data["profiles"]:
                return pid

    def create_profile(self, name: Any, *, color: Any = None, goal_xp: Any = None, activate: bool = True) -> dict[str, Any]:
        with self._lock:
            if len(self._data["profiles"]) >= MAX_PROFILES:
                raise ValueError(f"Máy này đã có {MAX_PROFILES} hồ sơ. Xoá bớt trước khi tạo thêm.")
            clean = self._check_name(name)
            pid = self._new_id()
            profile = _new_profile(
                pid, clean, self._day(),
                color=_int(color, 0, COLORS - 1, len(self._data["profiles"]) % COLORS),
                goal=_int(goal_xp, GOAL_MIN, GOAL_MAX, DAILY_GOAL_XP),
            )
            self._data["profiles"][pid] = profile
            self._data["order"].append(pid)
            if activate:
                self._data["active"] = pid
            self._save()
            return self._profile_view(profile)

    def update_profile(self, profile_id: str, *, name: Any = None, color: Any = None, goal_xp: Any = None) -> dict[str, Any]:
        with self._lock:
            p = self._p(profile_id)
            if name is not None:
                p["name"] = self._check_name(name, skip=profile_id)
            if color is not None:
                p["color"] = _int(color, 0, COLORS - 1, int(p.get("color", 0)))
            if goal_xp is not None:
                goal = _int(goal_xp, GOAL_MIN - 1, GOAL_MAX + 1, -1)
                if not GOAL_MIN <= goal <= GOAL_MAX:
                    raise ValueError(f"Mục tiêu mỗi ngày phải từ {GOAL_MIN} đến {GOAL_MAX} XP.")
                p["goal_xp"] = goal
            self._save()
            return self._profile_view(p)

    def activate(self, profile_id: str) -> dict[str, Any]:
        with self._lock:
            p = self._p(profile_id)
            self._data["active"] = p["id"]
            self._save()
            return self._profile_view(p)

    def delete_profile(self, profile_id: str, *, confirm: bool = False) -> dict[str, Any]:
        with self._lock:
            p = self._p(profile_id)
            if confirm is not True:
                raise ValueError(f"Cần xác nhận để xoá hồ sơ «{p['name']}» (confirm = true). Tiến độ của hồ sơ sẽ mất.")
            if len(self._data["profiles"]) <= 1:
                raise ValueError("Không xoá được hồ sơ duy nhất. Dùng Đặt lại tiến độ nếu muốn học lại từ đầu.")
            del self._data["profiles"][profile_id]
            self._data["order"] = [x for x in self._data["order"] if x != profile_id]
            if self._data["active"] == profile_id:
                self._data["active"] = self._data["order"][0]
            self._save()
            return self.profiles()

    def export_profile(self, profile_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            return {
                "format": EXPORT_FORMAT,
                "version": VERSION,
                "exported": self._day(),
                "app": "MediVoice Edge",
                "profile": copy.deepcopy(self._p(profile_id)),
            }

    def import_profile(self, data: Any, *, name: Any = None, activate: bool = False) -> dict[str, Any]:
        """Add a profile from an export (or from a version-1 progress file). Always a new
        profile: nothing existing is replaced."""
        if not isinstance(data, dict):
            raise ValueError("File nhập không hợp lệ: cần một đối tượng JSON.")
        today = self._day()
        with self._lock:
            if len(self._data["profiles"]) >= MAX_PROFILES:
                raise ValueError(f"Máy này đã có {MAX_PROFILES} hồ sơ. Xoá bớt trước khi nhập thêm.")
            pid = self._new_id()
            if data.get("format") == EXPORT_FORMAT and isinstance(data.get("profile"), dict):
                if _int(data.get("version"), 0, 10**6) > VERSION:
                    raise ValueError("File này được xuất từ bản mới hơn của ứng dụng, chưa nhập được.")
                profile = sanitize_profile(data["profile"], pid, today)
            elif data.get("version") == 1 and isinstance(data.get("items"), dict):
                profile = v1_to_profile(data, today, pid=pid, name="Hồ sơ cũ")
            else:
                raise ValueError("File này không phải hồ sơ học của MediVoice Edge.")
            profile["name"] = self._unique_name(clean_name(name) or profile["name"])
            self._data["profiles"][pid] = profile
            self._data["order"].append(pid)
            if activate:
                self._data["active"] = pid
            self._save()
            return self._profile_view(profile)

    # -- own phrases ("Câu của tôi") ------------------------------------------
    def my_cards(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._p()["my"])

    def my_card(self, card_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((copy.deepcopy(c) for c in self._p()["my"] if c["id"] == card_id), None)

    def my_add(self, texts: dict[str, str], *, source_lang: str, target_lang: str, advisory: bool = False, reasons: Iterable[str] = ()) -> dict[str, Any]:
        with self._lock:
            p = self._p()
            if len(p["my"]) >= MAX_MY:
                raise ValueError(f"Sổ «Câu của tôi» đã đủ {MAX_MY} câu. Xoá bớt trước khi lưu thêm.")
            card = _clean_card(
                {
                    "id": "c" + uuid.uuid4().hex[:8], "created": self._day(), "texts": texts,
                    "source_lang": source_lang, "target_lang": target_lang, "advisory": advisory,
                    "reasons": list(reasons),
                },
                self._day(),
            )
            if card is None:
                raise ValueError("Câu cần có đủ hai ngôn ngữ mới lưu được.")
            if not card.get("reasons"):
                card.pop("reasons", None)
            for old in p["my"]:
                if old["texts"] == card["texts"]:
                    return {**copy.deepcopy(old), "duplicate": True}
            before = self._begin(p)
            p["my"].append(card)
            p["counters"]["my_saved"] = int(p["counters"].get("my_saved", 0)) + 1
            events = self._end(p, before)
            self._save()
            return {**copy.deepcopy(card), "duplicate": False, **events}

    def my_delete(self, card_id: str) -> bool:
        with self._lock:
            p = self._p()
            kept = [c for c in p["my"] if c["id"] != card_id]
            if len(kept) == len(p["my"]):
                return False
            p["my"] = kept
            for key in [k for k in p["items"] if k.partition(":")[2] == f"my:{card_id}"]:
                del p["items"][key]
            self._save()
            return True

    # -- views ------------------------------------------------------------------
    def items(self, lang: str) -> dict[str, dict[str, Any]]:
        """Spaced-repetition state of every answered item of one language, by ref."""
        with self._lock:
            return {
                key.partition(":")[2]: dict(it)
                for key, it in self._p()["items"].items()
                if key.partition(":")[0] == lang
            }

    def due(self, lang: str, valid: Iterable[str] | None = None, *, limit: int | None = None) -> list[str]:
        """Refs that are due today or earlier, weakest first (lowest last score, lowest box)."""
        today = self._day()
        valid_set = set(valid) if valid is not None else None
        rows = []
        with self._lock:
            for key, it in self._p()["items"].items():
                lg, _, ref = key.partition(":")
                if lg != lang or (valid_set is not None and ref not in valid_set):
                    continue
                if str(it.get("due", today)) <= today:
                    rows.append((int(it.get("last", 0)), int(it.get("box", 0)), ref))
        rows.sort()
        refs = [ref for _, _, ref in rows]
        return refs[:limit] if limit else refs

    def review_queue(self, lang: str, valid_ids: set[str] | None = None) -> list[str]:
        return self.due(lang, valid_ids, limit=REVIEW_LIMIT)

    def lessons_state(self, lang: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k.partition(":")[2]: dict(v) for k, v in self._p()["lessons"].items() if k.partition(":")[0] == lang}

    def units_state(self, lang: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k.partition(":")[2]: dict(v) for k, v in self._p()["units"].items() if k.partition(":")[0] == lang}

    def dialogues_state(self, lang: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k.partition(":")[2]: dict(v) for k, v in self._p()["dialogues"].items() if k.partition(":")[0] == lang}

    def start(self, lang: str) -> str | None:
        with self._lock:
            return self._p()["start"].get(lang)

    def summary(self, lang: str, valid_ids: set[str] | None = None) -> dict[str, Any]:
        """The v1 progress view of one language (phrases only in ``items`` / ``review``), plus the
        active profile, level and the number of due items of every type."""
        with self._lock:
            p = self._p()
            all_items = self.items(lang)
            items = {
                ref: {k: it.get(k) for k in ("stars", "best", "last", "attempts", "box", "due")}
                for ref, it in all_items.items()
                if not ref.startswith(("w:", "my:"))
            }
            done = {
                key.partition(":")[2]: rec["done"]
                for key, rec in p["lessons"].items()
                if key.partition(":")[0] == lang and rec.get("done")
            }
            phrase_ids = valid_ids if valid_ids is not None else set(items)
            return {
                "lang": lang,
                "xp": int(p.get("xp", 0)),
                "today_xp": self._today_xp(p),
                "goal_xp": int(p.get("goal_xp", DAILY_GOAL_XP)),
                "streak": self._streak(p),
                "items": items,
                "lessons_done": done,
                "review": self.due(lang, {x for x in phrase_ids if not x.startswith(("w:", "my:"))}, limit=REVIEW_LIMIT),
                "quiz": dict(p["quiz"].get(lang, {"answered": 0, "correct": 0})),
                "profile": {"id": p["id"], "name": p["name"], "color": int(p.get("color", 0))},
                "level": level_for(p.get("xp", 0)),
                "due_count": len(self.due(lang)),
            }

    def history(self, days: int = 30) -> list[dict[str, Any]]:
        """The last ``days`` days, oldest first, every day present (zeros when nothing was done)."""
        days = max(1, min(366, int(days)))
        with self._lock:
            p = self._p()
            goal = int(p.get("goal_xp", DAILY_GOAL_XP))
            out = []
            for back in range(days - 1, -1, -1):
                day = self._day(-back)
                entry = p["days"].get(day, {})
                xp = int(entry.get("xp", 0))
                out.append({
                    "day": day,
                    "xp": xp,
                    "answers": int(entry.get("n", 0)),
                    "correct": int(entry.get("ok", 0)),
                    "goal_met": xp >= goal,
                    "skills": {s: list(entry.get("sk", {}).get(s, [0, 0])) for s in SKILLS},
                    "langs": dict(entry.get("l", {})),
                })
            return out

    def stats(self, lang: str, *, missed_limit: int = 12) -> dict[str, Any]:
        with self._lock:
            p = self._p()
            skills = {}
            for skill in SKILLS:
                n, ok = p["skills"].get(lang, {}).get(skill, [0, 0])
                skills[skill] = {"answers": n, "correct": ok, "accuracy": round(100 * ok / n) if n else None}
            kinds = {
                k: {"answers": v[0], "correct": v[1], "accuracy": round(100 * v[1] / v[0]) if v[0] else None}
                for k, v in sorted(p["kinds"].get(lang, {}).items())
            }
            missed = sorted(p["missed"].get(lang, {}).items(), key=lambda kv: (-kv[1][0], kv[0]))[: max(0, missed_limit)]
            c = p["counters"]
            return {
                "lang": lang,
                "skills": skills,
                "kinds": kinds,
                "missed": [{"token": tok, "count": val[0], "last": val[1]} for tok, val in missed],
                "counters": {
                    "lessons_done": sum(1 for k, rec in p["lessons"].items() if rec.get("done") and k.partition(":")[0] == lang),
                    "perfect_lessons": int(c.get("perfect", 0)),
                    "roleplays": int(c.get("roleplays", 0)),
                    "reviews": int(c.get("reviews", 0)),
                    "dictations": int(c.get("dictations", 0)),
                    "speak_good": int(c.get("speak_good", 0)),
                    "goal_days": int(c.get("goal_days", 0)),
                    "best_streak": max(int(c.get("best_streak", 0)), self._streak(p)),
                    "my_phrases": len(p["my"]),
                },
                "quiz": dict(p["quiz"].get(lang, {"answered": 0, "correct": 0})),
            }

    def achievements(self) -> list[dict[str, Any]]:
        with self._lock:
            p = self._p()
            facts = self._facts(p)
            facts["best_streak"] = max(facts["best_streak"], self._streak(p))
            return ach_listing(facts, p["achievements"])

    def quiz(self, lang: str, phrases: list[dict[str, Any]], lessons: list[dict[str, Any]], *, seed: int | None = None) -> list[dict[str, Any]]:
        """Five questions: listen -> pick the meaning (4 choices) and meaning -> say it.

        Draws from phrases already practised (weakest first), topped up from the first lessons,
        so a beginner is quizzed on what the path teaches first. (The v1 quiz; the new sessions
        of ``learn_exercises`` supersede it and this stays for the first Learn screen.)"""
        rng = random.Random(seed)
        by_id = {p["id"]: p for p in phrases}
        seen = [(int(it.get("best", 0)), ref) for ref, it in self.items(lang).items() if ref in by_id]
        seen.sort()
        pool = [pid for _, pid in seen[:8]]
        for lesson in lessons:
            for pid in lesson.get("phrases", []):
                if pid in by_id and pid not in pool:
                    pool.append(pid)
            if len(pool) >= 12:
                break
        picks = rng.sample(pool, k=min(QUIZ_LEN, len(pool)))
        out = []
        for i, pid in enumerate(picks):
            kind = "listen" if i % 2 == 0 else "say"
            q: dict[str, Any] = {"kind": kind, "phrase_id": pid}
            if kind == "listen":
                same_cat = [p["id"] for p in phrases if p["id"] != pid and p.get("category") == by_id[pid].get("category")]
                others = [p["id"] for p in phrases if p["id"] != pid and p["id"] not in same_cat]
                rng.shuffle(same_cat)
                rng.shuffle(others)
                options = [pid, *(same_cat + others)[:3]]
                rng.shuffle(options)
                q["options"] = options
            out.append(q)
        return out
