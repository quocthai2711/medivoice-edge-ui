"""XP levels and achievements of the learning module.

Both are pure functions of a few counters ("facts") that ``learn_progress`` derives from one
learner profile, so the rules are in one table and easy to read:

* Level: total XP against ``LEVELS`` (Vietnamese title + English gloss).
* Achievement: unlocked the first time ``facts[fact] >= target``. Once unlocked it stays
  (the day is stored in the profile), even if the counter later drops (a streak ends).

Facts (see ``ProgressStore._facts``): lessons, perfect_lessons, units, best_streak,
phrases (phrasebook phrases with a best score >= 65, counted per language), words (same for
vocabulary words), dictations (dictations scored >= 85), roleplays (role-plays finished),
reviews (review sessions finished), speak_good (spoken attempts scored >= 85), goal_days (days
on which the daily goal was reached), my_phrases (own phrases saved), xp, languages (languages
with at least one graded answer) and lang_<code> (1 once that language was started).
"""

from __future__ import annotations

from typing import Any

# (XP needed, Vietnamese title, English gloss)
LEVELS: tuple[tuple[int, str, str], ...] = (
    (0, "Mới bắt đầu", "Newcomer"),
    (100, "Làm quen", "Getting started"),
    (250, "Biết chào hỏi", "Can greet"),
    (500, "Hỏi đáp cơ bản", "Basic questions"),
    (900, "Giao tiếp được", "Can get by"),
    (1400, "Tự tin tiếp đón", "Confident at the desk"),
    (2000, "Vững vàng", "Steady"),
    (2800, "Thành thạo", "Fluent in the clinic"),
    (3800, "Cầu nối ngôn ngữ", "Language bridge"),
    (5000, "Bậc thầy phòng khám", "Clinic master"),
)


def level_for(xp: int) -> dict[str, Any]:
    """{"level": 1-based, "title_vi", "title_en", "xp", "floor", "next" (None at the top),
    "progress": 0-1 inside the level, "max_level"}."""
    xp = max(0, int(xp))
    idx = 0
    for i, (need, _vi, _en) in enumerate(LEVELS):
        if xp >= need:
            idx = i
    floor, vi, en = LEVELS[idx]
    nxt = LEVELS[idx + 1][0] if idx + 1 < len(LEVELS) else None
    span = (nxt - floor) if nxt is not None else 0
    return {
        "level": idx + 1,
        "title_vi": vi,
        "title_en": en,
        "xp": xp,
        "floor": floor,
        "next": nxt,
        "to_next": (nxt - xp) if nxt is not None else 0,
        "progress": round((xp - floor) / span, 3) if span else 1.0,
        "max_level": len(LEVELS),
    }


# id, fact, target, icon (a plain word the UI maps to a glyph), group, title_vi, desc_vi, title_en
_A = (
    ("first_lesson", "lessons", 1, "flag", "lessons", "Bài học đầu tiên", "Hoàn thành một bài học.", "First lesson"),
    ("lessons_5", "lessons", 5, "book", "lessons", "Năm bài học", "Hoàn thành 5 bài học.", "Five lessons"),
    ("lessons_15", "lessons", 15, "book", "lessons", "Mười lăm bài học", "Hoàn thành 15 bài học.", "Fifteen lessons"),
    ("perfect_lesson", "perfect_lessons", 1, "star", "lessons", "Bài học hoàn hảo", "Xong một bài mà không sai câu nào.", "Perfect lesson"),
    ("unit_done", "units", 1, "trophy", "lessons", "Xong một chương", "Hoàn thành mọi bài của một chương.", "Unit completed"),
    ("streak_3", "best_streak", 3, "flame", "streak", "3 ngày liên tiếp", "Học 3 ngày liền.", "3-day streak"),
    ("streak_7", "best_streak", 7, "flame", "streak", "Một tuần đều đặn", "Học 7 ngày liền.", "7-day streak"),
    ("streak_30", "best_streak", 30, "flame", "streak", "30 ngày bền bỉ", "Học 30 ngày liền.", "30-day streak"),
    ("goal_1", "goal_days", 1, "target", "streak", "Đạt mục tiêu ngày", "Đạt mục tiêu XP của một ngày.", "Daily goal reached"),
    ("goal_7", "goal_days", 7, "target", "streak", "7 ngày đạt mục tiêu", "Đạt mục tiêu ngày 7 lần.", "Daily goal 7 times"),
    ("phrases_10", "phrases", 10, "message", "content", "10 câu", "Nắm được 10 câu (điểm tốt nhất từ 65).", "10 phrases"),
    ("phrases_50", "phrases", 50, "message", "content", "50 câu", "Nắm được 50 câu.", "50 phrases"),
    ("phrases_100", "phrases", 100, "message", "content", "100 câu", "Nắm được 100 câu.", "100 phrases"),
    ("words_20", "words", 20, "tag", "content", "20 từ vựng", "Nắm được 20 từ vựng.", "20 words"),
    ("words_100", "words", 100, "tag", "content", "100 từ vựng", "Nắm được 100 từ vựng.", "100 words"),
    ("dictation_10", "dictations", 10, "keyboard", "skills", "Nghe chép 10 câu", "10 lần nghe chép đạt từ 85 điểm.", "10 dictations"),
    ("dictation_50", "dictations", 50, "keyboard", "skills", "Nghe chép 50 câu", "50 lần nghe chép đạt từ 85 điểm.", "50 dictations"),
    ("speak_25", "speak_good", 25, "mic", "skills", "Nói rõ 25 lần", "25 lần nói được máy nghe ra trọn câu (từ 85 điểm).", "25 clear sentences"),
    ("roleplay_1", "roleplays", 1, "users", "skills", "Đóng vai lần đầu", "Hoàn thành một hội thoại đóng vai.", "First role-play"),
    ("roleplay_10", "roleplays", 10, "users", "skills", "Đóng vai 10 lần", "Hoàn thành 10 hội thoại đóng vai.", "10 role-plays"),
    ("review_10", "reviews", 10, "refresh", "skills", "Ôn tập chăm chỉ", "Hoàn thành 10 lượt ôn lại.", "10 review sessions"),
    ("lang_en", "lang_en", 1, "globe", "languages", "Bắt đầu tiếng Anh", "Trả lời câu đầu tiên bằng tiếng Anh.", "English started"),
    ("lang_zh", "lang_zh", 1, "globe", "languages", "Bắt đầu tiếng Trung", "Trả lời câu đầu tiên bằng tiếng Trung.", "Chinese started"),
    ("lang_ko", "lang_ko", 1, "globe", "languages", "Bắt đầu tiếng Hàn", "Trả lời câu đầu tiên bằng tiếng Hàn.", "Korean started"),
    ("lang_vi", "lang_vi", 1, "globe", "languages", "Bắt đầu tiếng Việt", "Trả lời câu đầu tiên bằng tiếng Việt.", "Vietnamese started"),
    ("polyglot", "languages", 3, "globe", "languages", "Ba thứ tiếng", "Học ít nhất 3 ngôn ngữ.", "Three languages"),
    ("my_5", "my_phrases", 5, "bookmark", "content", "Câu của tôi", "Lưu 5 câu từ phiên dịch vào sổ riêng.", "Five own phrases"),
    ("xp_1000", "xp", 1000, "zap", "streak", "1000 XP", "Tích luỹ 1000 XP.", "1000 XP"),
)
ACHIEVEMENTS: tuple[dict[str, Any], ...] = tuple(
    {"id": a[0], "fact": a[1], "target": a[2], "icon": a[3], "group": a[4], "title_vi": a[5], "desc_vi": a[6], "title_en": a[7]}
    for a in _A
)
BY_ID = {a["id"]: a for a in ACHIEVEMENTS}


def newly_unlocked(facts: dict[str, int], already: dict[str, Any]) -> list[str]:
    return [a["id"] for a in ACHIEVEMENTS if a["id"] not in already and int(facts.get(a["fact"], 0)) >= a["target"]]


def public(ach_id: str, day: str | None = None) -> dict[str, Any]:
    a = BY_ID[ach_id]
    return {k: a[k] for k in ("id", "icon", "group", "title_vi", "desc_vi", "title_en", "target")} | {"unlocked": day}


def listing(facts: dict[str, int], unlocked: dict[str, Any]) -> list[dict[str, Any]]:
    """Every achievement with its state: ``unlocked`` (ISO day or None) and ``value`` / ``target``."""
    out = []
    for a in ACHIEVEMENTS:
        item = public(a["id"], unlocked.get(a["id"]))
        item["value"] = min(int(facts.get(a["fact"], 0)), a["target"]) if not item["unlocked"] else a["target"]
        out.append(item)
    return out
