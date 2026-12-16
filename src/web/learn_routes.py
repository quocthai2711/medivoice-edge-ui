"""/api/learn/*: the learning module ("Học câu cơ bản") of the local web server.

Registered by ``src/web/server.py`` (``register_learn(app, be)``). The work is done in
``learn_adapter`` (speakers, microphone, recogniser), ``learn_sessions`` / ``learn_exercises``
(sessions, generation, grading), ``learn_views`` (read-only views), ``learn_progress`` (profiles,
spaced repetition) and ``learn_content`` (curriculum files). Nothing leaves the machine, no audio
is written to disk, and practice never goes through the translation turn (no benchmark-log line).

======================================================================================
API CONTRACT
======================================================================================

Conventions
-----------
* JSON in, JSON out. ``lang`` is the language being learned: ``en | zh | ko | vi``.
  ``meaning_lang`` (``en | zh | ko``, default ``en``) only matters when ``lang`` is ``vi``: it is
  the language a learner of Vietnamese reads meanings in. For en / zh / ko meanings are Vietnamese.
* Everything acts on the ACTIVE learner profile (one shared laptop; see Profiles).
* An item a learner studies has a ``ref``: a phrasebook phrase id (``"pain-04"``), a vocabulary
  word ``"w:<word id>"`` or an own phrase ``"my:<card id>"``.
* Errors: ``{"ok": false, "message": <Vietnamese text for the user>, "reason"?: <code>}`` with
  400 bad input · 404 unknown session (``reason: "session_gone"``: server restarted or the session
  is too old or the learner switched: start a new one), missing phrasebook (``"no_phrasebook"``),
  fake-only route outside fake mode · 409 the pipeline is busy (translation, batch, another
  learner action; the message names it) · 413 body too large.
* Speaking results that are not an answer come back with HTTP 200 and ``ok: false``:
  ``reason: "no_speech" | "not_ready" | "asr_error" | "no_phrase" | "no_attempt" | "audio_error"``.
* ``status`` (in most views): ``{vi|en|zh|ko: {speak, listen, loaded, note}}``. ``speak`` false:
  no voice for that language (listening exercises are then not generated); ``listen`` false: no
  recogniser (no ``speak`` exercises); ``loaded`` false: the first attempt will load a model
  (10-30 s); ``note``: "đang chuẩn bị" when the pair is not installed.
* Events returned by every call that records progress: ``new_achievements`` (list of
  achievement objects unlocked by this call), ``level_up`` (level object or null),
  ``goal_reached`` (true on the call that crosses today's goal), ``today``
  ``{xp, goal_xp, streak, total_xp}``.
* Level object: ``{level 1-10, title_vi, title_en, xp, floor, next (null at the top), to_next,
  progress 0-1, max_level}``.
* SRS item state: ``{box 0-4, due "YYYY-MM-DD", best 0-100, last 0-100, attempts, stars 0-3
  (best spoken attempt), ok?, seen?, day?, up?}``. Boxes are due after 0 / 1 / 3 / 7 / 16 days.

Content
-------
GET  /api/learn/phrasebook
     The phrasebook file as it is (phrases, lessons, units, categories, ...) + ``status``.
GET  /api/learn/status                       -> {status}
GET  /api/learn/overview?lang=               (the home screen in one call)
     {lang, fake, profile, level, today: {xp, goal_xp, streak, total_xp, goal_met}, status,
      path: <path.totals>, continue: {lesson_id, lesson_vi, unit_id} | null,
      due: {count, phrases, words, my}, phrases|words: {total, seen, learned, due, mastery},
      my: {total, due}, dialogues: n, new_learner, placement: {suggested, start_lesson},
      content: {version, phrases, lessons, units, words, topics, dialogues, sounds: [langs], warnings: []},
      storage: {file, version, saved, save_error, recovered, migrated_from_v1, backup},
      achievements: {unlocked, total}}
     ``storage.saved`` false: progress could not be written (disk full): show ``save_error``.
     ``storage.recovered`` {file, reason}: an unreadable progress file was moved aside.
GET  /api/learn/path?lang=
     {lang, content_version, status, totals, units: [{id, index, vi, en, state: locked|open|done,
      lessons_total, lessons_done, stars, stars_max, mastery, done_day, test: {best_pct, passed_day},
      lessons: [{id, index, vi, en, icon, use_vi, level 1-3, unit, phrases: [ids], count,
                 state: locked|open|done, current, skipped, stars 0-3, stars_max 3, mastery 0-100,
                 seen, due, best_pct, runs, done_day, via: session|stars|test|v1|null}]}]}
     totals: {units_total, units_done, lessons_total, lessons_done, stars, stars_max, mastery,
              current_lesson, current_lesson_vi, current_unit, start_lesson}
     ``current``: the next lesson to do. ``locked`` is a display state only: the server does not
     refuse a session for a locked lesson. ``skipped``: before the placement start, not done.
     A phrase may belong to several lessons; each lesson has its own state.
GET  /api/learn/vocab?lang=&meaning_lang=
     {lang, meaning_lang, available, totals: {topics, words, seen, learned, due}, status, content_version,
      topics: [{id, vi, en, total, seen, learned, due, mastery,
                words: [{id, ref "w:<id>", topic, text, roman, meaning, meaning_lang, texts: {vi,en,zh,ko},
                         romans: {zh, ko}, phrases: [linked phrase ids], examples: [{ref, text, roman, meaning}],
                         homonyms: [refs written the same], state: <SRS item> | null, strength 0-100, due}]}]}
     ``examples``: up to 3 linked phrases that really contain the word in ``lang`` (a link need not).
GET  /api/learn/dialogues?lang=&meaning_lang=
     {lang, available, status, content_version, dialogues: [{id, vi, en, use_vi, icon, level,
      roles: {staff: n turns, patient: n}, playable,
      turns: [{speaker: staff|patient, phrase_id, text, roman, meaning, meaning_lang}],
      best: {staff: {best_pct, runs, day} | null, patient: ...}}]}
     Either role may open a dialogue.
GET  /api/learn/sounds?lang=                 (pronunciation primer)
     with lang: {lang, available, intro_vi, intro_en, status, content_version,
                 groups: [{id, vi, en, items: [{id, symbol, example, roman, meaning_vi, meaning_en, tip_vi, tip_en}]}]}
     without:   {available, languages: {<lang>: {intro_vi, intro_en, groups}}, status, content_version}
     ``symbol`` is a label to show; send ``example`` to POST /api/learn/speak {lang, text} to hear it.
POST /api/learn/reload                       -> {ok, version, warnings, phrases, lessons, units, words, dialogues, sounds}
     Re-reads the curriculum files now (they are also re-read on their own within 2 s of a change;
     an invalid file keeps the last good version and shows up in ``warnings``).

Speaking and listening outside a session
----------------------------------------
POST /api/learn/speak     {lang, slow?, and one of: ref | phrase_id | word_id | card_id | text}
     Plays through the laptop speakers. ``text`` may be a single word or token (tap-a-word);
     ``slow`` = 75 % speed, pitch kept. -> {ok, first_audio_ms, slow, seconds?, simulated?}
     or {ok: false, message}. 409 while the pipeline is busy. Text over 300 characters is refused.
POST /api/learn/practice  {lang, and one of: ref | phrase_id | word_id | card_id | text}
     Records one attempt from the microphone (stops by itself at the end of speech), transcribes
     and scores it. -> {ok, heard, expected, score, score_loose, stars, tokens, extra, hint,
     wrong_lang, asr_ms, pace, attempt, simulated} and, when an item was named (not a free
     ``text``): xp_gained, new_best, progress (the v1 view below) + the events.
     tokens: [{t: shown unit, sp: space before, s: ok|near|miss, ok, heard: what the recogniser
     wrote there | null, r?: pinyin of the unit (zh), tone?: {syllable, want, got} (zh, s = near:
     same syllable, another tone; tones 1-4, 0 neutral)}]. Units are words (vi, en), characters (zh),
     syllable blocks (ko). ``score_loose`` (vi): the score if tone marks did not count.
     pace: {attempt_s, reference_s | null, ratio | null, label: slower|similar|faster|null, hint,
     simulated}: the attempt's duration against the sample's; reference_s is known once the sample
     of that text has been played in this run. ratio = round(attempt_s / reference_s, 2).
     This is an ASR match, not a phonetic assessment: say so next to the score.
     While it records, /api/state ``practice`` is {active, phase: listening|transcribing, lang, level}.
GET  /api/learn/attempt        -> {available: false} | {available: true, seconds, lang, ref, age_s,
                                   envelope: [40 loudness values 0-1], simulated}
POST /api/learn/attempt/play   -> {ok, seconds, simulated?}  plays the learner's last attempt back
     (kept in memory only: replaced by the next attempt, dropped after 10 minutes, on a profile
     switch and by DELETE). 409 while busy.
DELETE /api/learn/attempt      -> {ok}

Sessions
--------
POST /api/learn/session   {mode, lang, meaning_lang?, seed?, skip?: ["speak" | "listen" | "type"], ...}
     mode "lesson"     lesson_id, size?: "normal" | "short"
          "review"     count? (3-30, default 10): due items weakest first; when nothing is due,
                       the items seen so far, earliest due first (params.early = true); 400 if
                       nothing was ever answered
          "quiz"       count? (5-20, default 10): mixed kinds over what was learned + first lessons
          "unit_test"  unit_id: two phrases per lesson of the unit; passed from 80 %; passing marks
                       the unit's unfinished lessons done (via "test", 0 stars)
          "vocab"      topic_id, count? (3-20, default 8): new words first, then the weakest
          "placement"  a short check (two questions per sampled unit / lesson); records nothing
          "roleplay"   dialogue_id, role: "staff" | "patient", reveal?: "full" | "meaning"
          "my"         count?: the learner's own phrases that have ``lang``
          "practice"   refs: [1-30 refs], kinds?: [card | listen_meaning | listen_text | text_meaning |
                       meaning_pick | order | fill_choose | fill_type | dictation | speak]
                       (without kinds: one exercise per item, chosen by its box)
     ``skip`` leaves out exercise kinds the learner cannot do now: "speak" (no microphone),
     "listen" (no sound), "type" (dictation and typed blanks). ``seed``: same seed + same content
     + same learner state = same exercises.
     -> session: {id, mode, lang, meaning_lang, seed, title_vi, params, profile_id, content_version,
                  caps: {tts, asr, skip}, exercises: [exercise], state, xp, finished, result, simulated}
     state: {total, graded, answered, skipped, seen, correct, pct, completed, perfect, stars, remaining: [ids]}
GET  /api/learn/session/{id}                -> the session as above (each exercise also has done,
                                               skipped, verdict); ``result`` once finished
POST /api/learn/session/{id}/answer   {exercise_id, answer}
     -> {ok, session_id, exercise_id, kind, mode, verdict: correct|near|wrong|seen, correct, score 0-100,
         stars (speak, dictation) | null, first_try, counted, xp_gained, detail, solution, items: {ref: SRS item},
         session: <state>, simulated, + the events; for speak also attempt and pace}
     ``counted``: this answer was recorded (spaced repetition, skills, XP). The first answer to
     an exercise counts; answering it again is graded and explained but not recorded, so wrong
     ones may be asked again at the end. Every spoken attempt counts, the session keeps the best.
     answer {"skip": true} -> {ok, skipped: true, session}: scores 0 in the session, records nothing.
     A spoken exercise that hears nothing returns {ok: false, reason: "no_speech", session}: not a try.
     solution: {ref, text, roman, meaning, meaning_lang, audio: {lang, ref} | null (body for
     /api/learn/speak), also?: [{ref, text, roman}] (other right answers: the meaning is a homonym)}
     400: unknown exercise, an answer that does not fit the kind, a finished session, a session
     of another profile.
POST /api/learn/session/{id}/speak    {exercise_id, slow?, part?}
     Plays the exercise's sound (``audio: true``): the phrase to recognise, write or say, a
     card, a role-play line; ``part`` = a left id of a match. After an exercise was answered it
     plays the solution for any kind. 400 when there is nothing to play yet.
POST /api/learn/session/{id}/finish   (idempotent)
     -> {ok, session_id, mode, lang, title_vi, params, total, graded, answered, skipped, correct, pct,
         completed, perfect, stars (0-3; null for placement), passed (null for placement),
         xp_answers, xp_bonus, xp_total, today, new_achievements, level_up, goal_reached,
         session_achievements: [all unlocked during the session],
         review: [{id, kind, mode, refs, text, meaning, verdict | "skipped" | null, score, credit, tries}],
         weak_refs: [refs to practise again -> mode "practice"],
         lesson?: {id, stars, best, runs, done?, via?}, first_time?, unit_done?,      (lesson)
         unit?: {id, test_best, test_passed?, done?}, tested_out?: [lesson ids],       (unit_test)
         dialogue?: {id, role, best, runs, day},                                       (roleplay)
         placement?: {lesson_id, lesson_index, lesson_vi, unit_id, known_lessons, checked_lessons,
                      skipped, all_known, message_vi}}                                 (placement)
     ``completed``: every graded exercise was answered or skipped. A lesson is recorded only
     when completed; it is done from 60 % (stars: 60 / 80 / 95 %), bonus 20 XP the first time,
     +5 for a perfect run. Review, vocabulary and own-phrase sessions: +5 XP; role-play: +10.
DELETE /api/learn/session/{id}              -> {ok, dropped}
POST /api/learn/placement {lang, lesson_id | null}  -> {ok, path: <path.totals>}
     Accepts a placement proposal: the path starts at this lesson (null clears it).

Exercise objects
----------------
Common: {id "e1".., index, kind, skills: [listen|speak|read|write], lang, meaning_lang,
         item: {type: phrase|word|my, category, new}, audio: bool (POST .../speak works), done, skipped, verdict}
Nothing that gives the answer away is in an exercise before it is answered.

card            {ref, text, roman, meaning, speaker}                    answer {}            -> "seen", not graded
line            {ref, text, roman, meaning, speaker, turn, autoplay}    answer {}            -> "seen" (role-play: the
                other role's turn; play it with .../speak, then go on)
listen_meaning  {prompt: null, choices: [{id, text, lang}], autoplay}   answer {choice: id}
listen_text     {prompt: null, choices: [{id, text, lang, roman?}], autoplay}   answer {choice: id}
text_meaning    {prompt: {text, lang, roman}, choices}                  answer {choice: id}
meaning_pick    {prompt: {text, lang}, choices: [{id, text, lang, roman?}]}     answer {choice: id}
                detail {chosen, choice: the right id}. 4 choices (fewer only in a tiny curriculum).
order           {prompt: {text, lang} (the meaning), tiles: [{id, text, roman?}], joiner: " " | ""}
                answer {order: [every tile id once, in the learner's order]}
                detail {tiles: [{id, ok}], order: a right order}. Tiles with the same text are
                interchangeable. Units: words (vi, en), spaced words (ko), the characters of each
                pinyin word with that pinyin (zh; single characters for own phrases).
fill            {mode: "choose" | "type", prompt (meaning of the sentence), before, after, blank: {chars},
                 choices? [{id, text, roman?}] (choose), accepts? ["script"] | ["script", "roman"] (type),
                 hint? {text, lang} + context {type: "phrase", ref} (a vocabulary word inside a phrase)}
                answer {choice: id} or {text}. Show before + blank + after.
dictation       {meaning: {text, lang}, accepts, units: n, autoplay}    answer {text}
                typed answers: detail {typed, tokens (as for speaking; ``heard`` = what was typed there),
                extra, hint, input_mode: script|roman, score_loose, answer, accepted_as?}.
                Case and punctuation do not count; a Vietnamese word without its tone mark is
                "near"; Chinese may be typed as pinyin (tone marks, tone digits "ni3", or none =
                near) and Korean in Revised Romanization when ``accepts`` has "roman".
                verdict: correct from 85, near from 65 or when every unit is at least near.
match           {left: [{id "l0".., text, lang, roman?}], right: [{id "r0".., text, lang}]}
                answer {pairs: [[left id, right id], ...]} (missing pairs are wrong)
                detail {pairs: [{left, right, ok}], right, total}; solution {pairs, items: [solution]}
speak           {ref, prompt: {text, lang} (the meaning), text | null, roman, reveal: full|meaning, speaker, turn?}
                answer {} -> the server records from the microphone (the call lasts as long as
                the learner speaks). detail {heard, tokens, extra, hint, stars, score_loose,
                wrong_lang, pace, asr_ms, accepted_as?}; + attempt, pace at top level.
Session credit (pct): correct 1, near 0.5, wrong / skipped 0; match: share of right pairs;
speaking (best attempt): >= 85 -> 1, >= 65 -> 0.8, >= 40 -> 0.5.
XP of a counted answer: pick 2, order 3, fill 2 (choose) / 3 (type), dictation 4, match 1 per
pair + 1 when all right, near = half; speaking 2 + 5 per new best star + 3 for three stars.

Progress, statistics, achievements
----------------------------------
GET  /api/learn/progress?lang=   (the first Learn screen's view; phrases only)
     {lang, xp, today_xp, goal_xp, streak, items: {phrase id: {stars, best, last, attempts, box, due}},
      lessons_done: {lesson id: day}, review: [up to 8 due phrase ids], quiz: {answered, correct},
      profile: {id, name, color}, level, due_count (all item types)}
POST /api/learn/progress/reset   -> {ok, profile}  erases the ACTIVE learner's progress (not the profile)
GET  /api/learn/stats?lang=&days=30
     {lang, profile, level, today, skills: {listen|speak|read|write: {answers, correct, accuracy % | null}},
      kinds: {<exercise kind>: {answers, correct, accuracy}}, missed: [{token, count, last}] (the 12
      expected words most often missed in ``lang``), counters: {lessons_done (this language),
      perfect_lessons, roleplays, reviews, dictations, speak_good, goal_days, best_streak, my_phrases
      (all languages)}, quiz, history: [<day>], mastery: {categories: [{id, vi, en, total, seen, learned, mastery}],
      units: [{id, vi, en, state, lessons_total, lessons_done, stars, stars_max, mastery}],
      topics: [{id, vi, en, total, seen, learned, mastery}]},
      totals: {phrases, words: {total, seen, learned, due, mastery}, path: <path.totals>},
      languages: {<started lang>: due count}}
GET  /api/learn/history?days=30  -> {days: [<day>], today}   (1-366 days, oldest first, no gaps)
     <day>: {day, xp, answers, correct, goal_met, skills: {listen: [answers, correct], ...}, langs: {lang: xp}}
GET  /api/learn/achievements     -> {achievements: [{id, icon, group, title_vi, desc_vi, title_en, target,
                                     value, unlocked: day | null}], unlocked, total}
     ``icon`` is a plain word (flag, book, star, trophy, flame, target, message, tag, keyboard, mic,
     users, refresh, globe, bookmark, zap); groups: lessons, streak, content, skills, languages.
GET  /api/learn/review?lang=     -> {lang, count, by_type: {phrase, word, my}, items: [{ref, type, text}] (first 20)}
POST /api/learn/goal {goal_xp 10-1000} -> {ok, goal_xp, today}
POST /api/learn/lesson/done {lang, lesson_id}        (v1: done when every phrase has a spoken star)
GET  /api/learn/quiz?lang=&seed=  ·  POST /api/learn/quiz/answer {lang, phrase_id, correct}   (v1 quiz)

Profiles (several learners on one laptop)
-----------------------------------------
GET  /api/learn/profiles -> {active, max, profiles: [{id, name, color 0-7, created, goal_xp, xp, today_xp,
                             streak, level, last_day, languages: [started], active}]}
POST /api/learn/profiles {name, color?, goal_xp?, activate? (default true)}   -> {ok, profile, active, profiles, max}
POST /api/learn/profiles/{id} {name?, color?, goal_xp?}                        -> same (rename / change)
POST /api/learn/profiles/{id}/activate                                         -> same (switch learner)
POST /api/learn/profiles/{id}/delete {confirm: true}                           -> {ok, active, profiles, max}
     400 without ``confirm: true`` (JSON true) and for the only profile.
GET  /api/learn/profiles/{id}/export  -> a JSON file (attachment):
     {format: "medivoice-learn-profile", version: 2, exported, app, profile: {...}}; it contains
     the learner's own phrases.
POST /api/learn/profiles/import {data: <export file>, name?, activate?}  (or the file itself as the body)
     -> {ok, profile, ...}; always adds a profile, never replaces one. A version-1 progress.json is accepted too.
Switching or deleting the active profile closes its sessions and forgets the kept attempt.
Names: 1-40 characters, unique without regard to case; at most 12 profiles.

"Câu của tôi" (own phrases saved from the interpreter)
------------------------------------------------------
GET  /api/learn/my/candidates -> {turns: [{request_id, time, source_lang, target_lang, source_text,
                                  translated_text, advisory, reasons, saved, too_long}]}
     Finished turns of the current interpreter session, newest first. A turn the safety check
     blocked, or a failed one, is never listed. Reading them does not change the Translate screen.
POST /api/learn/my {request_id} -> {ok, card, duplicate, + the events}
     400: blocked turn, unknown turn, no translation, over 300 characters per language.
     ``advisory`` cards (the safety check passed with a warning) carry ``reasons``: show them.
GET  /api/learn/my             -> {cards: [{id, ref "my:<id>", created, texts: {<lang>: text} (two languages),
                                  langs, source_lang, target_lang, advisory, reasons, state: {<lang>: SRS item}}],
                                  count, by_lang}   (newest first)
DELETE /api/learn/my/{card_id} -> {ok, cards, count, by_lang}   (its progress goes with it)
Own phrases are practised with session mode "my", appear in "review" when due, and can be
spoken with /api/learn/speak {lang, card_id}. The meaning shown is the card's other language.

Fake mode (``python -m src.web --fake``)
----------------------------------------
Every route works without models. Speaking "plays" for a scripted time (``simulated: true``,
``seconds`` estimated from the text); an attempt "listens" 1.8 s + 0.4 s and the recogniser's
text is scripted in turn: the exact phrase, a slip (a missing tone mark / character), a missing
word; the kept attempt is a synthetic tone (play-back sleeps for its length); pace numbers are
simulated. Progress goes to data/learn_progress/fake_progress.json.
POST /api/learn/fake/seed {days?: 14, seed?: 7}   (404 outside fake mode)
     Fills two profiles with scripted progress: a 14-day history with a streak, finished lessons,
     achievements, missed words, a role-play, three own phrases. POST /api/fake/seed {turns}
     (existing) creates interpreter turns to save as own phrases.
MEDIVOICE_FAKE_LEARN_SPEED=0 removes the scripted delays (tests); MEDIVOICE_LEARN_PROGRESS=<file>
uses another progress file.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from src.web import learn_views as views
from src.web.learn_demo import seed_demo
from src.web.learn_sessions import SessionGone

MAX_BODY_BYTES = 64 * 1024
MAX_IMPORT_BYTES = 4 * 1024 * 1024
NO_BOOK_VI = "Chưa có sổ tay câu (data/phrasebook/phrasebook.json)."


class _Fail(Exception):
    def __init__(self, status: int, message: str, reason: str = "") -> None:
        super().__init__(message)
        self.status, self.message, self.reason = status, message, reason


def _fail_response(status: int, message: str, reason: str = "") -> JSONResponse:
    body: dict[str, Any] = {"ok": False, "message": message}
    if reason:
        body["reason"] = reason
    return JSONResponse(body, status_code=status)


async def _body(request: Request, limit: int = MAX_BODY_BYTES) -> dict[str, Any]:
    data = await request.body()
    if len(data) > limit:
        raise _Fail(413, f"Dữ liệu gửi lên quá lớn (tối đa {limit // 1024} KB).", "too_large")
    if not data:
        return {}
    try:
        val = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise _Fail(400, "JSON không hợp lệ.", "bad_json") from None
    if not isinstance(val, dict):
        raise _Fail(400, "Cần một đối tượng JSON.", "bad_json")
    return val


def _flag(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.lower() in ("1", "true", "yes"))


def _days(raw: str) -> int:
    try:
        return max(1, min(366, int(raw)))
    except (TypeError, ValueError):
        raise _Fail(400, "days phải là một số nguyên (số ngày, 1-366).", "bad_number") from None


def _lang(body: dict[str, Any], default: str | None = None) -> str:
    lang = body.get("lang", default)
    if not isinstance(lang, str) or not lang:
        raise _Fail(400, "Thiếu ngôn ngữ đang học (lang: en, zh, ko hoặc vi).", "bad_lang")
    return lang


def register_learn(app: FastAPI, be: Callable[[], Any]) -> None:
    def learn() -> Any:
        return be().learn

    async def run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run blocking learn code off the event loop; map its failures to JSON errors."""
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except SessionGone as exc:
            raise _Fail(404, str(exc), "session_gone") from None
        except FileNotFoundError:
            raise _Fail(404, NO_BOOK_VI, "no_phrasebook") from None

    @app.exception_handler(_Fail)
    async def _on_fail(_req: Request, exc: _Fail) -> JSONResponse:
        return _fail_response(exc.status, exc.message, exc.reason)

    # ------------------------------------------------------------------ content
    @app.get("/api/learn/phrasebook")
    async def phrasebook() -> dict[str, Any]:
        book = await run(learn().book)
        return {**book, "status": await run(learn().lang_status)}

    @app.get("/api/learn/status")
    async def learn_status() -> dict[str, Any]:
        return {"status": await run(learn().lang_status)}

    @app.get("/api/learn/overview")
    async def learn_overview(lang: str = "en") -> dict[str, Any]:
        return await run(views.overview, learn(), lang)

    @app.get("/api/learn/path")
    async def learn_path(lang: str = "en") -> dict[str, Any]:
        return await run(views.path, learn(), lang)

    @app.get("/api/learn/vocab")
    async def learn_vocab(lang: str = "en", meaning_lang: str = "en") -> dict[str, Any]:
        return await run(views.vocab, learn(), lang, meaning_lang)

    @app.get("/api/learn/dialogues")
    async def learn_dialogues(lang: str = "en", meaning_lang: str = "en") -> dict[str, Any]:
        return await run(views.dialogues, learn(), lang, meaning_lang)

    @app.get("/api/learn/sounds")
    async def learn_sounds(lang: str | None = None) -> dict[str, Any]:
        return await run(views.sounds, learn(), lang)

    @app.post("/api/learn/reload")
    async def learn_reload() -> dict[str, Any]:
        data = await run(learn().content.reload)
        return {
            "ok": True, "version": data.version, "warnings": list(data.warnings),
            "phrases": len(data.phrases), "lessons": len(data.lessons), "units": len(data.units),
            "words": len(data.words), "dialogues": len(data.dialogues), "sounds": sorted(data.sounds),
        }

    # ------------------------------------------------------- speak and practise
    @app.post("/api/learn/speak")
    async def learn_speak(request: Request) -> dict[str, Any]:
        """{lang, ref | phrase_id | word_id | card_id | text, slow?}: play one phrase, word or token."""
        body = await _body(request)
        lang = str(body.get("lang", "vi"))
        text, _roman, _ref = await run(learn().resolve, body, lang)
        return await run(learn().speak, text, lang, slow=_flag(body.get("slow")))

    @app.post("/api/learn/practice")
    async def learn_practice(request: Request) -> dict[str, Any]:
        """{lang, ref | phrase_id | word_id | card_id | text}: record one attempt, transcribe,
        score; a named item saves progress, a free text is scored only."""
        body = await _body(request)
        lang = str(body.get("lang", "vi"))
        text, _roman, ref = await run(learn().resolve, body, lang)
        be().mark_dirty()
        try:
            return await run(learn().practice, lang, ref=ref, text=None if ref else (text or None))
        finally:
            be().mark_dirty()

    @app.get("/api/learn/attempt")
    async def learn_attempt() -> dict[str, Any]:
        return await run(learn().attempt_info)

    @app.post("/api/learn/attempt/play")
    async def learn_attempt_play() -> dict[str, Any]:
        be().mark_dirty()
        try:
            return await run(learn().play_attempt)
        finally:
            be().mark_dirty()

    @app.delete("/api/learn/attempt")
    async def learn_attempt_forget() -> dict[str, Any]:
        return await run(learn().forget_attempt)

    # ----------------------------------------------------------------- sessions
    @app.post("/api/learn/session")
    async def session_start(request: Request) -> dict[str, Any]:
        body = await _body(request)
        return await run(learn().sessions.start, body)

    @app.get("/api/learn/session/{sid}")
    async def session_get(sid: str) -> dict[str, Any]:
        return await run(learn().sessions.get, sid)

    @app.post("/api/learn/session/{sid}/answer")
    async def session_answer(sid: str, request: Request) -> dict[str, Any]:
        body = await _body(request)
        be().mark_dirty()
        try:
            return await run(learn().sessions.answer, sid, body.get("exercise_id"), body.get("answer"))
        finally:
            be().mark_dirty()

    @app.post("/api/learn/session/{sid}/speak")
    async def session_speak(sid: str, request: Request) -> dict[str, Any]:
        body = await _body(request)
        part = body.get("part")
        return await run(
            learn().sessions.speak, sid, body.get("exercise_id"), slow=_flag(body.get("slow")),
            part=str(part) if part else None,
        )

    @app.post("/api/learn/session/{sid}/finish")
    async def session_finish(sid: str) -> dict[str, Any]:
        return await run(learn().sessions.finish, sid)

    @app.delete("/api/learn/session/{sid}")
    async def session_drop(sid: str) -> dict[str, Any]:
        return await run(learn().sessions.drop, sid)

    # ----------------------------------------------------------------- progress
    @app.get("/api/learn/progress")
    async def learn_progress(lang: str = "en") -> dict[str, Any]:
        return await run(learn().summary, lang)

    @app.post("/api/learn/progress/reset")
    async def learn_progress_reset() -> dict[str, Any]:
        """Erase the ACTIVE learner's progress (the profile itself stays)."""
        await run(learn().progress.reset)
        await run(learn().sessions.clear)
        return {"ok": True, "profile": await run(learn().progress.active_profile)}

    @app.get("/api/learn/stats")
    async def learn_stats(lang: str = "en", days: str = "30") -> dict[str, Any]:
        return await run(views.stats, learn(), lang, _days(days))

    @app.get("/api/learn/history")
    async def learn_history(days: str = "30") -> dict[str, Any]:
        return {"days": await run(learn().progress.history, _days(days)), "today": await run(learn().progress.today)}

    @app.get("/api/learn/achievements")
    async def learn_achievements() -> dict[str, Any]:
        items = await run(learn().progress.achievements)
        return {"achievements": items, "unlocked": sum(1 for a in items if a["unlocked"]), "total": len(items)}

    @app.get("/api/learn/review")
    async def learn_review(lang: str = "en") -> dict[str, Any]:
        return await run(views.review_info, learn(), lang)

    @app.post("/api/learn/goal")
    async def learn_goal(request: Request) -> dict[str, Any]:
        body = await _body(request)
        goal = await run(learn().progress.set_goal, body.get("goal_xp"))
        return {"ok": True, "goal_xp": goal, "today": await run(learn().progress.today)}

    @app.post("/api/learn/placement")
    async def learn_placement(request: Request) -> dict[str, Any]:
        """{lang, lesson_id}: start the path at this lesson (null / "" clears the choice)."""
        body = await _body(request)
        lang = learn().check_lang(_lang(body))  # pure check, no I/O
        lesson_id = body.get("lesson_id")
        if lesson_id:
            await run(learn().lesson, str(lesson_id))
        await run(learn().progress.set_start, lang, str(lesson_id) if lesson_id else None)
        return {"ok": True, "path": (await run(views.path, learn(), lang))["totals"]}

    # The first Learn screen's calls (kept as they were).
    @app.post("/api/learn/lesson/done")
    async def learn_lesson_done(request: Request) -> dict[str, Any]:
        body = await _body(request)
        return await run(learn().lesson_done, str(body.get("lang", "en")), str(body.get("lesson_id", "")))

    @app.get("/api/learn/quiz")
    async def learn_quiz(lang: str = "en", seed: int | None = None) -> dict[str, Any]:
        return {"questions": await run(learn().quiz, lang, seed)}

    @app.post("/api/learn/quiz/answer")
    async def learn_quiz_answer(request: Request) -> dict[str, Any]:
        body = await _body(request)
        return await run(
            learn().quiz_answer, str(body.get("lang", "en")), str(body.get("phrase_id", "")), bool(body.get("correct"))
        )

    # ----------------------------------------------------------------- profiles
    @app.get("/api/learn/profiles")
    async def profiles() -> dict[str, Any]:
        return await run(learn().progress.profiles)

    @app.post("/api/learn/profiles")
    async def profile_create(request: Request) -> dict[str, Any]:
        body = await _body(request)
        activate = body.get("activate", True) is not False
        profile = await run(
            learn().progress.create_profile, body.get("name"), color=body.get("color"), goal_xp=body.get("goal_xp"), activate=False
        )
        if activate:
            profile = await run(learn().activate_profile, profile["id"])
        return {"ok": True, "profile": profile, **(await run(learn().progress.profiles))}

    @app.post("/api/learn/profiles/import")
    async def profile_import(request: Request) -> dict[str, Any]:
        body = await _body(request, MAX_IMPORT_BYTES)
        data = body.get("data") if isinstance(body.get("data"), dict) else body
        profile = await run(learn().progress.import_profile, data, name=body.get("name"), activate=False)
        if _flag(body.get("activate")):
            profile = await run(learn().activate_profile, profile["id"])
        return {"ok": True, "profile": profile, **(await run(learn().progress.profiles))}

    @app.post("/api/learn/profiles/{pid}")
    async def profile_update(pid: str, request: Request) -> dict[str, Any]:
        body = await _body(request)
        if not any(k in body for k in ("name", "color", "goal_xp")):
            raise _Fail(400, "Cần ít nhất một trong: name, color, goal_xp.", "nothing_to_change")
        profile = await run(
            learn().progress.update_profile, pid, name=body.get("name"), color=body.get("color"), goal_xp=body.get("goal_xp")
        )
        return {"ok": True, "profile": profile, **(await run(learn().progress.profiles))}

    @app.post("/api/learn/profiles/{pid}/activate")
    async def profile_activate(pid: str) -> dict[str, Any]:
        profile = await run(learn().activate_profile, pid)
        return {"ok": True, "profile": profile, **(await run(learn().progress.profiles))}

    @app.post("/api/learn/profiles/{pid}/delete")
    async def profile_delete(pid: str, request: Request) -> dict[str, Any]:
        body = await _body(request)
        return {"ok": True, **(await run(learn().delete_profile, pid, body.get("confirm") is True))}

    @app.get("/api/learn/profiles/{pid}/export")
    async def profile_export(pid: str) -> Response:
        data = await run(learn().progress.export_profile, pid)
        return Response(
            json.dumps(data, ensure_ascii=False, indent=1),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="medivoice_hoc_{pid}_{data["exported"]}.json"',
                "Cache-Control": "no-store",
            },
        )

    # ------------------------------------------------------ "Câu của tôi"
    @app.get("/api/learn/my")
    async def my_list() -> dict[str, Any]:
        return await run(learn().my_list)

    @app.get("/api/learn/my/candidates")
    async def my_candidates() -> dict[str, Any]:
        return {"turns": await run(learn().my_candidates)}

    @app.post("/api/learn/my")
    async def my_save(request: Request) -> dict[str, Any]:
        body = await _body(request)
        return await run(learn().my_save, body.get("request_id"))

    @app.delete("/api/learn/my/{card_id}")
    async def my_delete(card_id: str) -> dict[str, Any]:
        return await run(learn().my_delete, card_id)

    # ---------------------------------------------------------------- fake only
    @app.post("/api/learn/fake/seed")
    async def learn_fake_seed(request: Request) -> dict[str, Any]:
        """Fake mode only: two weeks of scripted progress (screenshots, UI work)."""
        if not be().fake:
            raise _Fail(404, "Chỉ có ở chế độ giả lập.", "not_fake")
        body = await _body(request)
        try:
            days = int(body.get("days", 14))
            seed = int(body.get("seed", 7))
        except (TypeError, ValueError):
            raise _Fail(400, "days và seed phải là số nguyên.", "bad_number") from None
        return await run(seed_demo, learn(), days=days, seed=seed)


register = register_learn
