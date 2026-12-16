// The /api/learn/* contract as TypeScript (source of truth: the module docstring of
// src/web/learn_routes.py). Field names are the server's.

export type Lang = "vi" | "en" | "zh" | "ko";
export type Foreign = "en" | "zh" | "ko";
export type Speaker = "staff" | "patient" | "both" | "";
export type Skill = "listen" | "speak" | "read" | "write";

// ------------------------------------------------------------------ status, events, levels
export interface LangStatus {
  /** A voice exists for this language (false: listening exercises are not generated). */
  speak: boolean;
  /** A recogniser exists (false: no spoken exercises). */
  listen: boolean;
  /** false: the first spoken attempt loads a model (10-30 s). */
  loaded: boolean;
  /** "đang chuẩn bị" when the pair is not installed. */
  note: string;
}
export type StatusMap = Record<Lang, LangStatus>;

export interface Level {
  level: number;
  title_vi: string;
  title_en: string;
  xp: number;
  floor: number;
  next: number | null;
  to_next: number;
  progress: number;
  max_level: number;
}
export interface Today {
  xp: number;
  goal_xp: number;
  streak: number;
  total_xp: number;
  goal_met?: boolean;
}
export interface Achievement {
  id: string;
  icon: string;
  group: "lessons" | "streak" | "content" | "skills" | "languages";
  title_vi: string;
  desc_vi: string;
  title_en: string;
  target: number;
  value: number;
  unlocked: string | null;
}
/** Returned by every call that records progress. */
export interface Events {
  new_achievements: Achievement[];
  level_up: Level | null;
  goal_reached: boolean;
  today: Today | null;
}
/** Spaced-repetition state of one item. Boxes are due after 0 / 1 / 3 / 7 / 16 days. */
export interface SrsItem {
  box: number;
  due: string;
  best: number;
  last: number;
  attempts: number;
  stars: number;
  ok?: number;
  seen?: string;
  day?: string;
  up?: string;
}

// ------------------------------------------------------------------ profiles
export interface Profile {
  id: string;
  name: string;
  color: number;
  created: string;
  goal_xp: number;
  xp: number;
  today_xp: number;
  streak: number;
  level: Level;
  last_day: string | null;
  languages: Lang[];
  active: boolean;
}
export interface Profiles {
  active: string;
  max: number;
  profiles: Profile[];
}

// ------------------------------------------------------------------ content
export interface Phrase {
  id: string;
  category: string;
  speaker: "staff" | "patient" | "both";
  vi: string;
  en: string;
  zh: string;
  zh_pinyin: string;
  ko: string;
  ko_rr: string;
}
export interface Book {
  version: number;
  title_vi: string;
  notes: string;
  categories: { id: string; vi: string; en: string }[];
  phrases: Phrase[];
  lessons: { id: string; vi: string; en: string; icon: string; use_vi: string; unit?: string; level?: number; phrases: string[] }[];
  units?: { id: string; vi: string; en: string; lessons: string[] }[];
  native_review?: { id: string; lang: string; why: string }[];
  status: StatusMap;
}

export interface PathTotals {
  units_total: number;
  units_done: number;
  lessons_total: number;
  lessons_done: number;
  stars: number;
  stars_max: number;
  mastery: number;
  current_lesson: string | null;
  current_lesson_vi: string | null;
  current_unit: string | null;
  start_lesson: string | null;
}
export interface PathLesson {
  id: string;
  index: number;
  vi: string;
  en: string;
  icon: string;
  use_vi: string;
  level: number;
  unit: string;
  phrases: string[];
  count: number;
  /** "locked" is a display state only: the server does not refuse a session. */
  state: "locked" | "open" | "done";
  current: boolean;
  /** Before the placement start, not done. */
  skipped: boolean;
  stars: number;
  stars_max: number;
  mastery: number;
  seen: number;
  due: number;
  best_pct: number;
  runs: number;
  done_day: string | null;
  via: "session" | "stars" | "test" | "v1" | null;
}
export interface PathUnit {
  id: string;
  index: number;
  vi: string;
  en: string;
  state: "locked" | "open" | "done";
  lessons_total: number;
  lessons_done: number;
  stars: number;
  stars_max: number;
  mastery: number;
  done_day: string | null;
  test: { best_pct: number; passed_day: string | null };
  lessons: PathLesson[];
}
export interface PathView {
  lang: Lang;
  content_version: string;
  status: StatusMap;
  totals: PathTotals;
  units: PathUnit[];
}

export interface Counts {
  total: number;
  seen: number;
  learned: number;
  due: number;
  mastery: number;
}
export interface Overview {
  lang: Lang;
  fake: boolean;
  profile: Profile;
  level: Level;
  today: Required<Today>;
  status: StatusMap;
  path: PathTotals;
  continue: { lesson_id: string; lesson_vi: string; unit_id: string } | null;
  due: { count: number; phrases: number; words: number; my: number };
  phrases: Counts;
  words: Counts;
  my: { total: number; due: number };
  dialogues: number;
  new_learner: boolean;
  placement: { suggested: boolean; start_lesson: string | null };
  content: {
    version: string;
    phrases: number;
    lessons: number;
    units: number;
    words: number;
    topics: number;
    dialogues: number;
    sounds: Lang[];
    warnings: string[];
  };
  storage: {
    file: string;
    version: number;
    saved: boolean;
    save_error: string;
    recovered: { file: string; reason: string } | null;
    migrated_from_v1: boolean;
    backup: string | null;
  };
  achievements: { unlocked: number; total: number };
}

export interface VocabExample {
  ref: string;
  text: string;
  roman: string;
  meaning: string;
}
export interface VocabWord {
  id: string;
  ref: string;
  topic: string;
  text: string;
  roman: string;
  meaning: string;
  meaning_lang: Lang;
  texts: Record<Lang, string>;
  romans: { zh?: string; ko?: string };
  phrases: string[];
  examples: VocabExample[];
  homonyms: string[];
  state: SrsItem | null;
  strength: number;
  due: boolean;
}
export interface VocabTopic {
  id: string;
  vi: string;
  en: string;
  total: number;
  seen: number;
  learned: number;
  due: number;
  mastery: number;
  words: VocabWord[];
}
export interface VocabView {
  lang: Lang;
  meaning_lang: Lang;
  available: boolean;
  totals: { topics: number; words: number; seen: number; learned: number; due: number };
  status: StatusMap;
  content_version: string;
  topics: VocabTopic[];
}

export type Role = "staff" | "patient";
export interface DialogueTurn {
  speaker: Role;
  phrase_id: string;
  text: string;
  roman: string;
  meaning: string;
  meaning_lang: Lang;
}
export interface DialogueBest {
  best_pct: number;
  runs: number;
  day: string;
}
export interface Dialogue {
  id: string;
  vi: string;
  en: string;
  use_vi: string;
  icon: string;
  level: number;
  roles: Record<Role, number>;
  playable: boolean;
  turns: DialogueTurn[];
  best: Record<Role, DialogueBest | null>;
}
export interface DialoguesView {
  lang: Lang;
  available: boolean;
  status: StatusMap;
  content_version: string;
  dialogues: Dialogue[];
}

export interface SoundItem {
  id: string;
  symbol: string;
  example: string;
  roman: string;
  meaning_vi: string;
  meaning_en: string;
  tip_vi: string;
  tip_en: string;
}
export interface SoundsView {
  lang: Lang;
  available: boolean;
  intro_vi: string;
  intro_en: string;
  status: StatusMap;
  content_version: string;
  groups: { id: string; vi: string; en: string; items: SoundItem[] }[];
}

// ------------------------------------------------------------------ speaking
export interface SpeakResult {
  ok: boolean;
  message?: string;
  first_audio_ms?: number;
  slow?: boolean;
  seconds?: number;
  simulated?: boolean;
}
export interface ToneSlip {
  syllable: string;
  /** Tones 1-4, 0 neutral. */
  want: number;
  /** -1: no tone was written. */
  got: number;
}
/** One shown unit of the expected text: a word (vi, en), a character (zh), a syllable block (ko). */
export interface Token {
  t: string;
  sp: boolean;
  s: "ok" | "near" | "miss";
  ok: boolean;
  /** What the recogniser wrote (or the learner typed) there. */
  heard: string | null;
  /** Pinyin of the unit (zh). */
  r?: string;
  tone?: ToneSlip;
}
export interface Pace {
  attempt_s: number | null;
  reference_s: number | null;
  ratio: number | null;
  label: "slower" | "similar" | "faster" | null;
  hint: string;
  simulated?: boolean;
}
export interface AttemptInfo {
  available: boolean;
  seconds?: number;
  lang?: Lang;
  ref?: string | null;
  age_s?: number;
  /** 40 loudness values 0-1. */
  envelope?: number[];
  simulated?: boolean;
}

// ------------------------------------------------------------------ sessions
export type SessionMode = "lesson" | "review" | "quiz" | "unit_test" | "vocab" | "placement" | "roleplay" | "my" | "practice";
export type SkipKind = "speak" | "listen" | "type";
export type PracticeKind =
  | "card"
  | "listen_meaning"
  | "listen_text"
  | "text_meaning"
  | "meaning_pick"
  | "order"
  | "fill_choose"
  | "fill_type"
  | "dictation"
  | "speak";

/** Body of POST /api/learn/session (lang, meaning_lang and skip are added by the caller). */
export type SessionRequest =
  | { mode: "lesson"; lesson_id: string; size?: "normal" | "short" }
  | { mode: "review"; count?: number }
  | { mode: "quiz"; count?: number }
  | { mode: "unit_test"; unit_id: string }
  | { mode: "vocab"; topic_id: string; count?: number }
  | { mode: "placement" }
  | { mode: "roleplay"; dialogue_id: string; role: Role; reveal?: "full" | "meaning" }
  | { mode: "my"; count?: number }
  | { mode: "practice"; refs: string[]; kinds?: PracticeKind[] };

export interface TextIn {
  text: string;
  lang: Lang;
  roman?: string;
}
export interface Choice {
  id: string;
  text: string;
  lang?: Lang;
  roman?: string;
}
export type Verdict = "correct" | "near" | "wrong" | "seen";

interface ExBase {
  id: string;
  index: number;
  skills: Skill[];
  lang: Lang;
  meaning_lang: Lang;
  item: { type: "phrase" | "word" | "my"; category: string; new: boolean };
  /** POST .../speak works for this exercise before it is answered. */
  audio: boolean;
  done: boolean;
  skipped: boolean;
  verdict: Verdict | null;
}
export interface CardEx extends ExBase {
  kind: "card";
  ref: string;
  text: string;
  roman: string;
  meaning: string;
  speaker: Speaker;
}
export interface LineEx extends ExBase {
  kind: "line";
  ref: string;
  text: string;
  roman: string;
  meaning: string;
  speaker: Speaker;
  turn: number;
  autoplay: boolean;
}
export interface PickEx extends ExBase {
  kind: "listen_meaning" | "listen_text" | "text_meaning" | "meaning_pick";
  prompt: TextIn | null;
  choices: Choice[];
  autoplay?: boolean;
  speaker?: Speaker;
  turn?: number;
}
export interface OrderEx extends ExBase {
  kind: "order";
  prompt: TextIn;
  tiles: { id: string; text: string; roman?: string }[];
  joiner: " " | "";
  speaker?: Speaker;
  turn?: number;
}
export interface FillEx extends ExBase {
  kind: "fill";
  mode: "choose" | "type";
  prompt: TextIn;
  before: string;
  after: string;
  blank: { chars: number };
  choices?: Choice[];
  accepts?: ("script" | "roman")[];
  hint?: { text: string; lang: Lang };
  context?: { type: "phrase"; ref: string };
}
export interface DictationEx extends ExBase {
  kind: "dictation";
  meaning: { text: string; lang: Lang };
  accepts: ("script" | "roman")[];
  units: number;
  autoplay: boolean;
}
export interface MatchEx extends ExBase {
  kind: "match";
  left: { id: string; text: string; lang: Lang; roman?: string }[];
  right: { id: string; text: string; lang: Lang }[];
}
export interface SpeakEx extends ExBase {
  kind: "speak";
  ref: string;
  prompt: { text: string; lang: Lang };
  text: string | null;
  roman: string;
  reveal: "full" | "meaning";
  speaker: Speaker;
  turn?: number;
}
export type Exercise = CardEx | LineEx | PickEx | OrderEx | FillEx | DictationEx | MatchEx | SpeakEx;

export interface SessionState {
  total: number;
  graded: number;
  answered: number;
  skipped: number;
  seen: number;
  correct: number;
  pct: number;
  completed: boolean;
  perfect: boolean;
  stars: number;
  remaining: string[];
}
export interface Session {
  id: string;
  mode: SessionMode;
  lang: Lang;
  meaning_lang: Lang;
  seed: number;
  title_vi: string;
  params: Record<string, unknown>;
  profile_id: string;
  content_version: string;
  caps: { tts: boolean; asr: boolean; skip: SkipKind[] };
  exercises: Exercise[];
  state: SessionState;
  xp: number;
  finished: boolean;
  result: Finish | null;
  simulated: boolean;
}

export interface Solution {
  ref?: string;
  text?: string;
  roman?: string;
  meaning?: string;
  meaning_lang?: Lang;
  audio?: { lang: Lang; ref: string } | null;
  /** Other right answers (the meaning is a homonym). */
  also?: { ref: string; text: string; roman: string }[];
  /** match */
  pairs?: [string, string][];
  items?: Solution[];
}
export interface AnswerDetail {
  /** picks */
  chosen?: string;
  choice?: string;
  /** order */
  tiles?: { id: string; ok: boolean }[];
  order?: string[];
  /** typed and spoken */
  typed?: string;
  heard?: string;
  tokens?: Token[];
  extra?: number;
  hint?: string;
  input_mode?: "script" | "roman";
  score_loose?: number;
  answer?: string;
  accepted_as?: string;
  stars?: number;
  wrong_lang?: boolean;
  pace?: Pace;
  asr_ms?: number;
  /** match */
  pairs?: { left: string; right: string; ok: boolean }[];
  right?: number;
  total?: number;
}
export interface Answer extends Partial<Events> {
  ok: boolean;
  /** Spoken results that are not an answer: HTTP 200 with ok false. */
  reason?: "no_speech" | "not_ready" | "asr_error" | "no_phrase" | "no_attempt" | "audio_error";
  message?: string;
  skipped?: boolean;
  session_id: string;
  exercise_id: string;
  kind: Exercise["kind"];
  mode?: string;
  verdict?: Verdict;
  correct?: boolean;
  score?: number;
  stars?: number | null;
  first_try?: boolean;
  /** This answer was recorded (spaced repetition, skills, XP). */
  counted?: boolean;
  xp_gained?: number;
  detail?: AnswerDetail;
  solution?: Solution;
  items?: Record<string, SrsItem>;
  session: SessionState;
  simulated?: boolean;
  attempt?: AttemptInfo | null;
  pace?: Pace | null;
}

export interface ReviewRow {
  id: string;
  kind: Exercise["kind"];
  mode: string;
  refs: string[];
  text: string | null;
  meaning: string | null;
  verdict: Verdict | "skipped" | null;
  score: number | null;
  credit: number;
  tries: number;
}
export interface Placement {
  lesson_id: string | null;
  lesson_index: number;
  lesson_vi: string;
  unit_id: string | null;
  known_lessons: string[];
  checked_lessons: string[];
  skipped: number;
  all_known: boolean;
  message_vi: string;
}
export interface Finish extends Events {
  ok: boolean;
  session_id: string;
  mode: SessionMode;
  lang: Lang;
  title_vi: string;
  params: Record<string, unknown>;
  total: number;
  graded: number;
  answered: number;
  skipped: number;
  correct: number;
  pct: number;
  completed: boolean;
  perfect: boolean;
  /** null for a placement check. */
  stars: number | null;
  passed: boolean | null;
  xp_answers: number;
  xp_bonus: number;
  xp_total: number;
  today: Today;
  session_achievements: Achievement[];
  review: ReviewRow[];
  weak_refs: string[];
  lesson?: { id: string; stars: number; best: number; runs: number; done?: string; via?: string };
  first_time?: boolean;
  unit_done?: boolean;
  unit?: { id: string; test_best: number; test_passed?: string; done?: string };
  tested_out?: string[];
  dialogue?: { id: string; role: Role; best: number; runs: number; day: string };
  placement?: Placement;
}

// ------------------------------------------------------------------ progress
export interface HistoryDay {
  day: string;
  xp: number;
  answers: number;
  correct: number;
  goal_met: boolean;
  skills: Record<Skill, [number, number]>;
  langs: Partial<Record<Lang, number>>;
}
export interface Accuracy {
  answers: number;
  correct: number;
  accuracy: number | null;
}
export interface MasteryRow {
  id: string;
  vi: string;
  en: string;
  total?: number;
  seen?: number;
  learned?: number;
  mastery: number;
  state?: "locked" | "open" | "done";
  lessons_total?: number;
  lessons_done?: number;
  stars?: number;
  stars_max?: number;
}
export interface Stats {
  lang: Lang;
  profile: Profile;
  level: Level;
  today: Today;
  skills: Record<Skill, Accuracy>;
  kinds: Record<string, Accuracy>;
  missed: { token: string; count: number; last: string }[];
  counters: {
    lessons_done: number;
    perfect_lessons: number;
    roleplays: number;
    reviews: number;
    dictations: number;
    speak_good: number;
    goal_days: number;
    best_streak: number;
    my_phrases: number;
  };
  quiz: { answered: number; correct: number };
  history: HistoryDay[];
  mastery: { categories: MasteryRow[]; units: MasteryRow[]; topics: MasteryRow[] };
  totals: { phrases: Counts; words: Counts; path: PathTotals };
  languages: Partial<Record<Lang, number>>;
}
export interface AchievementsView {
  achievements: Achievement[];
  unlocked: number;
  total: number;
}
export interface ReviewInfo {
  lang: Lang;
  count: number;
  by_type: { phrase: number; word: number; my: number };
  items: { ref: string; type: "phrase" | "word" | "my"; text: string }[];
}

// ------------------------------------------------------------------ "Câu của tôi"
export interface MyCard {
  id: string;
  ref: string;
  created: string;
  texts: Partial<Record<Lang, string>>;
  langs: Lang[];
  source_lang: Lang;
  target_lang: Lang;
  advisory: boolean;
  reasons: string[];
  state: Partial<Record<Lang, SrsItem>>;
}
export interface MyList {
  cards: MyCard[];
  count: number;
  by_lang: Record<Lang, number>;
}
export interface Candidate {
  request_id: number;
  time: string;
  source_lang: Lang;
  target_lang: Lang;
  source_text: string;
  translated_text: string;
  advisory: boolean;
  reasons: string[];
  saved: boolean;
  too_long: boolean;
}
