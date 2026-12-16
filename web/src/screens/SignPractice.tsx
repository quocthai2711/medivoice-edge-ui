// Tập kí: practise one sign at a time with BOTH the reference video/animation AND live camera
// always visible at the same time:
// - Vocabulary selector sits at the TOP.
// - Portrait (phone/iPad): reference video ON TOP, camera BELOW (both fit in view).
// - Landscape (phone/iPad/laptop): reference video LEFT, camera RIGHT (split side-by-side).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, CircleAlert, CircleCheck, Info, PlayCircle } from "lucide-react";
import { Dots } from "../ui";
import { type GuideColors, type GuideSign, decodeForm, drawForm, frameAt, signSteps } from "../sign/guideDraw.js";
import { loadGuidePack } from "../sign/guideData.ts";
import { CONCEPTS, type Pack, gloss } from "../sign/lexicon.ts";
import type { LiveCallbacks } from "../sign/live.ts";
import { signModelId } from "../sign/models.ts";
import { type NeuralRecognizer, conceptForLabel } from "../sign/neural.ts";
import { type Verdict, practiceVerdict, step } from "../sign/practice.ts";
import type { LiveSign } from "../sign/stream.ts";
import type { Recognition } from "../sign/types.ts";

const COLORS: GuideColors = { bone: "#9aa8bd", dom: "#1f5bd8", non: "#0f8a47", paper2: "#f6f9fc", line: "#d8e1ec" };
const PREFS_KEY = "mv-guide";
const SAVED_KEY = "mv.sign.practice";

const nfc = (s: string) => s.normalize("NFC");

function readPrefs(): { mirror: boolean; slow: boolean } {
  try {
    const s = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") as { mirror?: boolean; slow?: boolean };
    return { mirror: "mirror" in s ? !!s.mirror : true, slow: !!s.slow };
  } catch {
    return { mirror: true, slow: false };
  }
}
function savePrefs(p: { mirror: boolean; slow: boolean }): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(p));
  } catch {
    /* private window */
  }
}
function readSaved(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem(SAVED_KEY) || "{}") as Record<string, string>;
  } catch {
    return {};
  }
}

function fallbackSigns(pack: Pack): GuideSign[] {
  const seen = new Set<string>();
  const out: GuideSign[] = [];
  for (const letter of pack.letters) {
    const key = nfc(letter).toLocaleLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ label: letter, cat: "letter", vi: letter, en: letter, forms: [] });
  }
  for (const c of CONCEPTS) {
    const label = pack.id === "asl" ? c.m.en : c.m.vi;
    const key = nfc(label).toLocaleLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ label, cat: c.cat, vi: c.m.vi, en: c.m.en, forms: [] });
  }
  return out;
}

export interface Attempt {
  id: number;
  phase: "signing" | "reading" | "done";
  readings: Recognition[];
  pieces: number;
  target: string;
  verdict: Verdict | null;
}

export interface Practice {
  signs: GuideSign[] | null;
  error: string;
  list: GuideSign[];
  target: GuideSign | null;
  index: number;
  pick: (label: string) => void;
  move: (by: number) => void;
  marksOnly: boolean;
  setMarksOnly: (v: boolean) => void;
  markCount: number;
  attempt: Attempt | null;
  tally: { n: number; ok: number };
  byConcept: Map<string, GuideSign>;
  cb: LiveCallbacks;
  labelLang: string;
  pack: Pack;
}

export function usePractice({ active, pack, neural }: { active: boolean; pack: Pack; neural: NeuralRecognizer | null }): Practice {
  const modelId = signModelId(pack.id);
  const [loaded, setLoaded] = useState<{ key: string; signs: GuideSign[] | null; error: string }>({ key: "", signs: null, error: "" });
  useEffect(() => {
    if (!active) return;
    let alive = true;
    const key = pack.id;
    setLoaded((l) => (l.key === key ? l : { key, signs: null, error: "" }));
    loadGuidePack(pack.id)
      .then((p) => alive && setLoaded({ key, signs: p.signs.filter((s) => !s.skip && s.forms.length > 0), error: "" }))
      .catch((e: unknown) =>
        alive && setLoaded({ key, signs: fallbackSigns(pack), error: e instanceof Error ? e.message : String(e) }),
      );
    return () => {
      alive = false;
    };
  }, [active, pack]);

  const meta = neural && neural.meta.pack === modelId ? neural.meta : null;
  const signs = useMemo(() => {
    if (loaded.key !== pack.id || !loaded.signs) return null;
    const labels = meta ? new Set(meta.labels.map(nfc)) : null;
    const filtered = loaded.signs.filter((s) => !labels || labels.has(nfc(s.label)));
    const source = filtered.length ? filtered : loaded.signs;
    return source.map((s) => {
      const id = !s.mark ? meta?.marks?.signs[s.label] : undefined;
      const m = id ? meta?.marks?.marks[id] : undefined;
      return m ? { ...s, mark: { id: id!, name: m.vi, how: m.how } } : s;
    });
  }, [loaded, pack.id, meta]);

  const [marksOnly, setMarksOnlyState] = useState(false);
  const markCount = useMemo(() => signs?.filter((s) => s.mark).length ?? 0, [signs]);
  const list = useMemo(() => (signs ? (marksOnly && markCount ? signs.filter((s) => s.mark) : signs) : []), [signs, marksOnly, markCount]);

  const [saved, setSaved] = useState<Record<string, string>>(readSaved);
  const target = list.find((s) => s.label === saved[modelId]) ?? list[0] ?? null;
  const index = target ? list.indexOf(target) : -1;

  const pick = useCallback(
    (label: string) => {
      const s = signs?.find((x) => x.label === label);
      if (!s) return;
      if (!s.mark) setMarksOnlyState(false);
      setSaved((m) => {
        const next = { ...m, [modelId]: label };
        try {
          localStorage.setItem(SAVED_KEY, JSON.stringify(next));
        } catch {
          /* private window */
        }
        return next;
      });
    },
    [signs, modelId],
  );
  const move = useCallback(
    (by: number) => {
      if (!list.length) return;
      pick(list[step(Math.max(0, index), by, list.length)].label);
    },
    [list, index, pick],
  );

  const lang = neural?.lang ?? pack.spoken;
  const concept = useCallback((label: string) => conceptForLabel(label, lang), [lang]);
  const byConcept = useMemo(() => new Map((signs ?? []).map((s) => [concept(s.label), s])), [signs, concept]);
  const targetConcept = target ? concept(target.label) : "";

  const [attempt, setAttemptState] = useState<Attempt | null>(null);
  const [tally, setTally] = useState({ target: "", n: 0, ok: 0 });
  const cur = useRef<Attempt | null>(null);
  const pieces = useRef<LiveSign[]>([]);
  const seq = useRef(0);
  const targetRef = useRef(targetConcept);
  const neuralRef = useRef(neural);
  neuralRef.current = neural;
  const setAttempt = (a: Attempt | null) => {
    cur.current = a;
    setAttemptState(a);
  };
  const setAttemptRef = useRef(setAttempt);
  setAttemptRef.current = setAttempt;

  useEffect(() => {
    targetRef.current = targetConcept;
    pieces.current = [];
    setAttemptRef.current(null);
  }, [targetConcept]);

  const cb = useMemo<LiveCallbacks>(() => {
    const fresh = (): Attempt => ({ id: ++seq.current, phase: "signing", readings: [], pieces: 0, target: targetRef.current, verdict: null });
    const finish = (id: number, readings: Recognition[]) => {
      const a = cur.current;
      if (!a || a.id !== id) return;
      const verdict = practiceVerdict(readings, a.target);
      setAttemptRef.current({ ...a, phase: "done", readings, verdict });
      if (verdict.kind !== "none")
        setTally((t) => {
          const ok = verdict.kind === "right" ? 1 : 0;
          return t.target === a.target ? { target: a.target, n: t.n + 1, ok: t.ok + ok } : { target: a.target, n: 1, ok };
        });
    };
    return {
      onStart: () => {
        const a = cur.current;
        if (!a || a.phase === "done") setAttemptRef.current(fresh());
      },
      onSign: (rec, frames, _body, info) => {
        pieces.current.push({ frames, info, rec });
        const a = cur.current && cur.current.phase !== "done" ? cur.current : fresh();
        setAttemptRef.current({ ...a, readings: [...a.readings, rec], pieces: a.pieces + 1 });
      },
      onUtterance: (frames) => {
        const a = cur.current && cur.current.phase !== "done" ? cur.current : fresh();
        const signs = pieces.current;
        pieces.current = [];
        cur.current = a;
        const nn = neuralRef.current;
        if (signs.length > 1 && nn) {
          setAttemptRef.current({ ...a, phase: "reading" });
          const t0 = signs[0].frames[0].t;
          const t1 = signs[signs.length - 1].frames[signs[signs.length - 1].frames.length - 1].t;
          void nn
            .classify(frames.filter((f) => f.t >= t0 && f.t <= t1))
            .then((r) => finish(a.id, [r]))
            .catch(() => finish(a.id, signs.map((s) => s.rec)));
        } else finish(a.id, signs.map((s) => s.rec));
      },
    };
  }, []);

  return {
    signs,
    error: loaded.key === pack.id ? loaded.error : "",
    list,
    target,
    index,
    pick,
    move,
    marksOnly: marksOnly && markCount > 0,
    setMarksOnly: setMarksOnlyState,
    markCount,
    attempt,
    tally: tally.target === targetConcept ? tally : { n: 0, ok: 0 },
    byConcept,
    cb,
    labelLang: pack.id === "asl" ? "en" : "vi",
    pack,
  };
}

const pct = (p: number) => `${Math.round(p * 100)}%`;

// ======================================================================= TOP vocabulary bar

/** Vocabulary selector pinned at the top of Tập kí. */
export function PracticeTopBar({ p }: { p: Practice }) {
  const s = p.target;
  return (
    <div className="pr-topbar">
      <div className="pr-nav">
        <button
          type="button"
          className="btn btn-quiet btn-sm"
          onClick={() => p.move(-1)}
          disabled={p.list.length < 2}
          aria-label="Kí hiệu trước"
          title="Kí hiệu trước"
        >
          <ChevronLeft size={18} aria-hidden />
        </button>
        <div className="pr-select-wrap">
          <span className="pr-select-face" aria-hidden>
            <span className="pr-select-text" lang={p.labelLang}>
              {s ? `${p.index + 1}. ${s.label}${s.mark ? " ＋" : ""}` : "Chọn từ vựng"}
            </span>
            <ChevronDown size={16} />
          </span>
          <select
            className="pr-select"
            value={s?.label ?? ""}
            onChange={(e) => p.pick(e.target.value)}
            aria-label="Chọn từ vựng"
            disabled={!p.list.length}
          >
            {p.list.map((x, i) => (
              <option key={x.label} value={x.label} lang={p.labelLang}>
                {`${i + 1}. ${x.label}${x.mark ? " ＋" : ""}`}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          className="btn btn-quiet btn-sm"
          onClick={() => p.move(1)}
          disabled={p.list.length < 2}
          aria-label="Kí hiệu sau"
          title="Kí hiệu sau"
        >
          <ChevronRight size={18} aria-hidden />
        </button>
      </div>
      {p.markCount > 0 && (
        <label className="pr-filter">
          <input type="checkbox" checked={p.marksOnly} onChange={(e) => p.setMarksOnly(e.target.checked)} />
          <span>{`Động tác thêm (${p.markCount})`}</span>
        </label>
      )}
    </div>
  );
}

// ======================================================================= Reference Video / Guide box (always visible)

/** Reference video / animation box — sits ON TOP in portrait and LEFT in landscape. */
export function PracticeVideoBox({ p }: { p: Practice }) {
  const [prefs, setPrefs] = useState(readPrefs);
  const [form, setForm] = useState(0);
  const [showSteps, setShowSteps] = useState(false);
  const big = useRef<HTMLCanvasElement>(null);
  const k0 = useRef<HTMLCanvasElement>(null);
  const k1 = useRef<HTMLCanvasElement>(null);
  const s = p.target;
  const forms = s?.forms ?? [];
  const fm = forms[form] ?? forms[0];

  useEffect(() => {
    setForm(0);
    setShowSteps(false);
  }, [s]);

  const toggle = (k: "mirror" | "slow") =>
    setPrefs((v) => {
      const next = { ...v, [k]: !v[k] };
      savePrefs(next);
      return next;
    });

  useEffect(() => {
    if (!fm) return;
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const opts = { trail: true, mirror: prefs.mirror, col: COLORS };
    const t0 = performance.now();
    let raf = 0;
    let stamp = "";
    const tick = (now: number) => {
      try {
        const d = decodeForm(fm);
        if (big.current) drawForm(big.current, fm, reduce ? d.hold : frameAt(fm, now - t0, prefs.slow), opts);
        const sz = `${k0.current?.clientWidth}x${k0.current?.clientHeight}`;
        if (sz !== stamp) {
          stamp = sz;
          if (k0.current) drawForm(k0.current, fm, d.k0, opts);
          if (k1.current) drawForm(k1.current, fm, d.k1, opts);
        }
      } catch {
        return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [fm, prefs.mirror, prefs.slow]);

  const st = s && fm ? signSteps(s, fm) : null;
  const other = p.pack.id === "asl" ? "vi" : "en";
  const tr = s ? (p.pack.id === "asl" ? s.vi : s.en) : "";
  const showTr = tr && nfc(tr).toLocaleLowerCase() !== nfc(s!.label).toLocaleLowerCase() ? tr : "";

  return (
    <section className="panel df-box pr-ref-box" aria-label="Video hướng dẫn mẫu">
      <div className="pr-ref-head">
        <div className="pr-ref-title">
          <span className="pr-ref-badge">Video mẫu</span>
          {s && (
            <strong className="pr-ref-name" lang={p.labelLang}>
              {s.label}
            </strong>
          )}
          {showTr && (
            <span className="pr-tr" lang={other}>
              {showTr}
            </span>
          )}
          {s && <span className="pr-count num">{`${p.index + 1}/${p.list.length}`}</span>}
        </div>
        <div className="pr-ref-tools">
          {fm && (
            <>
              <button
                type="button"
                className="btn btn-quiet btn-xs"
                aria-pressed={prefs.mirror}
                onClick={() => toggle("mirror")}
              >
                Gương
              </button>
              <button type="button" className="btn btn-quiet btn-xs" aria-pressed={prefs.slow} onClick={() => toggle("slow")}>
                ½×
              </button>
              {forms.length > 1 && (
                <button type="button" className="btn btn-quiet btn-xs" onClick={() => setForm((f) => (f + 1) % forms.length)}>
                  {`${form + 1}/${forms.length}`}
                </button>
              )}
              {st && (st.steps.length > 0 || st.mark) && (
                <button
                  type="button"
                  className="btn btn-quiet btn-xs"
                  aria-pressed={showSteps}
                  onClick={() => setShowSteps((v) => !v)}
                  title="Xem mô tả từng bước"
                >
                  <Info size={14} aria-hidden />
                </button>
              )}
            </>
          )}
        </div>
      </div>

      <div className="pr-ref-media">
        {!s ? (
          <div className="pr-ref-placeholder">
            <Dots label="đang tải" />
          </div>
        ) : fm ? (
          <>
            <div className="pr-stage-fill">
              <canvas ref={big} className="pr-anim-fill" role="img" aria-label={`Hình động kí hiệu ${s.label}`} />
              <div className="pr-keys-compact">
                <figure>
                  <canvas ref={k0} aria-hidden />
                  <figcaption>①</figcaption>
                </figure>
                <figure>
                  <canvas ref={k1} aria-hidden />
                  <figcaption>②</figcaption>
                </figure>
              </div>
            </div>
            {showSteps && st && (
              <div className="pr-steps-popover">
                <ol className="pr-steps">
                  {st.steps.map((x, i) => (
                    <li key={i} lang="vi">
                      {x}
                    </li>
                  ))}
                  {st.mark && (
                    <li className="pr-mark">
                      <b>Động tác thêm:</b> <span lang="vi">{st.mark}</span>
                    </li>
                  )}
                </ol>
              </div>
            )}
          </>
        ) : (
          <div className="pr-ref-placeholder">
            <PlayCircle size={34} aria-hidden />
            <strong lang={p.labelLang}>{s.label}</strong>
            <span>Chưa có mẫu video offline</span>
          </div>
        )}
      </div>
    </section>
  );
}

// ======================================================================= Live result overlay/bar on camera

export function PracticeResult({ p, hasModel }: { p: Practice; hasModel: boolean }) {
  const a = p.attempt;
  const v = a?.phase === "done" ? a.verdict : null;
  const name = (concept: string) => p.byConcept.get(concept)?.label ?? gloss(p.pack, concept);
  const target = p.target;
  if (!hasModel || !a) return null;
  return (
    <div className="pr-result" aria-live="polite">
      {a.phase !== "done" && (
        <p className="df-muted">
          <Dots label="đang đọc" /> {a.phase === "reading" ? "Đang đọc…" : "Đang kí…"}
        </p>
      )}
      {v && v.kind === "none" && <p className="pr-verdict pr-none">Chưa đọc ra kí hiệu</p>}
      {v && v.main && target && (
        <div className={`pr-verdict pr-${v.kind}`}>
          {v.kind === "right" ? <CircleCheck size={22} aria-hidden /> : <CircleAlert size={22} aria-hidden />}
          <div className="pr-verdict-text">
            <div className="pr-verdict-line">
              {v.kind === "right" ? (
                <b>Đúng rồi · {pct(v.main.nbest[0].p)}</b>
              ) : (
                <>
                  <b>Đọc thành</b>{" "}
                  <b className="pr-read" lang={p.labelLang}>
                    {name(v.main.nbest[0].concept)}
                  </b>
                </>
              )}
            </div>
          </div>
          {v.kind === "right" && p.list.length > 1 && (
            <button className="btn btn-primary btn-sm pr-next" onClick={() => p.move(1)}>
              Tiếp <ChevronRight size={15} aria-hidden />
            </button>
          )}
        </div>
      )}
    </div>
  );
}
