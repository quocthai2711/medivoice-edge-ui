// Tập kí: practise one sign at a time on the Kí hiệu screen, without switching to the guide page.
//
// Right of the camera: the chosen sign as the guide shows it (skeleton animation of a real signer,
// ① Bắt đầu / ② Kết thúc pictures, numbered steps, the added motion of a marked simple-set sign),
// drawn by the guide's own code (sign/guideDraw.js) from the guide's own data (sign/guideData.ts).
// Under the camera: what the trained model read when the learner signed, its first three readings,
// and "Đúng rồi" / "Máy đọc thành X". That is the model's reading, not a grade of the signing.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, CircleAlert, CircleCheck } from "lucide-react";
import { Dots } from "../ui";
import { type GuideColors, type GuideSign, decodeForm, drawForm, frameAt, signSteps } from "../sign/guideDraw.js";
import { loadGuidePack } from "../sign/guideData.ts";
import { type Pack, gloss } from "../sign/lexicon.ts";
import type { LiveCallbacks } from "../sign/live.ts";
import { signModelId } from "../sign/models.ts";
import { type NeuralRecognizer, conceptForLabel } from "../sign/neural.ts";
import { type Verdict, practiceVerdict, step } from "../sign/practice.ts";
import type { LiveSign } from "../sign/stream.ts";
import type { Recognition } from "../sign/types.ts";

/** The guide's light colours (huong-dan-ki-hieu.html: --bone, --dom, --non, --paper2, --line). */
const COLORS: GuideColors = { bone: "#9aa8bd", dom: "#1f5bd8", non: "#0f8a47", paper2: "#f6f9fc", line: "#d8e1ec" };
/** Shared with the guide page (same origin): Soi gương / Chậm ½ carry over both ways. */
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

export interface Attempt {
  id: number;
  /** signing: hands up; reading: a sign split by a pause is being read again whole; done. */
  phase: "signing" | "reading" | "done";
  readings: Recognition[];
  /** Pieces the segmenter cut the attempt into (a pause inside the sign makes two). */
  pieces: number;
  /** Model concept of the sign being practised when the attempt started. */
  target: string;
  verdict: Verdict | null;
}

export interface Practice {
  /** Practicable signs (in the model and with a clip), guide order; null while loading. */
  signs: GuideSign[] | null;
  error: string;
  /** `signs` after the "added motion only" filter. */
  list: GuideSign[];
  target: GuideSign | null;
  index: number;
  pick: (label: string) => void;
  move: (by: number) => void;
  marksOnly: boolean;
  setMarksOnly: (v: boolean) => void;
  markCount: number;
  attempt: Attempt | null;
  /** Attempts at the current target that the model read at all, and how many it read as the target. */
  tally: { n: number; ok: number };
  /** Model concept → guide sign (to name a reading and open its pictures). */
  byConcept: Map<string, GuideSign>;
  /** The live controller's callbacks while practising. */
  cb: LiveCallbacks;
  labelLang: string;
  pack: Pack;
}

/** Practice state of the Kí hiệu screen: the sign list of the current language (simple set, loaded
 *  when practice is first opened), the chosen sign (remembered per model), and the attempts. */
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
      .catch((e: unknown) => alive && setLoaded({ key, signs: null, error: e instanceof Error ? e.message : String(e) }));
    return () => {
      alive = false;
    };
  }, [active, pack.id]);

  // Only signs the loaded model knows; a mark the guide lacks but the model has is added from its metadata.
  const meta = neural && neural.meta.pack === modelId ? neural.meta : null;
  const signs = useMemo(() => {
    if (loaded.key !== pack.id || !loaded.signs) return null;
    const labels = meta ? new Set(meta.labels.map(nfc)) : null;
    return loaded.signs
      .filter((s) => !labels || labels.has(nfc(s.label)))
      .map((s) => {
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
  const move = useCallback((by: number) => list.length && pick(list[step(Math.max(0, index), by, list.length)].label), [list, index, pick]);

  const lang = neural?.lang ?? pack.spoken;
  const concept = useCallback((label: string) => conceptForLabel(label, lang), [lang]);
  const byConcept = useMemo(() => new Map((signs ?? []).map((s) => [concept(s.label), s])), [signs, concept]);
  const targetConcept = target ? concept(target.label) : "";

  // ------------------------------------------------------------ attempts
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

  // a new sign to practise: the last result was about the old one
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
        // The learner makes one sign per attempt. A pause inside it makes the segmenter cut it in
        // pieces (and the sentence decoder may keep them as two words), so the attempt is read
        // again as one clip, from the first piece's start to the last piece's end.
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

// ======================================================================= guide panel

export function PracticePanel({ p }: { p: Practice }) {
  const [prefs, setPrefs] = useState(readPrefs);
  const [form, setForm] = useState(0);
  const big = useRef<HTMLCanvasElement>(null);
  const k0 = useRef<HTMLCanvasElement>(null);
  const k1 = useRef<HTMLCanvasElement>(null);
  const s = p.target;
  const forms = s?.forms ?? [];
  const fm = forms[form] ?? forms[0];
  useEffect(() => setForm(0), [s]);
  const toggle = (k: "mirror" | "slow") =>
    setPrefs((v) => {
      const next = { ...v, [k]: !v[k] };
      savePrefs(next);
      return next;
    });

  // the animation loops; the two still pictures are drawn again only when their size changes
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
        return; // a damaged clip: leave the pictures empty
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [fm, prefs.mirror, prefs.slow]);

  const st = s && fm ? signSteps(s, fm) : null;
  const other = p.pack.id === "asl" ? "vi" : "en";
  // the sign's word in the other language (not repeated when it is the same, as for letters)
  const tr = s ? (p.pack.id === "asl" ? s.vi : s.en) : "";
  const showTr = tr && nfc(tr).toLocaleLowerCase() !== nfc(s!.label).toLocaleLowerCase() ? tr : "";
  return (
    <section className="panel df-box df-practicebox" aria-label="Tập kí">
      <div className="pr-nav">
        <button className="btn btn-quiet btn-sm" onClick={() => p.move(-1)} disabled={p.list.length < 2} aria-label="Kí hiệu trước" title="Kí hiệu trước">
          <ChevronLeft size={18} aria-hidden />
        </button>
        <select className="pr-select" value={s?.label ?? ""} onChange={(e) => p.pick(e.target.value)} aria-label="Chọn kí hiệu để tập" disabled={!p.list.length}>
          {p.list.map((x, i) => (
            <option key={x.label} value={x.label} lang={p.labelLang}>
              {`${i + 1}. ${x.label}${x.mark ? " ＋" : ""}`}
            </option>
          ))}
        </select>
        <button className="btn btn-quiet btn-sm" onClick={() => p.move(1)} disabled={p.list.length < 2} aria-label="Kí hiệu sau" title="Kí hiệu sau">
          <ChevronRight size={18} aria-hidden />
        </button>
      </div>
      <label className="pr-filter" title={p.markCount ? "" : "Bộ này không có kí hiệu nào có động tác thêm"}>
        <input type="checkbox" checked={p.marksOnly} disabled={!p.markCount} onChange={(e) => p.setMarksOnly(e.target.checked)} />
        <span>{`Chỉ các kí hiệu có động tác thêm (${p.markCount})`}</span>
      </label>

      {!s ? (
        <div className="pr-empty">
          {p.error ? <p>{`Không tải được hướng dẫn (${p.error}).`}</p> : <Dots label="đang tải" />}
        </div>
      ) : (
        <>
          <div className="pr-title">
            <h2 className="pr-name" lang={p.labelLang}>
              {s.label}
            </h2>
            {showTr && (
              <span className="pr-tr" lang={other}>
                {showTr}
              </span>
            )}
            <span className="pr-count num">{`${p.index + 1}/${p.list.length}`}</span>
          </div>
          <div className="pr-stage">
            <canvas ref={big} className="pr-anim" role="img" aria-label="Hình động của kí hiệu" />
            <div className="pr-keys">
              <figure>
                <canvas ref={k0} aria-hidden />
                <figcaption>① Bắt đầu</figcaption>
              </figure>
              <figure>
                <canvas ref={k1} aria-hidden />
                <figcaption>② Kết thúc</figcaption>
              </figure>
            </div>
          </div>
          <div className="pr-tools">
            <button className="btn btn-quiet btn-sm" aria-pressed={prefs.mirror} onClick={() => toggle("mirror")} title="Lật trái phải như nhìn gương, để tập theo">
              Soi gương
            </button>
            <button className="btn btn-quiet btn-sm" aria-pressed={prefs.slow} onClick={() => toggle("slow")}>
              Chậm ½
            </button>
            {forms.length > 1 && (
              <button className="btn btn-quiet btn-sm" onClick={() => setForm((f) => (f + 1) % forms.length)}>
                {`Xem cách kí khác (${form + 1}/${forms.length})`}
              </button>
            )}
          </div>
          {st && (
            <ol className="pr-steps">
              {st.steps.map((x, i) => (
                <li key={i} lang="vi">
                  {x}
                </li>
              ))}
              {st.mark && (
                <li className="pr-mark">
                  <b>Động tác thêm (chỉ bản đơn giản, để máy dễ phân biệt):</b> <span lang="vi">{st.mark}</span>
                </li>
              )}
            </ol>
          )}
          {s.acc && s.acc.n > 0 && (
            <p className="pr-acc">
              {`Với video thử của người kí trong dữ liệu, máy đọc đúng kí hiệu này ${pct(s.acc.top1)} (${s.acc.n} video).`}
              {s.mix?.length ? (
                <>
                  {" "}
                  <span>Hay nhầm với:</span>{" "}
                  <span lang={p.labelLang}>{s.mix.join(", ")}</span>
                </>
              ) : null}
            </p>
          )}
        </>
      )}
    </section>
  );
}

// ======================================================================= result under the camera

export function PracticeResult({ p, hasModel }: { p: Practice; hasModel: boolean }) {
  const a = p.attempt;
  const v = a?.phase === "done" ? a.verdict : null;
  const name = (concept: string) => p.byConcept.get(concept)?.label ?? gloss(p.pack, concept);
  const target = p.target;
  if (!hasModel) return null;
  return (
    <div className="pr-result" aria-live="polite">
      {!a && <p className="df-placeholder">Kí theo hình bên cạnh, xong thì hạ tay xuống. Máy sẽ cho biết nó đọc ra kí hiệu nào.</p>}
      {a && a.phase !== "done" && (
        <p className="df-muted">
          <Dots label="đang đọc" /> {a.phase === "reading" ? "Đang đọc lại cả lần kí…" : "Đang kí… hạ tay xuống khi xong."}
        </p>
      )}
      {v && v.kind === "none" && <p className="pr-verdict pr-none">Máy chưa đọc ra kí hiệu nào. Giữ tay trong khung hình, kí rồi hạ tay xuống.</p>}
      {a && v && v.main && target && (
        <>
          <div className={`pr-verdict pr-${v.kind}`}>
            {v.kind === "right" ? <CircleCheck size={28} aria-hidden /> : <CircleAlert size={28} aria-hidden />}
            <div>
              <div className="pr-verdict-line">
                {v.kind === "right" ? (
                  <b>Đúng rồi</b>
                ) : (
                  <>
                    <b>Máy đọc thành</b>{" "}
                    <b className="pr-read" lang={p.labelLang}>
                      {name(v.main.nbest[0].concept)}
                    </b>
                  </>
                )}
              </div>
              <div className="pr-verdict-sub">
                {v.kind === "right" ? (
                  <>
                    <span>Máy đọc ra:</span>{" "}
                    <span lang={p.labelLang}>{target.label}</span> <span className="num">{pct(v.main.nbest[0].p)}</span>
                  </>
                ) : v.rank > 1 ? (
                  <>
                    <span lang={p.labelLang}>{target.label}</span> <span>{`đứng thứ ${v.rank} trong 3 cách đọc của máy.`}</span>
                  </>
                ) : (
                  <>
                    <span lang={p.labelLang}>{target.label}</span> <span>không có trong 3 cách đọc đầu của máy.</span>
                  </>
                )}
                {v.unsure && <span> · máy chưa chắc chắn</span>}
              </div>
            </div>
            {v.kind === "right" && p.list.length > 1 && (
              <button className="btn btn-primary btn-sm pr-next" onClick={() => p.move(1)}>
                Kí hiệu tiếp <ChevronRight size={16} aria-hidden />
              </button>
            )}
          </div>
          {v.count > 1 && <p className="df-muted">{`Máy thấy ${v.count} kí hiệu trong lần kí này. Kí một kí hiệu rồi hạ tay xuống.`}</p>}
          {v.count === 1 && a.pieces > 1 && <p className="df-muted">Có chỗ dừng giữa lần kí; máy đã đọc cả lần kí như một kí hiệu.</p>}
          <ol className="pr-top3" aria-label="Ba cách đọc đầu của máy">
            {v.main.nbest.slice(0, 3).map((c) => {
              const g = p.byConcept.get(c.concept);
              const mine = g === target;
              return (
                <li key={c.concept} data-target={mine || undefined}>
                  <span className="pr-top3-name" lang={p.labelLang}>
                    {name(c.concept)}
                  </span>
                  <span className="pr-bar" aria-hidden>
                    <u style={{ width: pct(c.p) }} />
                  </span>
                  <span className="num pr-p">{pct(c.p)}</span>
                  {g && !mine ? (
                    <button className="btn btn-ghost btn-sm" onClick={() => p.pick(g.label)} title="Xem hình kí hiệu này">
                      Xem
                    </button>
                  ) : (
                    <span className="pr-x" />
                  )}
                </li>
              );
            })}
          </ol>
        </>
      )}
      <p className="pr-note">
        {p.tally.n > 0 && <span className="num">{`Kí hiệu này: máy đọc đúng ${p.tally.ok}/${p.tally.n} lần. `}</span>}
        Đây là cách máy đọc, không phải chấm điểm cách kí.
      </p>
    </div>
  );
}
