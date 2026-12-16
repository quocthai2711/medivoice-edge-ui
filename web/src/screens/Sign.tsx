// Người Điếc — one shared screen between a Deaf patient and a doctor.
//
// Top: a large camera box (the patient signs; trained VSL / ASL model) and a microphone box (the
// doctor speaks or types). They take turns: starting one stops the other. Below: the
// conversation, card for card like the Hội thoại screen — source line above, translation in
// large type below, no "who said it" label.

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Camera, CameraOff, ChevronDown, Eraser, Globe, Hand, Mic, Moon, Pill, Send, Siren, Square, Sun, Sunrise, Sunset, TriangleAlert, Undo2, Users, X } from "lucide-react";
import { LANG_VI, post, type Snapshot, type Turn } from "../api";
import { Dots, SafetyLine, act, toast } from "../ui";
import { useCamera } from "../health/camera";
import { type Token, compose, spell } from "../sign/compose.ts";
import { type DoseTime, type MedCard, TIME_WORD, medLines, medTotal } from "../sign/deafkit.ts";
import { decode, phrasePrior } from "../sign/decoder.ts";
import { CONCEPT, CONCEPTS, LANGS, type Lang, type Pack, gloss, packById } from "../sign/lexicon.ts";
import { type LiveView, SignLive } from "../sign/live.ts";
import type { NeuralRecognizer } from "../sign/neural.ts";
import { loadModel, signModelId } from "../sign/models.ts";
import { signStatus, type SignStatus } from "../sign/store.ts";
import { route } from "../sign/text.ts";
import { type LiveSign, changed, decodeSentence } from "../sign/stream.ts";
import type { Candidate, FrameObs, Recognition } from "../sign/types.ts";
import "../sign/sign.css";
import { type Practice, PracticeResult, PracticeTopBar, PracticeVideoBox, usePractice } from "./SignPractice";

/** The two sign languages this screen serves (trained models). */
const SIGN_PACKS = ["vsl", "asl"] as const;
type SignPack = (typeof SIGN_PACKS)[number];
/** Giao tiếp: the conversation screen. Tập kí: practise one sign beside its guide pictures. */
type Mode = "talk" | "practice";
const LANG_SHORT_VI: Record<Lang, string> = { vi: "Việt", en: "Anh", zh: "Trung", ko: "Hàn" };

type Item = Token & { id: number };

/** One card of the conversation. Pipeline turns are rendered from the live history. */
type FeedEntry =
  | { k: "turn"; id: number; requestId: number }
  | { k: "local"; id: number; time: string; text: string; lang: Lang; source?: string; sourceLang?: Lang; urgent?: boolean; note?: string }
  | { k: "pending"; id: number; text: string }
  | { k: "med"; id: number; time: string; card: MedCard };
type NewEntry =
  | { k: "local"; text: string; lang: Lang; source?: string; sourceLang?: Lang; urgent?: boolean; note?: string }
  | { k: "pending"; text: string }
  | { k: "med"; card: MedCard };

const clockNow = () => new Date().toTimeString().slice(0, 5);

function saved<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key) as T | null;
    return v && allowed.includes(v) ? v : fallback;
  } catch {
    return fallback;
  }
}
function remember(key: string, v: string): void {
  try {
    localStorage.setItem(key, v);
  } catch {
    /* private window */
  }
}

function useLiveController(): { live: SignLive; view: LiveView } {
  const ref = useRef<SignLive | null>(null);
  if (!ref.current) ref.current = new SignLive();
  const live = ref.current;
  const [view, setView] = useState<LiveView>(live.view);
  useEffect(() => {
    const id = window.setInterval(() => {
      setView((v) => {
        const n = live.view;
        return v.running === n.running && v.loading === n.loading && v.error === n.error && v.framing === n.framing && v.phase === n.phase && v.engine === n.engine &&
          v.people === n.people && v.locked === n.locked
          ? v
          : { ...n };
      });
    }, 120);
    return () => {
      window.clearInterval(id);
      live.dispose();
    };
  }, [live]);
  return { live, view };
}

export function SignScreen({ snap, history }: { snap: Snapshot; history: Turn[] }) {
  const [packId, setPackId] = useState<SignPack>(() => saved("mv.sign.pack", SIGN_PACKS, "vsl"));
  const pack = packById(packId);
  const [out, setOut] = useState<Lang>(() => saved<Lang>("mv.sign.out", LANGS, "vi"));
  const [camOn, setCamOn] = useState(false);
  const [status, setStatus] = useState<SignStatus | null>(null);
  const [neural, setNeural] = useState<NeuralRecognizer | null>(null);
  const [medOpen, setMedOpen] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cam = useCamera(camOn, "user");
  const { live, view } = useLiveController();
  const spoken = pack.spoken;
  const recording = snap.recording.active;

  const [mode, setMode] = useState<Mode>("talk");
  const [outOpen, setOutOpen] = useState(false);
  useEffect(() => remember("mv.sign.pack", packId), [packId]);
  useEffect(() => remember("mv.sign.out", out), [out]);
  useEffect(() => {
    const onPack = (e: Event) => {
      const next = (e as CustomEvent<SignPack>).detail;
      if (SIGN_PACKS.includes(next)) setPackId(next);
    };
    const onStorage = (e: StorageEvent) => {
      if (e.key === "mv.sign.pack" && e.newValue && SIGN_PACKS.includes(e.newValue as SignPack)) {
        setPackId(e.newValue as SignPack);
      }
    };
    window.addEventListener("mv-sign-pack", onPack);
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener("mv-sign-pack", onPack);
      window.removeEventListener("storage", onStorage);
    };
  }, []);
  useEffect(() => {
    if (!outOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOutOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [outOpen]);
  useEffect(() => {
    if (mode === "practice") setOutOpen(false);
  }, [mode]);
  useEffect(() => {
    void act(signStatus).then((s) => s && setStatus(s));
  }, []);

  // the simple set only (sign/models.ts): <pack>_basic
  const modelId = signModelId(packId);
  const hasModel = !!status?.models?.includes(modelId);
  useEffect(() => {
    setNeural(null);
    if (!hasModel) return;
    let alive = true;
    loadModel(modelId, spoken)
      .then((m) => {
        if (alive) setNeural(m);
      })
      .catch((e) => toast(`Không nạp được model ${pack.short}: ${e instanceof Error ? e.message : e}`));
    return () => {
      alive = false;
    };
  }, [modelId, hasModel, spoken, pack.short]);

  useEffect(() => {
    live.canvas = canvasRef.current;
    live.setSource(() => cam.frame());
  });
  useEffect(() => {
    live.mode = "words";
    live.classifier = null;
    live.neural = neural;
    live.resetSegmenter();
  }, [live, neural]);
  useEffect(() => {
    if (cam.state === "on") void live.start(true);
    else live.stop();
  }, [cam.state, live]);
  const practice = usePractice({ active: mode === "practice", pack, neural });
  // a sign half made in one mode must not end up in the other
  useEffect(() => live.resetSegmenter(), [live, mode]);

  // ------------------------------------------------------------------ conversation
  const [feed, setFeed] = useState<FeedEntry[]>([]);
  const nextId = useRef(1);
  const seen = useRef<number>(history.length ? history[history.length - 1].request_id : 0);
  const push = useCallback((e: NewEntry) => {
    const time = clockNow();
    setFeed((f) => [...f, { ...e, id: nextId.current++, time } as FeedEntry].slice(-120));
  }, []);

  // New pipeline turns of this pair join the feed (replacing their "translating" placeholder).
  useEffect(() => {
    const fresh = history.filter((t) => t.request_id > seen.current);
    if (!fresh.length) return;
    seen.current = fresh[fresh.length - 1].request_id;
    const langs = new Set<string>([spoken, out]);
    setFeed((f) => {
      let next = f;
      for (const t of fresh) {
        if (!langs.has(t.source_lang) || !langs.has(t.target_lang) || t.source_lang === t.target_lang) continue;
        const pending = next.findIndex((e) => e.k === "pending" && e.text.trim() === t.source_text.trim());
        const entry: FeedEntry = { k: "turn", id: nextId.current++, requestId: t.request_id };
        next = pending >= 0 ? [...next.slice(0, pending), entry, ...next.slice(pending + 1)] : [...next, entry];
      }
      return next.slice(-120);
    });
  }, [history, spoken, out]);

  const r = route(pack, out);

  /** Patient → doctor. `textSpoken` is in the patient's language; `textOut` (curated) in the doctor's. */
  const sendPatient = useCallback(
    async (textSpoken: string, textOut: string | null, urgent = false) => {
      if (!textSpoken.trim()) return;
      if (r.kind === "speak") {
        push({ k: "local", text: textSpoken, lang: spoken, urgent });
        await act(() => post("/api/learn/speak", { lang: out, text: textSpoken }));
        return;
      }
      if (r.kind === "pipeline") {
        if (snap.pair !== r.pair && !(await act(() => post("/api/translate/pair", { pair: r.pair })))) return;
        if (snap.direction !== r.direction && !(await act(() => post("/api/translate/direction", { direction: r.direction })))) return;
        push({ k: "pending", text: textSpoken });
        await act(() => post("/api/translate/text", { text: textSpoken }));
        return;
      }
      if (textOut) {
        push({ k: "local", text: textOut, lang: out, source: textSpoken, sourceLang: spoken, urgent, note: "câu mẫu" });
        await act(() => post("/api/learn/speak", { lang: out, text: textOut }));
      } else {
        push({ k: "local", text: textSpoken, lang: spoken, note: `chưa dịch được sang tiếng ${LANG_SHORT_VI[out]}` });
      }
    },
    [r, push, spoken, out, snap.pair, snap.direction],
  );

  /** Doctor → patient (typed). */
  const sendDoctor = useCallback(
    async (text: string) => {
      if (!text.trim()) return;
      if (out === spoken) {
        push({ k: "local", text, lang: spoken });
        return;
      }
      if (r.kind === "pipeline") {
        const dir = `${out}_to_${spoken}`;
        if (snap.pair !== r.pair && !(await act(() => post("/api/translate/pair", { pair: r.pair })))) return;
        if (snap.direction !== dir && !(await act(() => post("/api/translate/direction", { direction: dir })))) return;
        push({ k: "pending", text });
        await act(() => post("/api/translate/text", { text }));
        return;
      }
      push({ k: "local", text, lang: out, note: `chưa dịch được sang tiếng ${LANG_SHORT_VI[spoken]}` });
    },
    [r, out, spoken, push, snap.pair, snap.direction],
  );

  // Camera and microphone take turns.
  const startCamera = useCallback(async () => {
    if (recording) await act(() => post("/api/translate/record", { action: "stop" }));
    setCamOn(true);
  }, [recording]);
  const toggleMic = useCallback(async () => {
    if (recording) {
      await act(() => post("/api/translate/record", { action: "stop" }));
      return;
    }
    if (r.kind !== "pipeline") {
      toast(out === spoken ? "Cùng một thứ tiếng: bác sĩ gõ câu vào ô bên dưới micro." : "Cặp tiếng này chưa có mô hình dịch: bác sĩ hãy gõ chữ.");
      return;
    }
    setCamOn(false);
    if (snap.pair !== r.pair) await act(() => post("/api/translate/pair", { pair: r.pair }));
    const dir = `${out}_to_${spoken}`;
    if (snap.direction !== dir) await act(() => post("/api/translate/direction", { direction: dir }));
    await act(() => post("/api/translate/record", { action: "start" }));
  }, [recording, r, out, spoken, snap.pair, snap.direction]);

  return (
    <div className={`page deaf${mode === "practice" ? " df-practicing" : ""}`}>
      <header className="df-head">
        <h1 className="page-title">Giao tiếp với người Điếc</h1>
        <div className="df-langs">
          <div className="segmented segmented-sm df-mode" role="radiogroup" aria-label="Chế độ">
            {(
              [
                ["talk", "Giao tiếp", "Người bệnh kí, bác sĩ nói: trò chuyện qua máy"],
                ["practice", "Tập kí", "Chọn một kí hiệu, xem hình hướng dẫn và kí thử trước camera"],
              ] as const
            ).map(([m, label, title]) => (
              <button key={m} role="radio" aria-checked={mode === m} aria-pressed={mode === m} onClick={() => setMode(m)} title={title}>
                {label}
              </button>
            ))}
          </div>
          <div className="df-pick df-pick-pack">
            <span className="field-label">Bộ kí hiệu</span>
            <div className="segmented segmented-sm" role="radiogroup" aria-label="Bộ kí hiệu">
              {SIGN_PACKS.map((id) => (
                <button key={id} role="radio" aria-checked={packId === id} aria-pressed={packId === id} onClick={() => setPackId(id)} title={packById(id).name}>
                  {id === "vsl" ? "Kí hiệu Việt" : "Kí hiệu Mỹ (ASL)"}
                </button>
              ))}
            </div>
          </div>
          <div className="df-pick df-pick-out" hidden={mode === "practice"}>
            <span className="field-label">Ngôn ngữ đầu ra</span>
            <div className="segmented segmented-sm df-out-seg" role="radiogroup" aria-label="Ngôn ngữ đầu ra">
              {LANGS.map((l) => (
                <button key={l} role="radio" aria-checked={out === l} aria-pressed={out === l} onClick={() => setOut(l)} title={LANG_VI[l]}>
                  {LANG_SHORT_VI[l]}
                </button>
              ))}
            </div>

            <div className={`df-out-capsule${outOpen ? " is-open" : ""}`}>
              {outOpen && <div className="df-out-scrim" onClick={() => setOutOpen(false)} aria-hidden />}
              {!outOpen ? (
                <button
                  type="button"
                  className="df-out-pill"
                  aria-expanded={false}
                  aria-label="Chọn ngôn ngữ đầu ra"
                  onClick={() => setOutOpen(true)}
                >
                  <Globe size={15} aria-hidden />
                  <span>{LANG_SHORT_VI[out]}</span>
                  <ChevronDown size={14} aria-hidden />
                </button>
              ) : (
                <div className="df-out-expanded" role="radiogroup" aria-label="Ngôn ngữ đầu ra">
                  {LANGS.map((l) => (
                    <button
                      key={l}
                      type="button"
                      role="radio"
                      aria-checked={out === l}
                      aria-pressed={out === l}
                      onClick={() => {
                        setOut(l);
                        setOutOpen(false);
                      }}
                    >
                      {LANG_SHORT_VI[l]}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </header>

      {mode === "practice" && <PracticeTopBar p={practice} />}

      <div className={mode === "practice" ? "pr-dual-stage" : "df-top"}>
        {mode === "practice" && <PracticeVideoBox p={practice} />}
        <CameraBox
          pack={pack}
          out={out}
          cam={cam}
          camOn={camOn}
          startCamera={startCamera}
          stopCamera={() => setCamOn(false)}
          canvasRef={canvasRef}
          view={view}
          live={live}
          hasModel={hasModel}
          sendPatient={sendPatient}
          busy={snap.busy}
          practice={mode === "practice" ? practice : null}
        />
        {mode !== "practice" && (
          <MicBox snap={snap} out={out} toggleMic={toggleMic} sendDoctor={sendDoctor} medOpen={medOpen} setMedOpen={setMedOpen} />
        )}
      </div>

      {mode === "talk" && medOpen && (
        <MedBuilder out={out} spoken={spoken} onDone={(c) => (push({ k: "med", card: c }), setMedOpen(false))} onCancel={() => setMedOpen(false)} />
      )}

      {mode === "talk" && <Feed feed={feed} history={history} spoken={spoken} out={out} />}
    </div>
  );
}

// ======================================================================= camera box

function CameraBox({
  pack,
  out,
  cam,
  camOn,
  startCamera,
  stopCamera,
  canvasRef,
  view,
  live,
  hasModel,
  sendPatient,
  busy,
  practice,
}: {
  pack: Pack;
  out: Lang;
  cam: ReturnType<typeof useCamera>;
  camOn: boolean;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  view: LiveView;
  live: SignLive;
  hasModel: boolean;
  sendPatient: (spoken: string, outText: string | null, urgent?: boolean) => Promise<void>;
  busy: boolean;
  /** Tập kí: the camera reads one sign at a time for the practice panel instead of composing. */
  practice: Practice | null;
}) {
  const [items, setItems] = useState<Item[]>([]);
  const [pending, setPending] = useState<Recognition | null>(null);
  const [splitting, setSplitting] = useState(false);
  const [typed, setTyped] = useState("");
  const nextId = useRef(1);
  const spellId = useRef(0);
  const uttStart = useRef<number | null>(null);
  /** Signs of the open sentence and the token each one produced (null: none, or not a word). */
  const liveSigns = useRef<(LiveSign & { itemId: number | null; plain: boolean })[]>([]);
  /** Tokens the user corrected by hand are never re-decided. */
  const fixedIds = useRef(new Set<number>());
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const prior = useMemo(() => phrasePrior(CONCEPTS.length), []);
  const spoken = pack.spoken;

  const redecode = useCallback(
    (list: Item[]): Item[] => {
      const signs = list.filter((t): t is Item & { kind: "sign" } => t.kind === "sign");
      if (signs.length < 2) return list;
      const best = decode(signs.map((t) => t.alts), prior);
      let k = 0;
      return list.map((t) => (t.kind !== "sign" ? t : { ...t, concept: best[k++] || t.concept }));
    },
    [prior],
  );
  const addSign = useCallback(
    (alts: Candidate[], uncertain: boolean): number => {
      const id = nextId.current++;
      setItems((p) => redecode([...p, { id, kind: "sign", concept: alts[0].concept, alts, uncertain }]));
      return id;
    },
    [redecode],
  );

  useEffect(() => {
    if (practice) {
      live.cb = practice.cb;
      return;
    }
    live.cb = {
      onStart: () => {
        if (uttStart.current === null) uttStart.current = itemsRef.current.length;
        setPending(null);
      },
      onSign: (rec, frames, _body, info) => {
        const entry = { frames, info, rec, itemId: null as number | null, plain: true };
        liveSigns.current.push(entry);
        if (!rec.nbest.length || rec.rejected) {
          setPending(rec);
          return;
        }
        setPending(null);
        const g = rec.nbest[0].concept.startsWith("g:") ? rec.nbest[0].concept.slice(2) : "";
        const num = /^(?:Số )?(\d+)$/i.exec(g);
        if (num) {
          entry.plain = false;
          setItems((p) => [...p, { id: nextId.current++, kind: "number", n: Number(num[1]) }]);
          return;
        }
        if (g && [...g].length === 1 && /\p{Lu}/u.test(g)) {
          entry.plain = false;
          setItems((p) => {
            const last = p[p.length - 1];
            if (last && last.kind === "word" && last.id === -spellId.current) return [...p.slice(0, -1), { ...last, text: last.text + g }];
            spellId.current = nextId.current++;
            return [...p, { id: -spellId.current, kind: "word", text: g }];
          });
          return;
        }
        entry.itemId = addSign(rec.nbest, rec.ambiguous || rec.nbest[0].p < 0.5);
      },
      onUtterance: (frames: FrameObs[], body) => {
        uttStart.current = null;
        const signs = liveSigns.current;
        liveSigns.current = [];
        const nn = live.neural;
        // The sentence is decided again as a whole (stream.ts): signs split by a pause inside
        // them are joined, a long sign that hid two is cut, a stray movement is dropped.
        if (!nn || !signs.length || signs.some((x) => !x.plain || (x.itemId !== null && fixedIds.current.has(x.itemId)))) return;
        setSplitting(true);
        void decodeSentence(frames, signs, (c) => nn.classifyMany(c), "R", body)
          .then((dec) => {
            if (!changed(signs, dec)) return;
            const ids = new Set(signs.map((x) => x.itemId).filter((x): x is number => x !== null));
            const good = dec.filter((d) => d.rec.nbest.length && !d.rec.rejected);
            setItems((p) => {
              // the user corrected, removed or cleared one of these words meanwhile: keep theirs
              const present = new Set(p.map((t) => t.id));
              if ([...ids].some((id) => !present.has(id) || fixedIds.current.has(id))) return p;
              let at = p.findIndex((t) => ids.has(t.id));
              if (at < 0) at = p.length;
              const rest = p.filter((t) => !ids.has(t.id));
              const fresh = good.map((d) => ({
                id: nextId.current++,
                kind: "sign" as const,
                concept: d.rec.nbest[0].concept,
                alts: d.rec.nbest,
                uncertain: d.rec.ambiguous || d.rec.nbest[0].p < 0.5,
              }));
              return redecode([...rest.slice(0, at), ...fresh, ...rest.slice(at)]);
            });
          })
          .catch(() => undefined)
          .finally(() => setSplitting(false));
      },
    };
  });

  const src = compose(items, spoken);
  const tgt = compose(items, out);
  const sendSigned = async () => {
    await sendPatient(src.text, tgt.method === "phrase" ? tgt.text : null, src.urgent);
    setItems([]);
    setPending(null);
  };
  const setAlt = (id: number, concept: string) => {
    fixedIds.current.add(id);
    setItems((p) =>
      p.map((t) =>
        t.id === id && t.kind === "sign"
          ? { ...t, concept, uncertain: false, alts: [...t.alts.filter((a) => a.concept === concept), ...t.alts.filter((a) => a.concept !== concept)] }
          : t,
      ),
    );
  };

  const framing: Record<LiveView["framing"], string> = {
    ok: "",
    off: "",
    "no-hands": "Giơ tay lên ngang ngực để kí",
    "no-body": "Lùi lại để thấy cả đầu và hai vai",
    "too-close": "Hơi gần quá, lùi lại một chút",
    "too-far": "Hơi xa quá, lại gần hơn",
  };
  const hint = view.running ? framing[view.framing] : "";

  return (
    <section className={`panel df-box df-cambox${camOn ? " df-active" : ""}`} aria-label="Camera kí hiệu">
      <div
        className="viewport df-cam"
        onClick={(e) => {
          // several people in the picture: a tap on someone makes them the signer
          if (!view.running || view.people < 2) return;
          const r = e.currentTarget.getBoundingClientRect();
          if (!live.lockAtCanvas(e.clientX - r.left, e.clientY - r.top, r.width, r.height)) toast("Chạm vào người đang kí (thân người, không phải nền).");
        }}
      >
        <video className="camera-feed mirror" ref={cam.videoRef} hidden={cam.board || !camOn} muted playsInline aria-label="Hình camera" />
        <img className="camera-feed mirror" ref={cam.imageRef} hidden={!cam.board || !camOn} alt="Hình camera" />
        <canvas ref={canvasRef} className="sg-overlay" aria-hidden />
        {!camOn && (
          <div className="viewport-msg">
            <div>
              <Hand size={44} aria-hidden />
              <p>
                {!hasModel
                  ? `Chưa có model ${pack.short}`
                  : practice
                    ? `Bật camera để tập kí ${pack.short}`
                    : `Kí ${pack.short} trước camera`}
              </p>
              <button className="btn btn-primary btn-lg" onClick={() => void startCamera()} disabled={!hasModel}>
                <Camera size={20} aria-hidden /> Bật camera
              </button>
            </div>
          </div>
        )}
        {camOn && (cam.state === "starting" || view.loading) && (
          <div className="viewport-msg">
            <div>
              <Dots label="đang mở" />
              <p>{view.loading ? "Đang nạp bộ nhận diện bàn tay…" : "Đang mở camera…"}</p>
            </div>
          </div>
        )}
        {(cam.state === "error" || view.error) && (
          <div className="viewport-msg">
            <div>
              <TriangleAlert size={30} aria-hidden />
              <p>{view.error || cam.error}</p>
            </div>
          </div>
        )}
        {hint && <div className="df-hint">{hint}</div>}
        {view.running && view.people > 1 && (
          <div className="df-crowd" role="status">
            <Users size={16} aria-hidden />
            <span>
              {view.people} người trong hình · {view.locked ? "đang theo người đã chọn" : "đang theo người kí gần, ở giữa"}
              {!view.locked && <small> · chạm vào người kí để chọn</small>}
            </span>
            {view.locked && (
              <button
                className="btn btn-ghost btn-sm"
                onClick={(e) => {
                  e.stopPropagation();
                  live.unlock();
                }}
              >
                Tự chọn lại
              </button>
            )}
          </div>
        )}
        {view.running && view.phase !== "idle" && (
          <div className="df-signing" aria-live="polite">
            <i className="rec-dot" aria-hidden /> Đang kí…
          </div>
        )}
        {camOn && (
          <button className="df-camoff" onClick={stopCamera} aria-label="Tắt camera" title="Tắt camera">
            <CameraOff size={18} aria-hidden />
          </button>
        )}
      </div>

      {practice ? (
        <PracticeResult p={practice} hasModel={hasModel} />
      ) : (
        <>
          {(items.length > 0 || splitting) && (
            <div className="df-tokens" aria-live="polite">
              {splitting && (
                <span className="df-muted">
                  <Dots label="đang tách" /> Đang tách câu…
                </span>
              )}
              {items.map((t) => (
                <TokenChip key={t.id} t={t} pack={pack} onAlt={setAlt} onRemove={(id) => setItems((p) => p.filter((x) => x.id !== id))} />
              ))}
            </div>
          )}
          {pending && pending.nbest.length > 0 && (
            <div className="df-pending">
              <span>Chưa chắc. Có phải:</span>
              {pending.nbest.slice(0, 3).map((c) => (
                <button key={c.concept} className="btn btn-quiet btn-sm" onClick={() => (addSign([c, ...pending.nbest.filter((x) => x !== c)], false), setPending(null))}>
                  {gloss(pack, c.concept)}
                </button>
              ))}
              <button className="btn btn-ghost btn-sm" onClick={() => setPending(null)}>
                Kí lại
              </button>
            </div>
          )}
          {src.text && (
            <div className="df-compose">
              <div className="df-compose-text" lang={spoken}>
                {src.text}
              </div>
              <div className="df-compose-actions">
                <button className="btn btn-ghost btn-sm" onClick={() => setItems((p) => p.slice(0, -1))}>
                  <Undo2 size={16} aria-hidden /> Bỏ cuối
                </button>
                <button className="btn btn-ghost btn-sm" onClick={() => setItems([])}>
                  <Eraser size={16} aria-hidden /> Xóa
                </button>
                <button className="btn btn-primary" onClick={() => void sendSigned()} disabled={busy}>
                  <Send size={18} aria-hidden /> Gửi
                </button>
              </div>
            </div>
          )}
          <div className="df-typerow">
            <input
              className="df-input-line"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && typed.trim() && !busy) {
                  void sendPatient(typed.trim(), null);
                  setTyped("");
                }
              }}
              placeholder={`Người bệnh gõ tiếng ${LANG_SHORT_VI[spoken]} rồi Enter`}
              lang={spoken}
              aria-label="Người bệnh gõ chữ"
            />
          </div>
        </>
      )}
    </section>
  );
}

function TokenChip({ t, pack, onAlt, onRemove }: { t: Item; pack: Pack; onAlt: (id: number, c: string) => void; onRemove: (id: number) => void }) {
  const [open, setOpen] = useState(false);
  if (t.kind === "sign") {
    const urgent = CONCEPT[t.concept]?.urgent;
    return (
      <span className={`df-token${t.uncertain ? " df-token-unsure" : ""}${urgent ? " df-token-urgent" : ""}`}>
        <button className="df-token-main" onClick={() => setOpen((o) => !o)} aria-expanded={open} title="Chọn kí hiệu khác">
          {gloss(pack, t.concept)}
        </button>
        <button className="df-token-x" onClick={() => onRemove(t.id)} aria-label="Bỏ kí hiệu này">
          <X size={14} aria-hidden />
        </button>
        {open && (
          <span className="df-alts" role="menu">
            {t.alts.slice(0, 5).map((a) => (
              <button key={a.concept} role="menuitem" aria-current={a.concept === t.concept} onClick={() => (onAlt(t.id, a.concept), setOpen(false))}>
                {gloss(pack, a.concept)} <small>{Math.round(a.p * 100)}%</small>
              </button>
            ))}
          </span>
        )}
      </span>
    );
  }
  const text = t.kind === "word" ? spell([...t.text]) : t.kind === "number" ? String(t.n) : `${t.n}/10`;
  return (
    <span className="df-token df-token-plain">
      <span className="df-token-main">{text}</span>
      <button className="df-token-x" onClick={() => onRemove(t.id)} aria-label="Bỏ">
        <X size={14} aria-hidden />
      </button>
    </span>
  );
}

// ======================================================================= microphone box

function MicBox({
  snap,
  out,
  toggleMic,
  sendDoctor,
  medOpen,
  setMedOpen,
}: {
  snap: Snapshot;
  out: Lang;
  toggleMic: () => Promise<void>;
  sendDoctor: (text: string) => Promise<void>;
  medOpen: boolean;
  setMedOpen: (open: boolean) => void;
}) {
  const [typed, setTyped] = useState("");
  const rec = snap.recording;
  return (
    <section className={`panel df-box df-micbox${rec.active ? " df-active" : ""}`} aria-label="Micro của bác sĩ">
      <div className="df-micstage">
        <button className={`df-mic${rec.active ? " df-mic-on" : ""}`} onClick={() => void toggleMic()} disabled={!rec.active && snap.busy} aria-label={rec.active ? "Dừng" : "Bác sĩ nói"}>
          {rec.active && <span className="df-mic-ring" style={{ transform: `scale(${1 + Math.min(1, rec.level * 4) * 0.35})` }} aria-hidden />}
          {rec.active ? <Square size={40} aria-hidden /> : <Mic size={48} aria-hidden />}
        </button>
        <div className="df-mic-label">{rec.active ? `Đang nghe · ${Math.floor(rec.elapsed_s)} s` : snap.busy ? "Đang dịch…" : `Bác sĩ nói tiếng ${LANG_SHORT_VI[out]}`}</div>
        {rec.active && <div className="df-muted">Bấm lần nữa khi nói xong</div>}
      </div>
      <input
        className="df-input-line"
        value={typed}
        onChange={(e) => setTyped(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && typed.trim()) {
            void sendDoctor(typed.trim());
            setTyped("");
          }
        }}
        placeholder={`Hoặc gõ tiếng ${LANG_SHORT_VI[out]} rồi Enter`}
        lang={out}
        aria-label="Bác sĩ gõ"
      />
      <button className="btn btn-quiet" onClick={() => setMedOpen(!medOpen)} aria-expanded={medOpen}>
        <Pill size={18} aria-hidden /> Cách dùng thuốc
      </button>
    </section>
  );
}

// ======================================================================= conversation feed

/** The same cards as the Hội thoại screen: stub (number · time), language tag, source line,
 *  translation in large type. No speaker label. */
function Feed({ feed, history, spoken, out }: { feed: FeedEntry[]; history: Turn[]; spoken: Lang; out: Lang }) {
  const scroller = useRef<HTMLDivElement>(null);
  const byId = useMemo(() => new Map(history.map((t) => [t.request_id, t])), [history]);
  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [feed.length, history.length]);
  let n = 0;
  return (
    <section className="panel df-feedbox" aria-label="Hội thoại">
      <div className="conv-feed df-feed" ref={scroller} aria-live="polite">
        {!feed.length ? (
          <div className="conv-empty">
            <strong>Chưa có câu nào</strong>
          </div>
        ) : (
          <ol className="conv-list">
            {feed.map((e) => {
              if (e.k === "pending") {
                return (
                  <li key={e.id} className="conv-pending">
                    <span className="pending-phase">
                      Đang dịch
                      <Dots />
                    </span>
                    <span className="pending-src">{e.text}</span>
                  </li>
                );
              }
              n += 1;
              if (e.k === "turn") {
                const t = byId.get(e.requestId);
                return t ? <TurnCard key={e.id} t={t} n={n} /> : null;
              }
              if (e.k === "med") return <MedCardView key={e.id} card={e.card} n={n} time={e.time} spoken={spoken} out={out} />;
              return (
                <li key={e.id} className={`conv-card conv-ok is-arriving${e.urgent ? " conv-emergency" : ""}`}>
                  <div className="stub" aria-hidden>
                    <span className="stub-n num">{String(n).padStart(2, "0")}</span>
                    <span className="stub-t">{e.time}</span>
                  </div>
                  <div className="conv-body">
                    <div className="conv-meta">
                      <span className="lang-tag">
                        {e.sourceLang ? `${LANG_VI[e.sourceLang]} → ${LANG_VI[e.lang]}` : LANG_VI[e.lang]}
                        {e.note ? ` · ${e.note}` : ""}
                      </span>
                      {e.urgent && (
                        <span className="em-chip">
                          <Siren size={13} aria-hidden /> CẤP CỨU
                        </span>
                      )}
                    </div>
                    {e.source && (
                      <p className="conv-src" lang={e.sourceLang}>
                        {e.source}
                      </p>
                    )}
                    <p className="conv-tgt" lang={e.lang}>
                      {e.text}
                    </p>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </section>
  );
}

const TurnCard = memo(function TurnCard({ t, n }: { t: Turn; n: number }) {
  const alert = !!t.emergency && t.emergency.level === "alert";
  return (
    <li className={`conv-card conv-${t.kind} is-arriving${alert ? " conv-emergency" : ""}`}>
      <div className="stub" aria-hidden>
        <span className="stub-n num">{String(n).padStart(2, "0")}</span>
        <span className="stub-t">{t.time.slice(0, 5)}</span>
      </div>
      <div className="conv-body">
        <div className="conv-meta">
          <span className="lang-tag">
            {LANG_VI[t.source_lang] ?? t.source_lang} → {LANG_VI[t.target_lang] ?? t.target_lang} · dịch máy
          </span>
          {alert && (
            <span className="em-chip">
              <Siren size={13} aria-hidden /> CẤP CỨU · {t.emergency!.label}
            </span>
          )}
        </div>
        <p className="conv-src" lang={t.source_lang}>
          {t.source_text}
        </p>
        {t.kind === "blocked" ? (
          <div className="conv-blocked-body">
            <span className="stamp stamp-sm">ĐÃ CHẶN · KHÔNG PHÁT</span>
            <SafetyLine kind="blocked" reasons={t.reasons} />
          </div>
        ) : t.kind === "error" ? (
          <p className="conv-err">Không dịch được câu này.</p>
        ) : (
          <>
            <p className="conv-tgt" lang={t.target_lang}>
              {t.translated_text}
            </p>
            {t.kind === "advisory" && <SafetyLine kind="advisory" reasons={t.reasons} autoPlay />}
          </>
        )}
      </div>
    </li>
  );
});

// ======================================================================= medication card

const TIME_ICON: Record<DoseTime, typeof Sun> = { morning: Sunrise, noon: Sun, afternoon: Sunset, evening: Moon };
const TIME_VI: Record<DoseTime, string> = { morning: "Sáng", noon: "Trưa", afternoon: "Chiều", evening: "Tối" };
const TIME_ORDER: DoseTime[] = ["morning", "noon", "afternoon", "evening"];

function MedBuilder({ out, spoken, onDone, onCancel }: { out: Lang; spoken: Lang; onDone: (c: MedCard) => void; onCancel: () => void }) {
  const [card, setCard] = useState<MedCard>({ name: "", amount: 1, times: ["morning", "evening"], meal: "after", days: 5 });
  const toggle = (t: DoseTime) => setCard((c) => ({ ...c, times: TIME_ORDER.filter((x) => (x === t ? !c.times.includes(t) : c.times.includes(x))) }));
  return (
    <section className="panel df-medbuild" role="dialog" aria-label="Viết cách dùng thuốc">
      <div className="df-medrow">
        <label className="df-field">
          <span className="field-label">Tên thuốc</span>
          <input className="df-input-line" value={card.name} onChange={(e) => setCard({ ...card, name: e.target.value })} placeholder="VD: Paracetamol 500 mg" />
        </label>
        <div className="df-field">
          <span className="field-label">Mỗi lần</span>
          <div className="segmented segmented-sm">
            {[0.5, 1, 2, 3].map((n) => (
              <button key={n} aria-pressed={card.amount === n} onClick={() => setCard({ ...card, amount: n })}>
                {n === 0.5 ? "½" : n} viên
              </button>
            ))}
          </div>
        </div>
        <label className="df-field">
          <span className="field-label">Số ngày</span>
          <input className="df-input-line df-days" type="number" min={1} max={90} value={card.days} onChange={(e) => setCard({ ...card, days: Math.max(1, Math.min(90, Number(e.target.value) || 1)) })} />
        </label>
        <div className="df-field">
          <span className="field-label">Buổi uống</span>
          <div className="segmented segmented-sm">
            {TIME_ORDER.map((t) => {
              const Icon = TIME_ICON[t];
              return (
                <button key={t} aria-pressed={card.times.includes(t)} onClick={() => toggle(t)}>
                  <Icon size={16} aria-hidden /> {TIME_VI[t]}
                </button>
              );
            })}
          </div>
        </div>
        <div className="df-field">
          <span className="field-label">Với bữa ăn</span>
          <div className="segmented segmented-sm">
            {(
              [
                ["before", "Trước ăn"],
                ["after", "Sau ăn"],
                ["any", "Lúc nào cũng được"],
              ] as const
            ).map(([m, l]) => (
              <button key={m} aria-pressed={card.meal === m} onClick={() => setCard({ ...card, meal: m })}>
                {l}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="df-compose-actions">
        <span className="df-muted df-grow">
          {`Thẻ hiện bằng tiếng ${LANG_SHORT_VI[spoken]}${out !== spoken ? ` và tiếng ${LANG_SHORT_VI[out]}` : ""}, kèm hình buổi uống.`}
        </span>
        <button className="btn btn-ghost" onClick={onCancel}>
          Hủy
        </button>
        <button className="btn btn-primary" disabled={!card.name.trim() || !card.times.length} onClick={() => onDone({ ...card, name: card.name.trim() })}>
          <Pill size={18} aria-hidden /> Gửi thẻ thuốc
        </button>
      </div>
    </section>
  );
}

function MedCardView({ card, n, time, spoken, out }: { card: MedCard; n: number; time: string; spoken: Lang; out: Lang }) {
  const a = medLines(card, spoken);
  const b = medLines(card, out);
  return (
    <li className="conv-card conv-ok is-arriving df-medcard">
      <div className="stub" aria-hidden>
        <span className="stub-n num">{String(n).padStart(2, "0")}</span>
        <span className="stub-t">{time}</span>
      </div>
      <div className="conv-body">
        <div className="conv-meta">
          <span className="lang-tag">
            <Pill size={13} aria-hidden /> Cách dùng thuốc
          </span>
        </div>
        <p className="conv-src">{card.name}</p>
        <div className="df-med-times">
          {TIME_ORDER.map((t) => {
            const Icon = TIME_ICON[t];
            const on = card.times.includes(t);
            return (
              <div key={t} className="df-med-slot" data-on={on || undefined}>
                <Icon size={30} aria-hidden />
                <span className="df-med-label" lang={spoken}>
                  {TIME_WORD[t][spoken]}
                </span>
                <span className="df-med-dose">{on ? (card.amount === 0.5 ? "½" : card.amount) : "—"}</span>
              </div>
            );
          })}
        </div>
        <p className="conv-tgt" lang={spoken}>
          {a.dose}. {a.when}. {a.meal}. {a.days}.
        </p>
        {out !== spoken && (
          <p className="conv-src df-med-other" lang={out}>
            {b.dose}. {b.when}. {b.meal}. {b.days}.
          </p>
        )}
        <span className="df-muted">{`Cả đợt: ${medTotal(card)} viên.`}</span>
      </div>
    </li>
  );
}
