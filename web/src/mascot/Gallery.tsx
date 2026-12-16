import { useEffect, useState } from "react";
import { Mascot } from "./Mascot";
import { Walker } from "./MascotTrack";
import { POSES, type PoseId } from "./poses";
import "./mascot.css";

// /?mascot=gallery — Vivi's full set: every pose with when the app uses it, and a bar that plays
// one translated sentence end to end. Used for design review and as the booth's character sheet.

const SCRIPT: [PoseId, number, number, string][] = [
  // pose, x (0..1), hold ms, bubble
  ["peek", 0.5, 2400, ""],
  ["wave", 0.5, 2200, "Chào!"],
  ["cheer", 0.5, 1800, "Bắt đầu nghe!"],
  ["listen", 0.1, 2200, ""],
  ["nod", 0.1, 2400, ""],
  ["think", 0.36, 1400, ""],
  ["transcribe", 0.36, 2000, ""],
  ["translate", 0.58, 2400, ""],
  ["done", 0.58, 1500, "Xong!"],
  ["speak", 0.88, 2800, ""],
  ["listen", 0.1, 1800, ""],
  ["translate", 0.58, 1800, ""],
  ["confused", 0.58, 1900, "Nhớ đối chiếu số, liều"],
  ["speak", 0.88, 2200, ""],
  ["alert", 0.5, 3200, "Cấp cứu · đau ngực"],
  ["celebrate", 0.5, 2200, "10 câu rồi!"],
  ["bow", 0.5, 2000, "Cảm ơn đã dùng MediVoice"],
  ["sleep", 0.3, 3200, ""],
  ["wake", 0.3, 1300, "A, có người!"],
];

export function MascotGallery() {
  const [step, setStep] = useState(0);
  useEffect(() => {
    const t = window.setTimeout(() => setStep((s) => (s + 1) % SCRIPT.length), SCRIPT[step][2] + 900);
    return () => window.clearTimeout(t);
  }, [step]);
  const [pose, x, , say] = SCRIPT[step];

  return (
    <div className="mvg">
      <header className="mvg-head">
        <div>
          <h1>Vivi · bộ chuyển động</h1>
          <p>
            {POSES.length} tư thế. Vivi là trạng thái thật của app: chỉ “xong” khi có câu dịch xong, chỉ “đọc” khi loa
            đang phát.
          </p>
        </div>
        <Mascot pose="wave" size={120} />
      </header>

      <section className="mvg-demo" aria-label="Chạy thử một lượt dịch">
        <div className="mvg-demo-label">
          <strong>Chạy thử</strong> · {POSES.find((p) => p.id === pose)?.label}
          <span>trái: micro · phải: loa</span>
        </div>
        <div className="mvg-lane">
          <Walker x={x} pose={pose} say={say} urgent={pose === "alert"} size={96} />
        </div>
      </section>

      <ol className="mvg-grid">
        {POSES.map((p, i) => (
          <li key={p.id} className="mvg-card">
            <span className="mvg-n">{String(i + 1).padStart(2, "0")}</span>
            <Mascot pose={p.id} size={112} />
            <strong>{p.label}</strong>
            <small>{p.when}</small>
            <code>{p.id}</code>
          </li>
        ))}
      </ol>
      <style>{GALLERY_CSS}</style>
    </div>
  );
}

const GALLERY_CSS = `
.mvg { min-height: 100%; padding: 28px clamp(16px, 4vw, 48px) 48px; background: var(--hall); overflow-y: auto; height: 100%; }
.mvg-head { display: flex; align-items: center; justify-content: space-between; gap: 24px; margin-bottom: 20px; }
.mvg-head h1 { font-size: 30px; color: var(--ink); }
.mvg-head p { color: var(--ink-3); max-width: 60ch; margin-top: 6px; }
.mvg-demo { background: var(--paper); border: 1px solid var(--line); border-radius: var(--radius-l); padding: 14px 20px 8px; margin-bottom: 24px; box-shadow: var(--shadow-1); }
.mvg-demo-label { display: flex; gap: 10px; align-items: baseline; color: var(--ink-2); }
.mvg-demo-label span { margin-left: auto; color: var(--ink-4); font-size: 13px; }
.mvg-lane { display: flex; height: 140px; padding-top: 26px; }
.mvg-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 14px; list-style: none; padding: 0; }
.mvg-card { position: relative; display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 22px 12px 14px; background: var(--paper); border: 1px solid var(--line); border-radius: var(--radius); text-align: center; }
.mvg-card strong { color: var(--ink); font-size: 15.5px; margin-top: 6px; }
.mvg-card small { color: var(--ink-3); font-size: 12.5px; line-height: 1.35; min-height: 2.7em; }
.mvg-card code { font-size: 11px; color: var(--ink-4); }
.mvg-card .mv * { animation-iteration-count: infinite !important; }
.mvg-n { position: absolute; top: 8px; left: 10px; font-size: 12px; font-weight: 700; color: var(--ink-4); }
`;
