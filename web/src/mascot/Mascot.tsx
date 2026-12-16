import { memo } from "react";
import { POSE, type Eyes, type Fx, type Mouth, type PoseId } from "./poses";

// Vivi in one inline SVG (no image files: crisp at any size, offline, themable). Each part is
// its own <g> so mascot.css can move it; which face and which effects are drawn comes from the
// pose table (poses.ts). viewBox 160 x 160, body centre (80, 84), radius 44.

const INK = "#13203a";
const COBALT = "#1f5bd8";
const MINT_LINE = "#35c9a5";

function EyesPart({ v }: { v: Eyes }) {
  const stroke = { stroke: INK, strokeWidth: 3.2, strokeLinecap: "round" as const, fill: "none" };
  switch (v) {
    case "happy":
      return (
        <g className="mv-eyes">
          <path d="M63 85 q5 -7.5 10 0" {...stroke} />
          <path d="M87 85 q5 -7.5 10 0" {...stroke} />
        </g>
      );
    case "closed":
      return (
        <g className="mv-eyes">
          <path d="M63 82 q5 5 10 0" {...stroke} />
          <path d="M87 82 q5 5 10 0" {...stroke} />
        </g>
      );
    case "squeeze":
      return (
        <g className="mv-eyes">
          <path d="M64 78 l8 4.5 l-8 4.5" {...stroke} strokeLinejoin="round" />
          <path d="M96 78 l-8 4.5 l8 4.5" {...stroke} strokeLinejoin="round" />
        </g>
      );
    case "wide":
      return (
        <g className="mv-eyes">
          <circle cx="68" cy="81" r="6.2" fill={INK} />
          <circle cx="92" cy="81" r="6.2" fill={INK} />
          <circle cx="70.2" cy="78.6" r="2.2" fill="#fff" />
          <circle cx="94.2" cy="78.6" r="2.2" fill="#fff" />
        </g>
      );
    default:
      // open, up (looking up), scan (reading left-right): same eyes, moved by CSS
      return (
        <g className={`mv-eyes mv-eyes-${v}`}>
          <g className="mv-blink">
            <ellipse cx="68" cy="82" rx="4.2" ry="5.6" fill={INK} />
            <ellipse cx="92" cy="82" rx="4.2" ry="5.6" fill={INK} />
            <circle cx="69.6" cy="79.8" r="1.5" fill="#fff" />
            <circle cx="93.6" cy="79.8" r="1.5" fill="#fff" />
          </g>
        </g>
      );
  }
}

function MouthPart({ v }: { v: Mouth }) {
  const stroke = { stroke: INK, strokeWidth: 3, strokeLinecap: "round" as const, fill: "none" };
  switch (v) {
    case "small":
      return <path className="mv-mouth" d="M75.5 97 q4.5 3.6 9 0" {...stroke} />;
    case "open":
      return (
        <g className="mv-mouth">
          <path d="M71 94.5 q9 12.5 18 0 z" fill={INK} />
          <ellipse cx="80" cy="101" rx="4.2" ry="2" fill="#ff8f9e" />
        </g>
      );
    case "talk":
      return (
        <g className="mv-mouth mv-mouth-talk">
          <ellipse cx="80" cy="98.5" rx="5.4" ry="4.6" fill={INK} />
          <ellipse cx="80" cy="101" rx="3" ry="1.6" fill="#ff8f9e" />
        </g>
      );
    case "o":
      return <ellipse className="mv-mouth" cx="80" cy="98" rx="3.4" ry="4.2" fill={INK} />;
    case "flat":
      return <path className="mv-mouth" d="M73.5 97.5 h13" {...stroke} />;
    case "wave":
      return <path className="mv-mouth" d="M71 98 q4.5 -4 9 0 t9 0" {...stroke} />;
    default:
      return <path className="mv-mouth" d="M72 95 q8 8.5 16 0" {...stroke} />;
  }
}

function FxPart({ fx }: { fx: Fx }) {
  switch (fx) {
    case "hi":
      return (
        <g className="fx fx-hi">
          <path d="M104 10 h34 a11 11 0 0 1 0 22 h-22 l-7 7 l1 -7 h-6 a11 11 0 0 1 0 -22 z" fill="#fff" stroke="#cbdcfa" strokeWidth="1.6" />
          <text x="121" y="25.5" textAnchor="middle" fontSize="11.5" fontWeight="800" fill={COBALT}>
            Chào!
          </text>
        </g>
      );
    case "wavesIn":
      return (
        <g className="fx fx-waves-in" fill="none" stroke={COBALT} strokeWidth="2.6" strokeLinecap="round">
          <path className="w1" d="M23 76 q-5 8 0 16" />
          <path className="w2" d="M15 71 q-8 13 0 26" />
          <path className="w3" d="M7 66 q-11 18 0 36" />
        </g>
      );
    case "arcsOut":
      return (
        <g className="fx fx-arcs-out" fill="none" stroke={COBALT} strokeWidth="2.6" strokeLinecap="round">
          <path className="w1" d="M137 76 q5 8 0 16" />
          <path className="w2" d="M145 71 q8 13 0 26" />
          <path className="w3" d="M153 66 q11 18 0 36" />
        </g>
      );
    case "dots":
      return (
        <g className="fx fx-dots">
          <circle cx="101" cy="53" r="2.4" fill="#fff" stroke="#cbdcfa" strokeWidth="1.4" />
          <circle cx="107" cy="44" r="3.6" fill="#fff" stroke="#cbdcfa" strokeWidth="1.4" />
          <rect x="106" y="14" width="40" height="24" rx="12" fill="#fff" stroke="#cbdcfa" strokeWidth="1.6" />
          <circle className="d1" cx="117" cy="26" r="2.8" fill={COBALT} />
          <circle className="d2" cx="126" cy="26" r="2.8" fill={COBALT} />
          <circle className="d3" cx="135" cy="26" r="2.8" fill={COBALT} />
        </g>
      );
    case "note":
      return (
        <g className="fx fx-note">
          <rect x="120" y="100" width="26" height="32" rx="4" fill="#fff" stroke="#b9cbe6" strokeWidth="1.6" />
          <g stroke={COBALT} strokeWidth="2.4" strokeLinecap="round">
            <path className="l1" d="M125 109 h16" />
            <path className="l2" d="M125 116 h16" />
            <path className="l3" d="M125 123 h11" />
          </g>
        </g>
      );
    case "glyphs":
      return (
        <g className="fx fx-glyphs">
          {[
            ["A", 0],
            ["文", 90],
            ["Ư", 180],
            ["가", 270],
          ].map(([g, a]) => {
            const rad = ((a as number) * Math.PI) / 180;
            const x = 80 + Math.cos(rad) * 60;
            const y = 84 + Math.sin(rad) * 52;
            return (
              <g key={g as string}>
                <circle cx={x} cy={y} r="10.5" fill="#fff" stroke="#cbdcfa" strokeWidth="1.6" />
                <text x={x} y={y + 4.4} textAnchor="middle" fontSize="12.5" fontWeight="800" fill={COBALT}>
                  {g}
                </text>
              </g>
            );
          })}
        </g>
      );
    case "check":
      return (
        <g className="fx fx-check">
          <circle cx="122" cy="40" r="13" fill="#0f8a47" />
          <path d="M115.5 40.5 l4.6 4.6 l8.4 -9" fill="none" stroke="#fff" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      );
    case "confetti":
      return (
        <g className="fx fx-confetti">
          {[
            [30, 30, "#1f5bd8"],
            [52, 14, "#dc3e43"],
            [80, 8, "#e8950c"],
            [108, 14, "#0f8a47"],
            [130, 30, "#35c9a5"],
            [40, 52, "#e8950c"],
            [122, 54, "#1f5bd8"],
          ].map(([x, y, c], i) => (
            <rect key={i} className={`c c${i}`} x={x as number} y={y as number} width="6" height="9" rx="1.5" fill={c as string} />
          ))}
        </g>
      );
    case "heart":
      return (
        <g className="fx fx-heart">
          <path d="M80 44 c-12 -9 -20 -2 -18 6 c2 7 10 12 18 18 c8 -6 16 -11 18 -18 c2 -8 -6 -15 -18 -6 z" fill="#dc3e43" transform="translate(0 -26) scale(1)" />
        </g>
      );
    case "question":
      return (
        <g className="fx fx-question">
          <text x="124" y="46" textAnchor="middle" fontSize="30" fontWeight="800" fill={COBALT}>
            ?
          </text>
        </g>
      );
    case "sweat":
      return (
        <g className="fx fx-sweat">
          <path d="M116 56 q6 9 0 13 q-6 -4 0 -13 z" fill="#7cc6ff" stroke="#4aa3e8" strokeWidth="1" />
        </g>
      );
    case "stop":
      return (
        <g className="fx fx-stop">
          <circle cx="132" cy="62" r="15" fill="#d92d20" stroke="#fff" strokeWidth="2.4" />
          <rect x="123" y="59" width="18" height="6" rx="2" fill="#fff" />
        </g>
      );
    case "siren":
      return (
        <g className="fx fx-siren">
          <g className="rays" stroke="#d92d20" strokeWidth="3" strokeLinecap="round">
            <path d="M62 30 l-7 -6" />
            <path d="M98 30 l7 -6" />
            <path d="M80 24 v-9" />
          </g>
          <path d="M70 40 a10 10 0 0 1 20 0 v3 h-20 z" fill="#d92d20" />
          <rect x="66" y="42" width="28" height="5" rx="2" fill={INK} />
        </g>
      );
    case "zzz":
      return (
        <g className="fx fx-zzz" fontWeight="800" fill={COBALT}>
          <text className="z1" x="112" y="46" fontSize="13">
            z
          </text>
          <text className="z2" x="124" y="32" fontSize="17">
            z
          </text>
          <text className="z3" x="138" y="16" fontSize="21">
            Z
          </text>
        </g>
      );
    case "sparkle":
    case "stars":
      return (
        <g className={`fx fx-${fx}`} fill={fx === "stars" ? "#e8950c" : "#35c9a5"}>
          {[
            [34, 34, 1],
            [126, 28, 1.25],
            [80, 16, 0.9],
          ].map(([x, y, s], i) => (
            <path
              key={i}
              className={`s s${i}`}
              d="M0 -8 L2 -2 L8 0 L2 2 L0 8 L-2 2 L-8 0 L-2 -2 Z"
              transform={`translate(${x} ${y}) scale(${s})`}
            />
          ))}
        </g>
      );
    case "ring":
      return (
        <g className="fx fx-ring">
          <circle cx="80" cy="84" r="55" fill="none" stroke="#cbdcfa" strokeWidth="4" />
          <circle cx="80" cy="84" r="55" fill="none" stroke={COBALT} strokeWidth="4" strokeLinecap="round" strokeDasharray="70 276" />
        </g>
      );
    case "music":
      return (
        <g className="fx fx-music" fill={COBALT} fontWeight="700">
          <text className="n1" x="22" y="44" fontSize="20">
            ♪
          </text>
          <text className="n2" x="128" y="38" fontSize="22">
            ♫
          </text>
        </g>
      );
    case "levels":
      return (
        <g className="fx fx-levels" fill="#dc3e43">
          <rect className="b1" x="44" y="120" width="4" height="12" rx="2" />
          <rect className="b2" x="50" y="120" width="4" height="12" rx="2" />
          <rect className="b3" x="56" y="120" width="4" height="12" rx="2" />
        </g>
      );
    case "speed":
      return (
        <g className="fx fx-speed" stroke="#9db3d6" strokeWidth="3" strokeLinecap="round">
          <path d="M8 70 h18" />
          <path d="M2 86 h22" />
          <path d="M10 102 h16" />
        </g>
      );
    case "blush":
      return null; // drawn as stronger cheeks (mascot.css)
  }
}

export const Mascot = memo(function Mascot({
  pose,
  size = 96,
  facing = 1,
  className = "",
  title,
}: {
  pose: PoseId;
  size?: number;
  facing?: 1 | -1;
  className?: string;
  title?: string;
}) {
  const p = POSE[pose] ?? POSE.idle;
  return (
    <div
      className={`mv ${className}`}
      data-pose={p.id}
      data-facing={facing}
      style={{ width: size, height: size }}
      role="img"
      aria-label={title ?? `Vivi: ${p.label}`}
    >
      <svg viewBox="0 0 160 160" width={size} height={size} overflow="visible">
        <defs>
          <radialGradient id="mvBody" cx="38%" cy="30%" r="75%">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="0.5" stopColor="#e4fbf4" />
            <stop offset="1" stopColor="#a6ecd9" />
          </radialGradient>
          <linearGradient id="mvFoot" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#4fe0bd" />
            <stop offset="1" stopColor="#22b892" />
          </linearGradient>
        </defs>
        <ellipse className="mv-shadow" cx="80" cy="149" rx="30" ry="4.6" fill={INK} opacity="0.13" />
        <g className="mv-flip">
          <g className="mv-rig">
            <g className="mv-feet">
              <ellipse className="mv-foot mv-foot-l" cx="66" cy="137" rx="11.5" ry="6.8" fill="url(#mvFoot)" />
              <ellipse className="mv-foot mv-foot-r" cx="94" cy="137" rx="11.5" ry="6.8" fill="url(#mvFoot)" />
            </g>
            <g className="mv-torso">
              <circle className="mv-body" cx="80" cy="84" r="44" fill="url(#mvBody)" stroke={MINT_LINE} strokeWidth="2.6" />
              <circle cx="80" cy="84" r="39.5" fill="none" stroke="#fff" strokeOpacity="0.55" strokeWidth="2" />
              <ellipse cx="62" cy="60" rx="13" ry="7" transform="rotate(-35 62 60)" fill="#fff" opacity="0.85" />
              <g className="mv-face">
                <ellipse className="mv-cheek" cx="59" cy="95" rx="6" ry="3.4" fill="#ff8f9e" opacity="0.42" />
                <ellipse className="mv-cheek" cx="101" cy="95" rx="6" ry="3.4" fill="#ff8f9e" opacity="0.42" />
                <EyesPart v={p.eyes} />
                <MouthPart v={p.mouth} />
              </g>
              <g className="mv-phones">
                <path d="M39 84 C39 29 121 29 121 84" fill="none" stroke={COBALT} strokeWidth="7.5" strokeLinecap="round" />
                <path d="M47 60 C55 42 72 36 84 36" fill="none" stroke="#6f98f2" strokeWidth="2.2" strokeLinecap="round" />
                <rect x="30" y="70" width="15" height="29" rx="7.5" fill={COBALT} />
                <rect x="115" y="70" width="15" height="29" rx="7.5" fill={COBALT} />
                <rect x="121" y="78.5" width="3" height="12" rx="1" fill="#fff" />
                <rect x="116.5" y="83" width="12" height="3" rx="1" fill="#fff" />
                <path className="mv-boom" d="M37 97 Q39 116 60 116" fill="none" stroke={COBALT} strokeWidth="3.2" strokeLinecap="round" />
                <circle className="mv-mic" cx="62" cy="116" r="4.6" fill="#dc3e43" />
              </g>
              {p.hand && (
                <g className="mv-hand">
                  <circle cx="123" cy="110" r="9.5" fill="url(#mvBody)" stroke={MINT_LINE} strokeWidth="2.4" />
                </g>
              )}
            </g>
            {p.fx.map((f) => (
              <FxPart key={f} fx={f} />
            ))}
          </g>
        </g>
      </svg>
    </div>
  );
});
