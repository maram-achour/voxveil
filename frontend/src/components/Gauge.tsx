import { num } from "../format";

// Échelle de similarité cosinus ECAPA : -0,25 à 1. Le seuil de décision est une ligne pointillée.
const LO = -0.25;
const HI = 1;

interface Props {
  score: number;
  threshold: number;
  tone: "orig" | "veil";
  label: string;
}

export function Gauge({ score, threshold, tone, label }: Props) {
  const x = (v: number) => ((Math.max(LO, Math.min(HI, v)) - LO) / (HI - LO)) * 100;
  const color = tone === "veil" ? "var(--veil)" : "var(--orig)";
  return (
    <svg className="gauge" viewBox="0 0 100 40" preserveAspectRatio="none" role="img"
         aria-label={`${label} : similarité ${num(score)}, seuil ${num(threshold)}`}>
      <rect x="0" y="12" width="100" height="8" rx="2" fill="var(--surface-2)" />
      <rect x={x(threshold)} y="12" width={100 - x(threshold)} height="8" fill="var(--exposed-soft)" />
      <rect x={x(0)} y="12" width={Math.max(0, x(score) - x(0))} height="8" fill={color} />
      {score < 0 && <rect x={x(score)} y="12" width={x(0) - x(score)} height="8" fill={color} opacity="0.5" />}
      <line x1={x(threshold)} x2={x(threshold)} y1="6" y2="26" stroke="var(--exposed)" strokeWidth="0.6"
            strokeDasharray="1.5 1" vectorEffect="non-scaling-stroke" />
      <line x1={x(0)} x2={x(0)} y1="10" y2="22" stroke="var(--ink-3)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function GaugeScale({ threshold }: { threshold: number }) {
  const x = (v: number) => `${((v - LO) / (HI - LO)) * 100}%`;
  return (
    <div style={{ position: "relative", height: 16, fontFamily: "var(--mono)", fontSize: 10.5, color: "var(--ink-3)" }}
         aria-hidden="true">
      {[0, 0.5, 1].map((v) => (
        <span key={v} style={{ position: "absolute", left: x(v), transform: "translateX(-50%)" }}>{num(v, v === 0 ? 0 : 1)}</span>
      ))}
      <span style={{ position: "absolute", left: x(threshold), transform: "translateX(-50%)", color: "var(--exposed)", top: -2 }}>
        seuil
      </span>
    </div>
  );
}
