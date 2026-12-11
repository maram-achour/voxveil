import { LoaderCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, errorMessage, type LpcView } from "../api";
import { Note } from "../components/Note";
import { SignalView } from "../components/SignalView";
import { hz, num } from "../format";
import { useAnalysis, useSession } from "../state";

export function Anatomy() {
  const [s, update] = useSession();
  const { data: analysis, loading: aLoading, error: aError } = useAnalysis(s.original?.id);
  const [t, setT] = useState<number | null>(null);
  const [view, setView] = useState<LpcView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Instant par défaut : milieu du premier segment de parole.
  useEffect(() => {
    if (!s.original) return;
    const seg = s.original.segments[0];
    setT(seg ? (seg[0] + seg[1]) / 2 : s.original.duration_s / 2);
  }, [s.original]);

  // Requête débattue : le curseur α et le clic restent fluides.
  useEffect(() => {
    if (!s.original || t == null) return;
    const ctrl = new AbortController();
    const id = window.setTimeout(async () => {
      setLoading(true);
      try {
        setView(await api.lpc(s.original!.id, t, s.alpha, s.order, ctrl.signal));
        setError(null);
      } catch (e) {
        const m = errorMessage(e);
        if (m) setError(m);
      } finally {
        if (!ctrl.signal.aborted) setLoading(false);
      }
    }, 90);
    return () => {
      ctrl.abort();
      window.clearTimeout(id);
    };
  }, [s.original, t, s.alpha, s.order]);

  if (!s.original) {
    return (
      <>
        <Head />
        <div className="panel"><div className="empty"><strong>Aucune voix à analyser</strong>Chargez d'abord une voix dans le <a href="#/studio">Studio</a>.</div></div>
      </>
    );
  }

  return (
    <>
      <Head />
      <div className="stack">
        <section className="panel">
          <div className="panel-head">
            <span className="swatch orig" aria-hidden="true" />
            <h2>Voix originale</h2>
            <span className="small muted">Cliquez dans le spectrogramme pour choisir la trame analysée (flèches : ajuster).</span>
            {t != null && <span className="mono small" style={{ marginLeft: "auto" }}>t = {num(t, 3)} s</span>}
          </div>
          <div className="panel-body">
            {aLoading && !analysis && <div className="empty"><LoaderCircle className="spin" size={18} /></div>}
            {aError && <Note tone="error">{aError}</Note>}
            {analysis && <SignalView analysis={analysis} tone="orig" height={140} marker={t} onPick={setT} label="Voix originale" />}
          </div>
        </section>

        <section className="panel">
          <div className="panel-body">
            <div className="row spread" style={{ alignItems: "end" }}>
              <div className="alpha" style={{ flex: "1 1 320px", maxWidth: 520 }}>
                <div className="alpha-readout">
                  <label htmlFor="alpha-a" className="label">Coefficient α (partagé avec le Studio)</label>
                  <span className="alpha-value">{num(s.alpha)}</span>
                </div>
                <input id="alpha-a" type="range" min={0.5} max={1.2} step={0.01} value={s.alpha}
                       onChange={(e) => update({ alpha: Number(e.target.value), random: false })} />
                <div className="scale abs" aria-hidden="true">
                  <span style={{ left: 0, transform: "none" }}>0,50</span>
                  <span style={{ left: `${(0.5 / 0.7) * 100}%` }}>1,00 identité</span>
                  <span style={{ left: "100%", transform: "translateX(-100%)" }}>1,20</span>
                </div>
              </div>
              <div className="legend">
                <span><i style={{ borderColor: "var(--ink-3)", borderTopWidth: 1 }} />spectre de la trame</span>
                <span><i style={{ borderColor: "var(--orig)" }} />enveloppe LPC originale</span>
                <span><i style={{ borderColor: "var(--veil)" }} />enveloppe après θ → θ<sup>α</sup></span>
                {loading && <LoaderCircle size={14} className="spin" aria-label="Calcul en cours" />}
              </div>
            </div>
          </div>
        </section>

        {error && <Note tone="error">{error}</Note>}
        {view?.silent && <Note tone="warn">Cette trame est quasi silencieuse : choisissez un instant où la personne parle.</Note>}

        {view && (
          <div className="anatomy">
            <section className="panel">
              <div className="panel-head"><h3>Spectre et enveloppe spectrale</h3>
                <span className="small muted">trame de 32 ms, ordre {view.order}</span></div>
              <div className="panel-body"><SpectrumChart view={view} /></div>
            </section>
            <section className="panel">
              <div className="panel-head"><h3>Pôles du filtre 1/A(z)</h3>
                <span className="small muted">demi-plan supérieur</span></div>
              <div className="panel-body"><ZPlane view={view} sr={s.original.sr} /></div>
            </section>
          </div>
        )}

        {view && <FormantTable view={view} />}
      </div>
    </>
  );
}

function Head() {
  return (
    <div className="page-head">
      <div>
        <h1>Anatomie du masque</h1>
        <p>Le filtre LPC modélise le conduit vocal : ses pôles donnent les formants, qui portent une grande part de l'identité. La transformation de McAdams déplace leurs angles sans changer leur rayon : le filtre reste stable, l'excitation (hauteur, rythme) est intacte.</p>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ spectre
function SpectrumChart({ view }: { view: LpcView }) {
  const W = 640, H = 300, L = 44, R = 12, T = 28, B = 32;
  const maxF = view.freqs[view.freqs.length - 1];
  const all = [...view.spectrum_db, ...view.envelope_db, ...view.envelope_new_db];
  const top = Math.ceil((Math.max(...all) + 5) / 10) * 10;
  const bottom = top - 80;
  const x = (f: number) => L + (f / maxF) * (W - L - R);
  const y = (db: number) => T + ((top - Math.max(bottom, Math.min(top, db))) / (top - bottom)) * (H - T - B);
  const path = (arr: number[]) => arr.map((v, i) => `${i ? "L" : "M"}${x(view.freqs[i]).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  const kHz = Array.from({ length: Math.floor(maxF / 1000) + 1 }, (_, i) => i * 1000);
  const dbTicks = [0, 20, 40, 60, 80].map((d) => top - d);

  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" style={{ maxWidth: 760, margin: "0 auto" }}
         aria-label={`Spectre et enveloppes LPC. Formants originaux ${view.formants.map((f) => hz(f)).join(", ")} ; après transformation ${view.formants_new.map((f) => hz(f)).join(", ")}.`}>
      {kHz.map((f) => (
        <g key={f}>
          <line x1={x(f)} x2={x(f)} y1={T} y2={H - B} stroke="var(--rule)" />
          <text x={x(f)} y={H - B + 16} textAnchor="middle">{f / 1000}k</text>
        </g>
      ))}
      {dbTicks.map((d) => (
        <g key={d}>
          <line x1={L} x2={W - R} y1={y(d)} y2={y(d)} stroke="var(--rule)" strokeDasharray="2 3" />
          <text x={L - 6} y={y(d) + 4} textAnchor="end">{d}</text>
        </g>
      ))}
      <text x={L - 6} y={T - 12} textAnchor="end">dB</text>
      <text x={W - R} y={H - 4} textAnchor="end">Hz</text>
      <path d={path(view.spectrum_db)} fill="none" stroke="var(--ink-3)" strokeWidth="0.8" opacity="0.7" />
      <path d={path(view.envelope_db)} fill="none" stroke="var(--orig)" strokeWidth="2" />
      <path d={path(view.envelope_new_db)} fill="none" stroke="var(--veil)" strokeWidth="2" />
      {view.formants.slice(0, 3).map((f, i) => (
        <g key={`o${i}`}>
          <line x1={x(f)} x2={x(f)} y1={T - 4} y2={T + 6} stroke="var(--orig)" strokeWidth="1.5" />
          <text className="lbl" x={x(f)} y={T - 8} textAnchor="middle" style={{ fill: "var(--orig)" }}>F{i + 1}</text>
        </g>
      ))}
      {view.formants_new.slice(0, 3).map((f, i) => (
        <line key={`n${i}`} x1={x(f)} x2={x(f)} y1={T + 6} y2={T + 16} stroke="var(--veil)" strokeWidth="1.5" />
      ))}
    </svg>
  );
}

// ------------------------------------------------------------------ plan z
function ZPlane({ view, sr }: { view: LpcView; sr: number }) {
  const S = 340, C = S / 2, Rad = 140;
  const px = (re: number) => C + re * Rad;
  const py = (im: number) => C + 10 - im * Rad; // le demi-plan supérieur occupe le haut
  const upper = useMemo(() => view.poles.filter(([, im]) => im > 1e-9), [view.poles]);
  const real = view.poles.filter(([, im]) => Math.abs(im) <= 1e-9);
  const moved = upper.map(([re, im]) => {
    const r = Math.hypot(re, im);
    const th = Math.atan2(im, re);
    const th2 = Math.min(Math.PI, Math.max(0, th ** view.alpha));
    return { r, th, th2, x2: r * Math.cos(th2), y2: r * Math.sin(th2) };
  });
  const arc = (r: number, a: number, b: number) => {
    const large = Math.abs(b - a) > Math.PI ? 1 : 0;
    const sweep = b > a ? 0 : 1;
    return `M${px(r * Math.cos(a))} ${py(r * Math.sin(a))}A${r * Rad} ${r * Rad} 0 ${large} ${sweep} ${px(r * Math.cos(b))} ${py(r * Math.sin(b))}`;
  };
  const freqTicks = [500, 1000, 2000, 3000, 4000, 6000];
  const pivotHz = (1 * sr) / (2 * Math.PI);

  return (
    <svg className="chart" viewBox={`0 0 ${S} ${C + 40}`} role="img" style={{ maxWidth: 440, margin: "0 auto" }}
         aria-label={`Plan complexe : ${upper.length} paires de pôles complexes, déplacées selon θ puissance ${num(view.alpha)}.`}>
      <path d={`M${px(-1)} ${py(0)}A${Rad} ${Rad} 0 0 1 ${px(1)} ${py(0)}`} fill="none" stroke="var(--rule-strong)" />
      <line x1={px(-1.08)} x2={px(1.08)} y1={py(0)} y2={py(0)} stroke="var(--rule-strong)" />
      {freqTicks.map((f) => {
        const a = (2 * Math.PI * f) / sr;
        if (a > Math.PI) return null;
        return (
          <g key={f}>
            <line x1={px(Math.cos(a))} y1={py(Math.sin(a))} x2={px(1.06 * Math.cos(a))} y2={py(1.06 * Math.sin(a))} stroke="var(--ink-3)" />
            <text x={px(1.15 * Math.cos(a))} y={py(1.15 * Math.sin(a)) + 4} textAnchor="middle">{f >= 1000 ? `${f / 1000}k` : f}</text>
          </g>
        );
      })}
      {/* point fixe de θ → θ^α : θ = 1 rad */}
      <line x1={px(0)} y1={py(0)} x2={px(Math.cos(1))} y2={py(Math.sin(1))} stroke="var(--exposed)" strokeDasharray="3 3" />
      <text className="lbl" x={px(1.02 * Math.cos(1)) + 6} y={py(1.02 * Math.sin(1)) - 6} style={{ fill: "var(--exposed)", fontSize: 11 }}>
        1 rad ≈ {hz(pivotHz)}
      </text>
      {moved.map((m, i) => Math.abs(m.th2 - m.th) > 0.003 && (
        <path key={`a${i}`} d={arc(m.r, m.th, m.th2)} fill="none" stroke="var(--veil)" strokeWidth="1" opacity="0.6" />
      ))}
      {upper.map(([re, im], i) => (
        <circle key={`o${i}`} cx={px(re)} cy={py(im)} r="4" fill="var(--surface)" stroke="var(--orig)" strokeWidth="1.5" />
      ))}
      {real.map(([re], i) => (
        <circle key={`r${i}`} cx={px(re)} cy={py(0)} r="3.5" fill="var(--surface)" stroke="var(--ink-3)" strokeWidth="1.2" />
      ))}
      {moved.map((m, i) => (
        <circle key={`n${i}`} r="4" cx={0} cy={0} fill="var(--veil)"
                style={{ transform: `translate(${px(m.x2)}px, ${py(m.y2)}px)`, transition: "transform 160ms ease-out" }} />
      ))}
      <text x={px(0)} y={C + 34} textAnchor="middle">○ original   ● après transformation   (rayon inchangé)</text>
    </svg>
  );
}

// ------------------------------------------------------------------ formants
function FormantTable({ view }: { view: LpcView }) {
  const n = Math.min(4, Math.max(view.formants.length, view.formants_new.length));
  if (!n) return null;
  return (
    <section className="panel">
      <div className="panel-head"><h3>Formants estimés</h3>
        <span className="small muted">pôles de largeur de bande &lt; 400 Hz ; F = θ·fe / 2π</span></div>
      <div style={{ overflowX: "auto" }}>
        <table className="table">
          <thead><tr><th>Formant</th><th className="num">Original</th><th className="num">Après α = {num(view.alpha)}</th><th className="num">Écart</th></tr></thead>
          <tbody>
            {Array.from({ length: n }, (_, i) => {
              const a = view.formants[i];
              const b = view.formants_new[i];
              return (
                <tr key={i}>
                  <td>F{i + 1}</td>
                  <td className="num">{a != null ? hz(a) : "—"}</td>
                  <td className="num" style={{ color: "var(--veil-ink)" }}>{b != null ? hz(b) : "—"}</td>
                  <td className="num">{a != null && b != null ? `${b >= a ? "+" : ""}${num(((b - a) / a) * 100, 0)} %` : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
