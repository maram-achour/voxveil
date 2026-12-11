import {
  ArrowLeftRight, ChevronRight, Download, FileAudio, Fingerprint, FileText, LoaderCircle, Mic, Pause, Play,
  Shuffle, VenetianMask, Gauge as GaugeIcon,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorMessage, type AudioMeta, type Identification, type Sample, type Speaker } from "../api";
import type { Recording } from "../audio/recorder";
import { FileDrop } from "../components/FileDrop";
import { Gauge, GaugeScale } from "../components/Gauge";
import { Note } from "../components/Note";
import { Recorder } from "../components/Recorder";
import { SignalView } from "../components/SignalView";
import { clock, num, pct, seconds, wordDiff } from "../format";
import { useAnalysis, useSession } from "../state";

type SourceMode = "mic" | "file" | "sample";

// ======================================================================= Studio
export function Studio() {
  const [s, update] = useSession();
  const audioA = useRef<HTMLAudioElement>(null);
  const audioB = useRef<HTMLAudioElement>(null);
  const [els, setEls] = useState<{ a: HTMLAudioElement | null; b: HTMLAudioElement | null }>({ a: null, b: null });
  useEffect(() => setEls({ a: audioA.current, b: audioB.current }), [s.original?.id, s.transformed?.id]);

  const setOriginal = (meta: AudioMeta) =>
    update({ original: meta, transformed: null, comparison: null, reference: meta.reference_text ?? "" });

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Studio</h1>
          <p>Choisissez une voix, appliquez le masque, puis mesurez ce qu'il change : l'identité doit disparaître, les mots doivent rester.</p>
        </div>
      </div>
      <div className="studio">
        <aside className="rail" aria-label="Réglages">
          <div className="rail-section">
            <SourcePicker current={s.original} onLoaded={setOriginal} />
          </div>
          <div className="rail-section">
            <MaskControls />
          </div>
          <div className="rail-section">
            <MeasureControls />
          </div>
        </aside>

        <div className="stack">
          {s.original && (
            <>
              <audio ref={audioA} src={api.fileUrl(s.original.id)} preload="auto" />
              {s.transformed && <audio ref={audioB} src={api.fileUrl(s.transformed.id)} preload="auto" />}
              <Transport a={els.a} b={s.transformed ? els.b : null} />
            </>
          )}
          <SignalPanel meta={s.original} tone="orig" title="Original" audio={els.a} />
          <SignalPanel meta={s.transformed} tone="veil" title="Transformé" audio={els.b} hasSource={!!s.original} />
          <ResultsPanel />
        </div>
      </div>
    </>
  );
}

// ======================================================================= Source
function SourcePicker({ current, onLoaded }: { current: AudioMeta | null; onLoaded: (m: AudioMeta) => void }) {
  const [mode, setMode] = useState<SourceMode>("sample");
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.samples().then(setSamples).catch(() => setSamples([]));
  }, []);

  const run = async (label: string, fn: () => Promise<AudioMeta>) => {
    setBusy(label);
    setError(null);
    try {
      onLoaded(await fn());
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="stack">
      <div className="step-title"><span className="mono">1</span>Source</div>
      <div className="segmented" role="group" aria-label="Type de source">
        <button type="button" aria-pressed={mode === "sample"} onClick={() => setMode("sample")}><FileAudio size={14} />Exemple</button>
        <button type="button" aria-pressed={mode === "mic"} onClick={() => setMode("mic")}><Mic size={14} />Micro</button>
        <button type="button" aria-pressed={mode === "file"} onClick={() => setMode("file")}>Fichier</button>
      </div>

      {mode === "mic" && (
        <>
          <Recorder minSeconds={2} maxSeconds={60} disabled={!!busy}
                    onRecorded={(r: Recording) => run("Analyse de l'enregistrement…", () => api.upload(r.blob, "micro.wav", "microphone"))} />
          <p className="hint">Parlez naturellement pendant 5 à 10 secondes. Le traitement automatique du navigateur (réduction de bruit, gain) est désactivé pour garder le signal brut.</p>
        </>
      )}
      {mode === "file" && (
        <FileDrop disabled={!!busy} onFile={(f) => run("Import du fichier…", () => api.upload(f, f.name, "upload"))} />
      )}
      {mode === "sample" && (
        <div className="sample-list">
          {samples === null && <span className="hint">Chargement des exemples…</span>}
          {samples?.length === 0 && (
            <Note>Aucun exemple installé. Lancez <code>scripts\make_tts_samples.ps1</code> dans le dossier backend.</Note>
          )}
          {samples?.map((sm) => (
            <button key={sm.id} type="button" className="sample" disabled={!!busy}
                    aria-pressed={current?.source === "sample" && current?.filename === `${sm.id}.wav`}
                    onClick={() => run("Chargement de l'exemple…", () => api.loadSample(sm.id))}>
              <span className="voice">{sm.voice.replace(/^Microsoft /, "").replace(/ Desktop$/, "")}
                {sm.synthetic && <span className="tag synthetic">voix de synthèse</span>}</span>
              <span className="text">{sm.text}</span>
            </button>
          ))}
        </div>
      )}

      {busy && <div className="row small muted"><LoaderCircle size={14} className="spin" />{busy}</div>}
      {error && <Note tone="error">{error}</Note>}
      {current?.warnings.map((w) => <Note key={w} tone="warn">{w}</Note>)}
    </div>
  );
}

// ======================================================================= Masque
function MaskControls() {
  const [s, update] = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const applied = s.transformed?.params;
  const stale = applied && !s.random && (applied.random || Math.abs(applied.alpha - s.alpha) > 1e-6 || applied.order !== s.order);

  const apply = async () => {
    if (!s.original) return;
    setBusy(true);
    setError(null);
    try {
      const t = await api.anonymize(s.original.id, s.random ? null : s.alpha, s.order);
      update({ transformed: t, comparison: null });
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="step-title"><span className="mono">2</span>Masque de McAdams</div>
      <div className="alpha">
        <div className="alpha-readout">
          <label htmlFor="alpha" className="label">Coefficient α</label>
          <span className={`alpha-value${s.random ? " dim" : ""}`} aria-live="polite">
            {s.random ? "0,5 – 0,9" : num(s.alpha)}
          </span>
        </div>
        <input id="alpha" type="range" min={0.5} max={1} step={0.01} value={s.alpha} disabled={s.random}
               onChange={(e) => update({ alpha: Number(e.target.value) })}
               aria-describedby="alpha-help" />
        <div className="scale" aria-hidden="true"><span>0,50 fort</span><span>0,75</span><span>1,00 aucun</span></div>
        <p id="alpha-help" className="hint">
          Chaque pôle du filtre LPC passe de l'angle θ à θ<sup>α</sup> : les formants se resserrent autour de 2,5 kHz, le timbre change, la hauteur et le rythme restent.
        </p>
      </div>
      <label className="check">
        <input type="checkbox" checked={s.random} onChange={(e) => update({ random: e.target.checked })} />
        <span><Shuffle size={13} aria-hidden="true" /> α aléatoire dans [0,5 ; 0,9], comme le VoicePrivacy Challenge (plus difficile à inverser)</span>
      </label>
      <details className="advanced">
        <summary><ChevronRight size={14} aria-hidden="true" />Réglages avancés</summary>
        <div className="field" style={{ marginTop: 10 }}>
          <label htmlFor="order">Ordre LPC</label>
          <select id="order" className="select" value={s.order} onChange={(e) => update({ order: Number(e.target.value) })}>
            {[12, 16, 20, 24, 30].map((o) => <option key={o} value={o}>{o}{o === 20 ? " (recommandé à 16 kHz)" : ""}</option>)}
          </select>
        </div>
      </details>
      <button type="button" className="btn primary block" onClick={apply} disabled={!s.original || busy}>
        {busy ? <LoaderCircle size={16} className="spin" /> : <VenetianMask size={16} />}
        {applied ? "Appliquer à nouveau" : "Appliquer le masque"}
      </button>
      {!s.original && <p className="hint">Choisissez d'abord une source.</p>}
      {stale && <p className="hint">Réglage modifié depuis la dernière transformation.</p>}
      {error && <Note tone="error">{error}</Note>}
    </div>
  );
}

// ======================================================================= Mesure
function MeasureControls() {
  const [s, update] = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [speakers, setSpeakers] = useState<Speaker[] | null>(null);
  useEffect(() => {
    api.speakers().then(setSpeakers).catch(() => setSpeakers(null));
  }, []);
  const enrolled = speakers?.filter((sp) => sp.samples > 0).length ?? 0;

  const measure = async () => {
    if (!s.original || !s.transformed) return;
    setBusy(true);
    setError(null);
    update({ comparison: null });
    try {
      const c = await api.compare(s.original.id, s.transformed.id, s.reference.trim() || null, s.language || null);
      update({ comparison: c });
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="step-title"><span className="mono">3</span>Mesure avant / après</div>
      <div className="field">
        <label htmlFor="reference">Texte prononcé <span className="muted">(facultatif, pour le WER)</span></label>
        <textarea id="reference" className="textarea" value={s.reference} placeholder="Ce que dit l'enregistrement, mot pour mot"
                  onChange={(e) => update({ reference: e.target.value })} />
      </div>
      <div className="field">
        <label htmlFor="lang">Langue</label>
        <select id="lang" className="select" value={s.language} onChange={(e) => update({ language: e.target.value })}>
          <option value="">Détection automatique</option>
          <option value="fr">Français</option>
          <option value="en">Anglais</option>
          <option value="ar">Arabe</option>
        </select>
      </div>
      <button type="button" className="btn block" onClick={measure} disabled={!s.transformed || busy}>
        {busy ? <LoaderCircle size={16} className="spin" /> : <GaugeIcon size={16} />}
        {busy ? "Mesure en cours…" : "Mesurer"}
      </button>
      {busy && <p className="hint">Empreintes vocales (ECAPA) puis deux transcriptions (Whisper) : quelques secondes.</p>}
      {!s.transformed && <p className="hint">Disponible après application du masque.</p>}
      {speakers && enrolled === 0 && (
        <Note>Aucune voix enrôlée : on mesurera seulement la ressemblance entre l'original et la version masquée. <a href="#/voix">Enrôler une voix</a></Note>
      )}
      {error && <Note tone="error">{error}</Note>}
    </div>
  );
}

// ======================================================================= Lecture A/B
function Transport({ a, b }: { a: HTMLAudioElement | null; b: HTMLAudioElement | null }) {
  const [which, setWhich] = useState<"A" | "B">("A");
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const cur = which === "A" ? a : b;

  useEffect(() => {
    if (!cur) return;
    const read = () => setDuration(isFinite(cur.duration) ? cur.duration : 0);
    read();
    cur.addEventListener("loadedmetadata", read);
    return () => cur.removeEventListener("loadedmetadata", read);
  }, [cur]);

  useEffect(() => {
    if (!b && which === "B") setWhich("A");
  }, [b, which]);

  useEffect(() => {
    const els = [a, b].filter(Boolean) as HTMLAudioElement[];
    const onEnd = () => setPlaying(false);
    els.forEach((el) => el.addEventListener("ended", onEnd));
    const id = window.setInterval(() => cur && setTime(cur.currentTime), 100);
    return () => {
      els.forEach((el) => el.removeEventListener("ended", onEnd));
      window.clearInterval(id);
    };
  }, [a, b, cur]);

  useEffect(() => () => {
    a?.pause();
    b?.pause();
  }, [a, b]);

  const toggle = useCallback(() => {
    if (!cur) return;
    if (cur.paused) {
      void cur.play();
      setPlaying(true);
    } else {
      cur.pause();
      setPlaying(false);
    }
  }, [cur]);

  // Bascule A/B au même instant : on entend la différence sans perdre le fil.
  const switchTo = useCallback((target: "A" | "B") => {
    const from = which === "A" ? a : b;
    const to = target === "A" ? a : b;
    if (!to || target === which) return;
    const t = from?.currentTime ?? 0;
    const wasPlaying = !!from && !from.paused;
    from?.pause();
    to.currentTime = t;
    if (wasPlaying) void to.play();
    setWhich(target);
  }, [a, b, which]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(tag)) return;
      if (e.code === "Space") {
        e.preventDefault();
        toggle();
      }
      if (e.key.toLowerCase() === "x" && b) switchTo(which === "A" ? "B" : "A");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggle, switchTo, which, b]);

  return (
    <div className="transport">
      <button type="button" className="btn icon primary" onClick={toggle} aria-label={playing ? "Pause" : "Lecture"}>
        {playing ? <Pause size={16} /> : <Play size={16} />}
      </button>
      <div className="ab" role="group" aria-label="Signal écouté">
        <button type="button" aria-pressed={which === "A"} onClick={() => switchTo("A")}>
          <span className="swatch orig" />A · original
        </button>
        <button type="button" aria-pressed={which === "B"} onClick={() => switchTo("B")} disabled={!b}>
          <span className="swatch veil" />B · transformé
        </button>
      </div>
      <span className="clock">{clock(time)} / {clock(duration)}</span>
      <span className="row small muted" style={{ marginLeft: "auto", gap: 6 }}>
        <span className="kbd">Espace</span> lecture
        {b && <><span className="kbd">X</span><ArrowLeftRight size={13} aria-hidden="true" /> A/B</>}
      </span>
    </div>
  );
}

// ======================================================================= Panneaux signal
function SignalPanel({ meta, tone, title, audio, hasSource }: {
  meta: AudioMeta | null; tone: "orig" | "veil"; title: string; audio: HTMLAudioElement | null; hasSource?: boolean;
}) {
  const { data, loading, error } = useAnalysis(meta?.id);
  return (
    <section className="panel" aria-label={title}>
      <div className="panel-head">
        <span className={`swatch ${tone}`} aria-hidden="true" />
        <h2>{title}</h2>
        {meta && (
          <div className="meta-line">
            <span>durée <b>{seconds(meta.duration_s)}</b></span>
            {meta.speech_ratio != null && <span>parole <b>{pct(meta.speech_ratio)}</b></span>}
            {meta.params && <span>α <b>{num(meta.params.alpha)}</b>{meta.params.random ? " (aléatoire)" : ""}</span>}
            {meta.processing_ms != null && <span>calcul <b>{Math.round(meta.processing_ms)} ms</b></span>}
            {meta.synthetic && <span className="tag synthetic">voix de synthèse</span>}
            {meta.source === "microphone" && <span className="tag">micro</span>}
          </div>
        )}
        {meta && tone === "veil" && (
          <a className="btn ghost" style={{ marginLeft: "auto", height: 30 }} href={api.fileUrl(meta.id)}
             download={`voxveil-alpha-${meta.params?.alpha ?? ""}.wav`}>
            <Download size={14} />WAV
          </a>
        )}
      </div>
      <div className="panel-body">
        {!meta && (
          <div className="empty">
            {tone === "orig"
              ? <><strong>Aucune voix chargée</strong>Choisissez un exemple, enregistrez-vous ou importez un fichier.</>
              : <><strong>Pas encore de version masquée</strong>{hasSource ? "Réglez α puis appliquez le masque." : "Elle apparaîtra ici après la transformation."}</>}
          </div>
        )}
        {meta && loading && !data && <div className="empty"><LoaderCircle className="spin" size={18} />Calcul du spectrogramme…</div>}
        {meta && error && <Note tone="error">{error}</Note>}
        {data && <SignalView analysis={data} tone={tone} audio={audio} label={title} />}
      </div>
    </section>
  );
}

// ======================================================================= Résultats
function Verdict({ id, tone, label }: { id: Identification; tone: "orig" | "veil"; label: string }) {
  return (
    <div className="gauge-block">
      <div className="verdict">
        <span className="who">
          {label} —{" "}
          {id.accepted
            ? <span className="tag exposed">reconnu : {id.best.name}</span>
            : <span className="tag safe">non reconnu</span>}
        </span>
        <span className="score">{num(id.best.score, 3)}</span>
      </div>
      <Gauge score={id.best.score} threshold={id.threshold} tone={tone} label={label} />
    </div>
  );
}

function ResultsPanel() {
  const [s] = useSession();
  const c = s.comparison;
  if (!c) return null;
  const before = c.identity_before;
  const after = c.identity_after;
  const stillTop = before && after && !after.accepted && before.accepted && after.best.speaker_id === before.best.speaker_id
    && after.scores.length > 1;
  const tb = c.transcript_before;
  const ta = c.transcript_after;
  const diff = tb && ta ? wordDiff(tb.text, ta.text) : null;

  return (
    <section className="panel" aria-label="Résultats de la mesure">
      <div className="panel-head">
        <h2>Mesures</h2>
        <span className="small muted">calculées sur les signaux réels, pas des valeurs simulées</span>
      </div>
      <div className="results">
        <section>
          <div className="result-title"><Fingerprint size={15} aria-hidden="true" />Identité (ECAPA-TDNN)</div>
          {before && after ? (
            <>
              <Verdict id={before} tone="orig" label="Avant" />
              <Verdict id={after} tone="veil" label="Après" />
              <GaugeScale threshold={c.threshold} />
              {stillTop && (
                <div style={{ marginTop: 12 }}>
                  <Note tone="warn">
                    Sous le seuil, mais <strong>{after.best.name}</strong> reste la voix la plus proche parmi les {after.scores.length} enrôlées : un attaquant qui choisit le meilleur score la retrouverait. Essayez un α plus faible.
                  </Note>
                </div>
              )}
            </>
          ) : (
            <Note>Aucune voix enrôlée : seule la ressemblance original ↔ transformé est mesurée.</Note>
          )}
          <div className="figures">
            <div className="figure"><div className="k">Similarité original ↔ masqué</div><div className="v">{num(c.original_vs_transformed, 3)}</div></div>
            <div className="figure"><div className="k">Seuil de décision</div><div className="v">{num(c.threshold, 2)}</div></div>
          </div>
        </section>

        <section>
          <div className="result-title"><FileText size={15} aria-hidden="true" />Intelligibilité (Whisper)</div>
          {diff && tb && ta ? (
            <>
              <div className="transcript-block">
                <div className="label" style={{ marginBottom: 4 }}><span className="swatch orig" style={{ display: "inline-block", marginRight: 6 }} />Avant</div>
                <p className="transcript">
                  {tb.text ? diff.before.map((t, i) => <span key={i} className={t.same ? "" : "removed"}>{t.w} </span>) : <span className="muted">{tb.warning ?? "(rien)"}</span>}
                </p>
              </div>
              <div className="transcript-block">
                <div className="label" style={{ marginBottom: 4 }}><span className="swatch veil" style={{ display: "inline-block", marginRight: 6 }} />Après</div>
                <p className="transcript">
                  {ta.text ? diff.after.map((t, i) => <span key={i} className={t.same ? "" : "changed"}>{t.w} </span>) : <span className="muted">{ta.warning ?? "(rien)"}</span>}
                </p>
              </div>
              <div className="figures">
                {tb.wer && <div className="figure"><div className="k">WER avant</div><div className="v">{pct(tb.wer.wer, 1)}</div></div>}
                {ta.wer && <div className="figure"><div className="k">WER après</div><div className="v">{pct(ta.wer.wer, 1)}</div></div>}
                {!tb.wer && c.transcript_consistency && (
                  <div className="figure"><div className="k">Écart entre transcriptions</div><div className="v">{pct(c.transcript_consistency.wer, 1)}</div></div>
                )}
                <div className="figure"><div className="k">Transcription</div><div className="v">{num(tb.processing_s + ta.processing_s, 1)} s</div></div>
              </div>
              {!tb.wer && <p className="hint" style={{ marginTop: 10 }}>Renseignez le texte prononcé pour obtenir le WER par rapport à la référence.</p>}
            </>
          ) : (
            <Note>Transcription non demandée.</Note>
          )}
        </section>
      </div>
    </section>
  );
}
