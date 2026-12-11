import { FileAudio, Fingerprint, LoaderCircle, Mic, Plus, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errorMessage, type AudioMeta, type Identification, type Sample, type Speaker } from "../api";
import { FileDrop } from "../components/FileDrop";
import { Note } from "../components/Note";
import { Recorder } from "../components/Recorder";
import { date, num, seconds } from "../format";

// Sélecteur de source réutilisé : micro, fichier ou exemple de synthèse.
function AudioInput({ onAudio, minSeconds, busy }: { onAudio: (load: () => Promise<AudioMeta>) => void; minSeconds: number; busy: boolean }) {
  const [mode, setMode] = useState<"mic" | "file" | "sample">("mic");
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    api.samples().then(setSamples).catch(() => setSamples([]));
  }, []);
  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="segmented" role="group" aria-label="Source">
        <button type="button" aria-pressed={mode === "mic"} onClick={() => setMode("mic")}><Mic size={14} />Micro</button>
        <button type="button" aria-pressed={mode === "file"} onClick={() => setMode("file")}>Fichier</button>
        <button type="button" aria-pressed={mode === "sample"} onClick={() => setMode("sample")}><FileAudio size={14} />Exemple</button>
      </div>
      {mode === "mic" && (
        <Recorder minSeconds={minSeconds} maxSeconds={30} disabled={busy}
                  onRecorded={(r) => onAudio(() => api.upload(r.blob, "micro.wav", "microphone"))} />
      )}
      {mode === "file" && <FileDrop disabled={busy} onFile={(f) => onAudio(() => api.upload(f, f.name, "upload"))} />}
      {mode === "sample" && (
        <div className="sample-list">
          {samples.map((s) => (
            <button key={s.id} type="button" className="sample" disabled={busy} onClick={() => onAudio(() => api.loadSample(s.id))}>
              <span className="voice">{s.id.replace("_", " ")} <span className="tag synthetic">voix de synthèse</span></span>
              <span className="text">{s.text}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function Speakers() {
  const [list, setList] = useState<Speaker[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = () => api.speakers().then(setList).catch((e) => setError(errorMessage(e)));
  useEffect(() => {
    void reload();
  }, []);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Voix enrôlées</h1>
          <p>Ce sont les voix que l'« attaquant » (ECAPA) cherche à reconnaître. Seule l'empreinte vocale (192 nombres) est conservée, jamais l'enregistrement.</p>
        </div>
      </div>
      {error && <Note tone="error">{error}</Note>}
      <div className="speakers">
        <div className="stack">
          <SpeakerList list={list} onChange={reload} />
          <IdentifyTest disabled={!list?.some((s) => s.samples > 0)} />
        </div>
        <NewSpeaker onCreated={reload} />
      </div>
    </>
  );
}

function SpeakerList({ list, onChange }: { list: Speaker[] | null; onChange: () => void }) {
  const [adding, setAdding] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const enroll = async (id: string, load: () => Promise<AudioMeta>) => {
    setBusy(true);
    setError(null);
    try {
      const audio = await load();
      await api.enroll(id, audio.id);
      setAdding(null);
      onChange();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (id: string) => {
    if (confirm !== id) {
      setConfirm(id);
      return;
    }
    await api.deleteSpeaker(id).catch((e) => setError(errorMessage(e)));
    setConfirm(null);
    onChange();
  };

  return (
    <section className="panel">
      <div className="panel-head"><h2>Personnes</h2>{list && <span className="small muted">{list.length} enregistrée(s)</span>}</div>
      {list === null && <div className="empty"><LoaderCircle className="spin" size={18} /></div>}
      {list?.length === 0 && (
        <div className="empty"><strong>Aucune voix enrôlée</strong>Ajoutez une personne avec le formulaire. Pour la démonstration, enrôlez au moins deux voix.</div>
      )}
      {!!list?.length && (
        <div style={{ overflowX: "auto" }}>
          <table className="table">
            <thead><tr><th>Nom</th><th className="num">Échantillons</th><th className="num">Parole</th><th>Consentement</th><th /></tr></thead>
            <tbody>
              {list.map((sp) => (
                <tr key={sp.id}>
                  <td style={{ fontWeight: 500 }}>{sp.name}{sp.samples === 0 && <span className="tag exposed" style={{ marginLeft: 8 }}>sans échantillon</span>}</td>
                  <td className="num">{sp.samples}</td>
                  <td className="num">{seconds(sp.speech_s)}</td>
                  <td className="small muted">{date(sp.consent_at)}</td>
                  <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                    <button type="button" className="btn ghost" style={{ height: 30 }} onClick={() => setAdding(adding === sp.id ? null : sp.id)}>
                      {adding === sp.id ? <X size={14} /> : <Plus size={14} />}{adding === sp.id ? "Fermer" : "Échantillon"}
                    </button>
                    <button type="button" className="btn ghost danger" style={{ height: 30 }} onClick={() => remove(sp.id)}
                            onBlur={() => setConfirm(null)} aria-label={`Supprimer ${sp.name}`}>
                      <Trash2 size={14} />{confirm === sp.id ? "Confirmer" : ""}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {adding && (
        <div className="panel-body" style={{ borderTop: "1px solid var(--rule)" }}>
          <div className="stack">
            <span className="label">Nouvel échantillon pour {list?.find((s) => s.id === adding)?.name} — au moins 3 s de parole</span>
            <AudioInput minSeconds={3} busy={busy} onAudio={(load) => enroll(adding, load)} />
            {busy && <div className="row small muted"><LoaderCircle size={14} className="spin" />Calcul de l'empreinte…</div>}
          </div>
        </div>
      )}
      {error && <div className="panel-body"><Note tone="error">{error}</Note></div>}
    </section>
  );
}

function NewSpeaker({ onCreated }: { onCreated: () => void }) {
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const [created, setCreated] = useState<Speaker | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const sp = await api.createSpeaker(name.trim(), consent);
      setCreated(sp);
      onCreated();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const enroll = async (load: () => Promise<AudioMeta>) => {
    if (!created) return;
    setBusy(true);
    setError(null);
    try {
      const audio = await load();
      await api.enroll(created.id, audio.id);
      setDone(true);
      onCreated();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setName("");
    setConsent(false);
    setCreated(null);
    setDone(false);
    setError(null);
  };

  return (
    <section className="panel">
      <div className="panel-head"><h2>Nouvelle voix</h2></div>
      <div className="panel-body">
        {!created ? (
          <form className="stack" onSubmit={create}>
            <div className="field">
              <label htmlFor="sp-name">Nom ou pseudonyme</label>
              <input id="sp-name" className="input" value={name} maxLength={60} onChange={(e) => setName(e.target.value)} autoComplete="off" />
            </div>
            <label className="check">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
              <span>La personne a accepté que sa voix soit enregistrée pour ce test. Son empreinte vocale reste sur cet ordinateur et peut être supprimée à tout moment.</span>
            </label>
            <button type="submit" className="btn primary" disabled={!name.trim() || !consent || busy}>
              {busy ? <LoaderCircle size={16} className="spin" /> : <Plus size={16} />}Créer
            </button>
          </form>
        ) : !done ? (
          <div className="stack">
            <p><strong>{created.name}</strong> est créé(e). Enregistrez maintenant 5 à 10 secondes de parole (au moins 3 s).</p>
            <AudioInput minSeconds={3} busy={busy} onAudio={enroll} />
            {busy && <div className="row small muted"><LoaderCircle size={14} className="spin" />Calcul de l'empreinte…</div>}
          </div>
        ) : (
          <div className="stack">
            <Note>Voix de <strong>{created.name}</strong> enrôlée. Ajouter un 2<sup>e</sup> échantillon (autre phrase) rend l'empreinte plus fiable.</Note>
            <div className="row">
              <button type="button" className="btn" onClick={() => setDone(false)}><Plus size={16} />Autre échantillon</button>
              <button type="button" className="btn ghost" onClick={reset}>Nouvelle personne</button>
            </div>
          </div>
        )}
        {error && <div style={{ marginTop: 12 }}><Note tone="error">{error}</Note></div>}
      </div>
    </section>
  );
}

function IdentifyTest({ disabled }: { disabled: boolean }) {
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Identification | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async (load: () => Promise<AudioMeta>) => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const audio = await load();
      setResult(await api.identify(audio.id));
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const x = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  return (
    <section className="panel">
      <div className="panel-head"><Fingerprint size={16} aria-hidden="true" /><h2>Test d'identification</h2>
        <span className="small muted">qui parle ? (sans masque)</span></div>
      <div className="panel-body stack">
        {disabled ? <Note>Enrôlez au moins une voix pour tester l'identification.</Note> : (
          <AudioInput minSeconds={1} busy={busy} onAudio={run} />
        )}
        {busy && <div className="row small muted"><LoaderCircle size={14} className="spin" />Comparaison des empreintes…</div>}
        {error && <Note tone="error">{error}</Note>}
        {result && (
          <div>
            <p style={{ marginBottom: 12 }}>
              {result.accepted
                ? <>Voix reconnue : <strong>{result.best.name}</strong> <span className="tag exposed">score {num(result.best.score, 3)}</span></>
                : <>Aucune voix ne dépasse le seuil <span className="tag safe">meilleur score {num(result.best.score, 3)}</span></>}
            </p>
            {result.scores.map((s, i) => (
              <div key={s.speaker_id} className="bar-row">
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{s.name}</span>
                <div className="bar" role="img" aria-label={`${s.name} : ${num(s.score, 3)}`}>
                  <span className={i === 0 ? "top" : ""} style={{ width: x(s.score) }} />
                  <i style={{ left: x(result.threshold) }} />
                </div>
                <span className="mono small" style={{ textAlign: "right" }}>{num(s.score, 3)}</span>
              </div>
            ))}
            <p className="hint" style={{ marginTop: 10 }}>Similarité cosinus entre empreintes ECAPA ; trait pointillé : seuil {num(result.threshold, 2)}. Parole analysée : {seconds(result.speech_s)}.</p>
          </div>
        )}
      </div>
    </section>
  );
}
