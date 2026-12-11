import { Mic, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { MicRecorder, type Recording } from "../audio/recorder";
import { num } from "../format";
import { Note } from "./Note";

interface Props {
  onRecorded: (rec: Recording) => void;
  minSeconds?: number;
  maxSeconds?: number;
  disabled?: boolean;
  idleLabel?: string;
}

export function Recorder({ onRecorded, minSeconds = 2, maxSeconds = 60, disabled, idleLabel = "Enregistrer au micro" }: Props) {
  const rec = useRef<MicRecorder | null>(null);
  const [live, setLive] = useState(false);
  const [level, setLevel] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [tooShort, setTooShort] = useState(false);

  useEffect(() => () => rec.current?.cancel(), []);

  const stop = async () => {
    const r = rec.current;
    if (!r) return;
    rec.current = null;
    setLive(false);
    setLevel(0);
    const out = await r.stop();
    if (out.duration < minSeconds) {
      setTooShort(true);
      return;
    }
    onRecorded(out);
  };

  const start = async () => {
    setError(null);
    setTooShort(false);
    const r = new MicRecorder(
      (rms, s) => {
        setLevel(Math.min(1, Math.sqrt(rms) * 2.2)); // échelle perceptive approximative
        setElapsed(s);
      },
      maxSeconds,
      () => void stop(),
    );
    try {
      await r.start();
      rec.current = r;
      setElapsed(0);
      setLive(true);
    } catch (e) {
      r.cancel();
      setError((e as Error).message);
    }
  };

  return (
    <div className="recorder">
      <button
        type="button"
        className={`rec-btn${live ? " live" : ""}`}
        onClick={live ? stop : start}
        disabled={disabled}
        aria-pressed={live}
      >
        <span className="rec-icon">{live ? <Square size={14} fill="currentColor" /> : <Mic size={16} />}</span>
        <span style={{ flex: 1 }}>{live ? "Arrêter l'enregistrement" : idleLabel}</span>
        <span className="mono small muted">{live ? `${num(elapsed, 1)} s` : `max ${maxSeconds} s`}</span>
      </button>
      {live && (
        <div className="level" role="meter" aria-label="Niveau du micro" aria-valuemin={0} aria-valuemax={1} aria-valuenow={level}>
          <span style={{ width: `${level * 100}%` }} />
        </div>
      )}
      {tooShort && <Note tone="warn">Enregistrement trop court : parlez au moins {minSeconds} s.</Note>}
      {error && <Note tone="error">{error}</Note>}
    </div>
  );
}
