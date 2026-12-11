import { Upload } from "lucide-react";
import { useRef, useState } from "react";

const ACCEPT = ".wav,.flac,.ogg,.mp3,.m4a,.webm,audio/*";

export function FileDrop({ onFile, disabled }: { onFile: (f: File) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <>
      <button
        type="button"
        className={`dropzone${over ? " over" : ""}`}
        disabled={disabled}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          const f = e.dataTransfer.files[0];
          if (f) onFile(f);
        }}
      >
        <Upload size={18} aria-hidden="true" />
        <span>Déposer un fichier audio ou <u>parcourir</u></span>
        <span className="hint">WAV, FLAC, MP3, OGG, M4A — 2 min et 25 Mo au plus</span>
      </button>
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="sr-only"
        tabIndex={-1}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
          e.target.value = "";
        }}
      />
    </>
  );
}
