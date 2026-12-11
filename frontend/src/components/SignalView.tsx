import { useEffect, useMemo, useRef } from "react";
import type { Analysis } from "../api";

// Palette perceptuelle proche de « magma » : la luminosité croît avec l'énergie,
// ce qui reste lisible en niveaux de gris et pour les daltoniens.
const STOPS: [number, [number, number, number]][] = [
  [0, [0, 0, 4]],
  [0.25, [59, 15, 112]],
  [0.5, [140, 41, 129]],
  [0.75, [222, 73, 104]],
  [0.9, [254, 159, 109]],
  [1, [252, 253, 191]],
];
const LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
    const [t0, c0] = STOPS[k];
    const [t1, c1] = STOPS[k + 1];
    const u = (t - t0) / (t1 - t0);
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = c0[c] + (c1[c] - c0[c]) * u;
  }
  return lut;
})();

const DYNAMIC_RANGE_DB = 75;

function spectrogramImage(spec: Analysis["spectrogram"]): HTMLCanvasElement {
  const raw = Uint8Array.from(atob(spec.data), (c) => c.charCodeAt(0));
  const { frames, bins, floor_db } = spec;
  // Plage d'affichage : du maximum du fichier jusqu'à 75 dB en dessous.
  let max = 0;
  for (let i = 0; i < raw.length; i++) if (raw[i] > max) max = raw[i];
  const step = -floor_db / 255;
  const lo = max - DYNAMIC_RANGE_DB / step;
  const img = new ImageData(frames, bins);
  for (let f = 0; f < frames; f++) {
    for (let b = 0; b < bins; b++) {
      const v = raw[f * bins + b];
      const idx = Math.max(0, Math.min(255, Math.round(((v - lo) / (max - lo)) * 255)));
      const p = ((bins - 1 - b) * frames + f) * 4; // basses fréquences en bas
      img.data[p] = LUT[idx * 3];
      img.data[p + 1] = LUT[idx * 3 + 1];
      img.data[p + 2] = LUT[idx * 3 + 2];
      img.data[p + 3] = 255;
    }
  }
  const c = document.createElement("canvas");
  c.width = frames;
  c.height = bins;
  c.getContext("2d")!.putImageData(img, 0, 0);
  return c;
}

function useWidth(ref: React.RefObject<HTMLElement>) {
  const width = useRef(0);
  const listeners = useRef<(() => void)[]>([]);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => {
      width.current = e.contentRect.width;
      listeners.current.forEach((l) => l());
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return { width, listeners };
}

interface Props {
  analysis: Analysis;
  tone: "orig" | "veil";
  height?: number;
  audio?: HTMLAudioElement | null; // élément audio dont on suit la position
  marker?: number | null; // instant sélectionné (s)
  onPick?: (t: number) => void;
  label: string;
}

export function SignalView({ analysis, tone, height = 180, audio, marker, onPick, label }: Props) {
  const screenRef = useRef<HTMLDivElement>(null);
  const specRef = useRef<HTMLCanvasElement>(null);
  const waveRef = useRef<HTMLCanvasElement>(null);
  const headRef = useRef<HTMLDivElement>(null);
  const { width, listeners } = useWidth(screenRef);
  const duration = analysis.meta.duration_s;
  const image = useMemo(() => spectrogramImage(analysis.spectrogram), [analysis.spectrogram]);

  useEffect(() => {
    const draw = () => {
      const w = width.current;
      if (!w) return;
      const dpr = window.devicePixelRatio || 1;
      const spec = specRef.current!;
      spec.width = Math.round(w * dpr);
      spec.height = Math.round(height * dpr);
      spec.style.height = `${height}px`;
      const ctx = spec.getContext("2d")!;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(image, 0, 0, spec.width, spec.height);

      const wave = waveRef.current!;
      const wh = 44;
      wave.width = Math.round(w * dpr);
      wave.height = Math.round(wh * dpr);
      const wc = wave.getContext("2d")!;
      wc.scale(dpr, dpr);
      wc.clearRect(0, 0, w, wh);
      const color = getComputedStyle(wave).getPropertyValue(tone === "veil" ? "--veil" : "--orig").trim();
      wc.fillStyle = color;
      const { min, max } = analysis.waveform;
      const n = min.length;
      const peak = Math.max(1e-3, ...max.map(Math.abs), ...min.map(Math.abs));
      for (let x = 0; x < w; x++) {
        const i = Math.min(n - 1, Math.floor((x / w) * n));
        const top = wh / 2 - (max[i] / peak) * (wh / 2 - 1);
        const bot = wh / 2 - (min[i] / peak) * (wh / 2 - 1);
        wc.fillRect(x, top, 1, Math.max(1, bot - top));
      }
    };
    listeners.current = [draw];
    draw();
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", draw);
    return () => mq.removeEventListener("change", draw);
  }, [image, analysis.waveform, height, tone, width, listeners]);

  // Tête de lecture : déplacée par transform, sans redessiner le canvas.
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const head = headRef.current;
      if (head) {
        const t = audio ? audio.currentTime : 0;
        head.style.display = audio && (t > 0 || !audio.paused) ? "block" : "none";
        head.style.transform = `translateX(${(t / duration) * width.current}px)`;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [audio, duration, width]);

  const pick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!onPick) return;
    const r = e.currentTarget.getBoundingClientRect();
    onPick(Math.max(0, Math.min(duration, ((e.clientX - r.left) / r.width) * duration)));
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (!onPick || marker == null) return;
    const step = e.shiftKey ? 0.1 : 0.01;
    if (e.key === "ArrowRight") onPick(Math.min(duration, marker + step));
    if (e.key === "ArrowLeft") onPick(Math.max(0, marker - step));
  };

  const maxKHz = analysis.spectrogram.max_freq / 1000;
  const freqTicks = [0, 2, 4, 6, 8].filter((k) => k <= maxKHz);
  const timeTicks = Array.from({ length: 5 }, (_, i) => (duration * i) / 4);

  return (
    <div className="signal">
      <div className="signal-canvas-wrap">
        <div />
        <canvas ref={waveRef} className="wave-canvas" aria-hidden="true" />
      </div>
      <div className="signal-canvas-wrap">
        <div className="freq-axis" style={{ height }} aria-hidden="true">
          {freqTicks.map((k) => (
            <span key={k} style={{ top: `${(1 - k / maxKHz) * 100}%` }}>{k === 0 ? "0" : `${k}k`}</span>
          ))}
        </div>
        <div
          ref={screenRef}
          className="screen"
          onClick={pick}
          onKeyDown={onKey}
          tabIndex={onPick ? 0 : -1}
          role={onPick ? "slider" : "img"}
          aria-label={onPick ? `${label} : choisir un instant` : `Spectrogramme : ${label}`}
          aria-valuemin={onPick ? 0 : undefined}
          aria-valuemax={onPick ? duration : undefined}
          aria-valuenow={onPick ? marker ?? 0 : undefined}
          style={{ cursor: onPick ? "crosshair" : "default" }}
        >
          <canvas ref={specRef} />
          <div ref={headRef} className="playhead" style={{ display: "none" }} />
          {marker != null && (
            <div className="marker" style={{ left: `${(marker / duration) * 100}%` }} />
          )}
        </div>
      </div>
      <div className="signal-canvas-wrap">
        <div />
        <div>
          <div className="vad-track" title="Parole détectée (VAD)">
            {analysis.meta.segments.map(([s, e], i) => (
              <span key={i} style={{ left: `${(s / duration) * 100}%`, width: `${((e - s) / duration) * 100}%` }} />
            ))}
          </div>
          <div className="time-axis" aria-hidden="true">
            {timeTicks.map((t, i) => <span key={i}>{t.toFixed(1)} s</span>)}
          </div>
        </div>
      </div>
    </div>
  );
}
