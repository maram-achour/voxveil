// Client de l'API locale VoxVeil. Toutes les erreurs deviennent des ApiError lisibles.

export type Segment = [number, number];

export interface AudioMeta {
  id: string;
  kind: "original" | "anonymized";
  sr: number;
  duration_s: number;
  created_at: string;
  filename?: string;
  source?: string;
  speech_ratio?: number;
  segments: Segment[];
  warnings: string[];
  peak?: number;
  parent?: string;
  params?: { method: string; alpha: number; order: number; random: boolean; seed: number | null };
  processing_ms?: number;
  real_time_factor?: number;
  reference_text?: string | null;
  synthetic?: boolean | null;
  voice?: string;
}

export interface Analysis {
  meta: AudioMeta;
  waveform: { min: number[]; max: number[] };
  spectrogram: { frames: number; bins: number; hop_s: number; max_freq: number; floor_db: number; data: string };
}

export interface LpcView {
  t: number;
  order: number;
  alpha: number;
  freqs: number[];
  spectrum_db: number[];
  envelope_db: number[];
  envelope_new_db: number[];
  poles: [number, number][];
  poles_new: [number, number][];
  formants: number[];
  formants_new: number[];
  silent: boolean;
}

export interface Wer {
  wer: number;
  substitutions: number;
  deletions: number;
  insertions: number;
  reference_words: number;
}

export interface Transcript {
  text: string;
  language: string | null;
  segments: { start: number; end: number; text: string }[];
  processing_s: number;
  real_time_factor?: number;
  wer?: Wer;
  warning?: string;
}

export interface Score {
  speaker_id: string;
  name: string;
  score: number;
}

export interface Identification {
  scores: Score[];
  best: Score;
  threshold: number;
  accepted: boolean;
  speech_s: number;
}

export interface Comparison {
  original_vs_transformed: number;
  threshold: number;
  identity_before?: Identification;
  identity_after?: Identification;
  transcript_before?: Transcript;
  transcript_after?: Transcript;
  transcript_consistency?: Wer;
}

export interface Speaker {
  id: string;
  name: string;
  consent_at: string;
  created_at: string;
  samples: number;
  speech_s: number;
}

export interface ModelInfo {
  state: "ready" | "error" | "not_loaded";
  load_s: number | null;
  error: string | null;
}

export interface Health {
  status: string;
  version: string;
  speaker_model: ModelInfo;
  asr_model: ModelInfo;
  whisper_model: string;
  speaker_threshold: number;
}

export interface Sample {
  id: string;
  voice: string;
  text: string;
  synthetic: boolean;
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError(0, "offline", "Serveur injoignable. Vérifiez que le backend est lancé (python run.py).");
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const err = body?.error;
    if (err) throw new ApiError(res.status, err.code, err.message);
    // Erreurs de validation FastAPI : {"detail": [{loc, msg}]}
    const detail = Array.isArray(body?.detail) ? body.detail.map((d: { msg: string }) => d.msg).join(" ; ") : null;
    throw new ApiError(res.status, "invalid", detail ?? `Erreur ${res.status}`);
  }
  return body as T;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/health"),
  samples: () => request<Sample[]>("/samples"),
  loadSample: (id: string) => request<AudioMeta>(`/samples/${encodeURIComponent(id)}`, { method: "POST" }),
  upload: (blob: Blob, filename: string, source: "upload" | "microphone") => {
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("source", source);
    return request<AudioMeta>("/audio", { method: "POST", body: form });
  },
  meta: (id: string) => request<AudioMeta>(`/audio/${id}`),
  fileUrl: (id: string) => `/api/audio/${id}/file`,
  analysis: (id: string) => request<Analysis>(`/audio/${id}/analysis`),
  lpc: (id: string, t: number, alpha: number, order: number, signal?: AbortSignal) =>
    request<LpcView>(`/audio/${id}/lpc?t=${t.toFixed(3)}&alpha=${alpha}&order=${order}`, { signal }),
  anonymize: (id: string, alpha: number | null, order: number, seed?: number) =>
    request<AudioMeta>(`/audio/${id}/anonymize`, json("POST", { method: "mcadams", alpha, order, seed })),
  identify: (id: string) => request<Identification>(`/audio/${id}/identify`, { method: "POST" }),
  compare: (original_id: string, transformed_id: string, reference: string | null, language: string | null) =>
    request<Comparison>("/compare", json("POST", { original_id, transformed_id, reference, language })),
  speakers: () => request<Speaker[]>("/speakers"),
  createSpeaker: (name: string, consent: boolean) => request<Speaker>("/speakers", json("POST", { name, consent })),
  enroll: (speakerId: string, audioId: string) =>
    request<Speaker>(`/speakers/${speakerId}/samples`, json("POST", { audio_id: audioId })),
  deleteSpeaker: (id: string) => request<void>(`/speakers/${id}`, { method: "DELETE" }),
};

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof DOMException && e.name === "AbortError") return "";
  return e instanceof Error ? e.message : String(e);
}
