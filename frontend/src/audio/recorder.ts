// Enregistrement micro en PCM brut via AudioWorklet, puis encodage WAV 16 bits mono.
// On évite MediaRecorder (WebM/Opus) : un codec avec pertes modifierait le signal analysé.
// Le traitement automatique du navigateur (annulation d'écho, réduction de bruit, gain
// automatique) est désactivé pour obtenir la voix telle que captée.

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("voxveil-capture", Capture);
`;

export interface Recording {
  blob: Blob;
  duration: number;
  sampleRate: number;
}

export class MicRecorder {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private chunks: Float32Array[] = [];
  private length = 0;

  constructor(private onLevel: (rms: number, seconds: number) => void, private maxSeconds = 60,
              private onLimit?: () => void) {}

  async start(): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Ce navigateur ne permet pas l'accès au micro (contexte non sécurisé ?).");
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) {
      const name = (e as DOMException).name;
      if (name === "NotAllowedError") throw new Error("Accès au micro refusé. Autorisez-le dans la barre d'adresse du navigateur.");
      if (name === "NotFoundError") throw new Error("Aucun micro détecté sur cet ordinateur.");
      throw new Error(`Micro indisponible (${name}).`);
    }
    this.ctx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "voxveil-capture");
    this.chunks = [];
    this.length = 0;
    this.node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
      const c = ev.data;
      this.chunks.push(c);
      this.length += c.length;
      let s = 0;
      for (let i = 0; i < c.length; i++) s += c[i] * c[i];
      const seconds = this.length / (this.ctx?.sampleRate ?? 48000);
      this.onLevel(Math.sqrt(s / c.length), seconds);
      if (seconds >= this.maxSeconds) this.onLimit?.();
    };
    src.connect(this.node);
  }

  async stop(): Promise<Recording> {
    const sr = this.ctx?.sampleRate ?? 48000;
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    await this.ctx?.close();
    const pcm = new Float32Array(this.length);
    let off = 0;
    for (const c of this.chunks) {
      pcm.set(c, off);
      off += c.length;
    }
    this.chunks = [];
    return { blob: encodeWav(pcm, sr), duration: pcm.length / sr, sampleRate: sr };
  }

  cancel(): void {
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.chunks = [];
  }
}

export function encodeWav(pcm: Float32Array, sampleRate: number): Blob {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, 36 + pcm.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); // PCM
  v.setUint16(22, 1, true); // mono
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
