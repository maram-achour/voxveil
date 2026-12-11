"""Orchestration : relie le traitement du signal (dsp), les modèles de mesure et le stockage.

Les modèles sont injectés par des « fabriques » : l'application réelle charge
ECAPA et Whisper (paresseusement, au premier usage), les tests injectent des
modèles factices rapides.
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Settings
from ..dsp import AudioError, anonymize_mcadams, energy_zcr_vad, load_audio
from ..dsp.analysis import lpc_frame_view, spectrogram_db, waveform_peaks
from ..dsp.io import TARGET_SR, validate
from ..models import SpeakerEncoder, Transcriber, cosine_similarity
from ..textmetrics import word_error_rate
from .errors import InvalidAudio, ModelUnavailable, NotEnoughSpeech, NotFound, ServiceError
from .storage import AudioStore, SpeakerStore

MIN_IDENTIFY_SPEECH_S = 1.0


def default_encoder_factory(settings: Settings) -> SpeakerEncoder:
    from ..models.speaker import EcapaSpeakerEncoder
    return EcapaSpeakerEncoder(settings.model_cache)


def default_transcriber_factory(settings: Settings) -> Transcriber:
    from ..models.asr import WhisperTranscriber
    return WhisperTranscriber(settings.whisper_model, settings.model_cache, settings.whisper_language)


class _Lazy:
    """Charge un modèle une seule fois, de façon sûre entre threads, et mémorise l'échec éventuel."""

    def __init__(self, name: str, factory: Callable[[], object]):
        self.name, self._factory = name, factory
        self._obj, self._error, self.load_s = None, None, None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        return "ready" if self._obj is not None else ("error" if self._error else "not_loaded")

    def get(self):
        with self._lock:
            if self._obj is None:
                t0 = time.perf_counter()
                try:
                    self._obj = self._factory()
                    self._error = None
                except Exception as exc:  # modèle absent, pas de réseau, mémoire insuffisante...
                    self._error = f"{type(exc).__name__}: {exc}"
                    raise ModelUnavailable(f"Le modèle {self.name} n'a pas pu être chargé ({self._error}).") from exc
                self.load_s = round(time.perf_counter() - t0, 2)
            return self._obj

    def info(self) -> dict:
        return {"state": self.state, "load_s": self.load_s, "error": self._error}


class VoxVeilService:
    def __init__(self, settings: Settings,
                 encoder_factory: Callable[[Settings], SpeakerEncoder] = default_encoder_factory,
                 transcriber_factory: Callable[[Settings], Transcriber] = default_transcriber_factory):
        self.settings = settings
        self.audio = AudioStore(settings.data_dir / "audio", settings.retention_minutes)
        self.speakers = SpeakerStore(settings.data_dir / "voxveil.db")
        self._encoder = _Lazy("ECAPA", lambda: encoder_factory(settings))
        self._asr = _Lazy("Whisper", lambda: transcriber_factory(settings))
        self._embed_cache: dict[str, np.ndarray] = {}

    # ----------------------------------------------------------------- état
    def status(self) -> dict:
        return {"speaker_model": self._encoder.info(), "asr_model": self._asr.info(),
                "whisper_model": self.settings.whisper_model,
                "speaker_threshold": self.settings.speaker_threshold}

    def warm_up(self) -> None:
        self._encoder.get()
        self._asr.get()

    # ----------------------------------------------------------- import
    def ingest(self, data: bytes, filename: str, source: str = "upload") -> dict:
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if not data:
            raise InvalidAudio("Le fichier reçu est vide.")
        if len(data) > max_bytes:
            raise InvalidAudio(f"Fichier trop volumineux (maximum {self.settings.max_upload_mb:.0f} Mo).")
        x = self._decode(data, Path(filename or "audio").suffix.lower() or ".wav")
        duration = len(x) / TARGET_SR
        if duration > self.settings.max_duration_s:
            raise InvalidAudio(f"Audio trop long : {duration:.0f} s (maximum {self.settings.max_duration_s:.0f} s).")
        vad = energy_zcr_vad(x, TARGET_SR)
        meta = {"kind": "original", "filename": filename, "source": source,
                "speech_ratio": round(vad.speech_ratio, 3),
                "segments": [[round(s, 3), round(e, 3)] for s, e in vad.segments],
                "peak": round(float(np.max(np.abs(x))), 4)}
        warnings = []
        if not vad.segments:
            warnings.append("Aucune parole détectée : signal trop faible ou bruit seul.")
        if meta["peak"] >= 0.999:
            warnings.append("Le signal semble saturé (écrêtage) : les mesures peuvent être faussées.")
        meta["warnings"] = warnings
        audio_id = self.audio.put(x, TARGET_SR, meta)
        return self.audio.meta(audio_id)

    def _decode(self, data: bytes, suffix: str) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"input{suffix}"
            path.write_bytes(data)
            try:
                return load_audio(path)[0]
            except AudioError as exc:
                if "illisible" not in str(exc):
                    raise InvalidAudio(str(exc)) from exc
                # Formats que libsndfile ne lit pas (WebM, M4A, AAC...) : décodage par FFmpeg (PyAV).
                try:
                    from faster_whisper.audio import decode_audio
                    x = np.asarray(decode_audio(str(path), sampling_rate=TARGET_SR), dtype=np.float64)
                except Exception as exc2:
                    raise InvalidAudio("Format audio non reconnu ou fichier corrompu.") from exc2
                try:
                    validate(x, TARGET_SR)
                except AudioError as exc3:
                    raise InvalidAudio(str(exc3)) from exc3
                return x

    # ------------------------------------------------------------ exemples
    def list_samples(self) -> list[dict]:
        """Exemples de démonstration (voix de synthèse) décrits dans samples.json."""
        index = self.settings.samples_dir / "samples.json"
        if not index.is_file():
            return []
        items = json.loads(index.read_text(encoding="utf-8-sig"))
        return [{"id": s["id"], "voice": s["voice"], "text": s["text"], "synthetic": bool(s.get("synthetic", True))}
                for s in items if (self.settings.samples_dir / s["file"]).is_file()]

    def load_sample(self, sample_id: str) -> dict:
        sample = next((s for s in self.list_samples() if s["id"] == sample_id), None)
        if sample is None:
            raise NotFound("Exemple introuvable.")
        data = (self.settings.samples_dir / f"{sample_id}.wav").read_bytes()
        meta = self.ingest(data, f"{sample_id}.wav", source="sample")
        meta.update({"reference_text": sample["text"], "voice": sample["voice"], "synthetic": sample["synthetic"]})
        self.audio.update_meta(meta["id"], meta)
        return meta

    # ------------------------------------------------------- transformation
    def anonymize(self, audio_id: str, method: str = "mcadams", alpha: float | None = 0.8,
                  seed: int | None = None, order: int = 20) -> dict:
        if method != "mcadams":
            raise ServiceError(f"Méthode inconnue : {method}.")
        if not 8 <= order <= 40:
            raise ServiceError("L'ordre LPC doit être compris entre 8 et 40.")
        src = self.audio.meta(audio_id)
        x, sr = self.audio.load(audio_id)
        try:
            r = anonymize_mcadams(x, sr, alpha=alpha, order=order, seed=seed)
        except ValueError as exc:
            raise ServiceError(str(exc)) from exc
        meta = {"kind": "anonymized", "parent": audio_id, "filename": src.get("filename"),
                "source": src.get("source"), "segments": src.get("segments", []),
                "speech_ratio": src.get("speech_ratio"), "warnings": [],
                "reference_text": src.get("reference_text"), "synthetic": src.get("synthetic"),
                "params": {"method": method, "alpha": round(r.alpha, 4), "order": order,
                           "random": alpha is None, "seed": seed},
                "processing_ms": round(r.processing_s * 1000, 1),
                "real_time_factor": round(r.real_time_factor, 4)}
        return self.audio.meta(self.audio.put(r.signal, sr, meta))

    # ---------------------------------------------------------- analyses
    def analysis(self, audio_id: str) -> dict:
        meta = self.audio.meta(audio_id)
        x, sr = self.audio.load(audio_id)
        spec = spectrogram_db(x, sr)
        spec["data"] = base64.b64encode(spec["data"].tobytes()).decode("ascii")
        return {"meta": meta, "waveform": waveform_peaks(x), "spectrogram": spec}

    def lpc_view(self, audio_id: str, t: float, alpha: float, order: int = 20) -> dict:
        if not 0 < alpha <= 1.5:
            raise ServiceError("α doit être dans ]0 ; 1,5].")
        x, sr = self.audio.load(audio_id)
        return lpc_frame_view(x, sr, t, alpha, order)

    def _speech(self, audio_id: str, min_s: float) -> tuple[np.ndarray, float]:
        """Ne garde que les segments de parole détectés par le VAD."""
        meta = self.audio.meta(audio_id)
        x, sr = self.audio.load(audio_id)
        parts = [x[int(s * sr):int(e * sr)] for s, e in meta.get("segments", [])]
        speech = np.concatenate(parts) if parts else np.zeros(0)
        dur = len(speech) / sr
        if dur < min_s:
            raise NotEnoughSpeech(f"Pas assez de parole : {dur:.1f} s détectée(s), {min_s:.0f} s nécessaire(s).")
        return speech, dur

    def embedding(self, audio_id: str, min_s: float = MIN_IDENTIFY_SPEECH_S) -> tuple[np.ndarray, float]:
        speech, dur = self._speech(audio_id, min_s)
        if audio_id not in self._embed_cache:
            self._embed_cache[audio_id] = self._encoder.get().embed(speech)
        return self._embed_cache[audio_id], dur

    def transcribe(self, audio_id: str, language: str | None = None, reference: str | None = None) -> dict:
        meta = self.audio.meta(audio_id)
        x, _ = self.audio.load(audio_id)
        if not meta.get("segments"):
            # Whisper invente parfois du texte sur du silence : on ne transcrit pas sans parole.
            return {"text": "", "language": language, "segments": [], "processing_s": 0.0,
                    "warning": "Aucune parole détectée."}
        r = self._asr.get().transcribe(x, language)
        out = {"text": r.text, "language": r.language, "segments": r.segments,
               "processing_s": round(r.processing_s, 2),
               "real_time_factor": round(r.processing_s / meta["duration_s"], 3)}
        if reference and reference.strip():
            out["wer"] = word_error_rate(reference, r.text)
        return out

    # ------------------------------------------------------ locuteurs
    def enroll(self, speaker_id: str, audio_id: str) -> dict:
        self.speakers.get(speaker_id)
        vec, dur = self.embedding(audio_id, self.settings.min_enroll_speech_s)
        return self.speakers.add_embedding(speaker_id, vec, dur)

    def identify(self, audio_id: str) -> dict:
        templates = self.speakers.templates()
        if not templates:
            raise ServiceError("Aucun locuteur enrôlé : enregistrez d'abord au moins une voix.")
        vec, dur = self.embedding(audio_id)
        scores = sorted(({"speaker_id": sid, "name": name, "score": round(cosine_similarity(vec, t), 4)}
                         for sid, (name, t) in templates.items()), key=lambda s: -s["score"])
        best = scores[0]
        thr = self.settings.speaker_threshold
        return {"scores": scores, "best": best, "threshold": thr, "accepted": best["score"] >= thr,
                "speech_s": round(dur, 2)}

    def compare(self, original_id: str, transformed_id: str, reference: str | None = None,
                language: str | None = None, with_transcription: bool = True) -> dict:
        """Mesures avant / après sur une paire (original, transformé)."""
        a, b = self.embedding(original_id)[0], self.embedding(transformed_id)[0]
        out: dict = {"original_vs_transformed": round(cosine_similarity(a, b), 4),
                     "threshold": self.settings.speaker_threshold}
        if self.speakers.templates():
            out["identity_before"] = self.identify(original_id)
            out["identity_after"] = self.identify(transformed_id)
        if with_transcription:
            t1 = self.transcribe(original_id, language, reference)
            t2 = self.transcribe(transformed_id, language or t1.get("language"), reference)
            out["transcript_before"], out["transcript_after"] = t1, t2
            if t1["text"]:
                out["transcript_consistency"] = word_error_rate(t1["text"], t2["text"])
        return out
