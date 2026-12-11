"""Transcription : Whisper via faster-whisper (CTranslate2, quantification int8 sur CPU).

Rôle dans VoxVeil : mesurer l'intelligibilité. On compare la transcription de la
voix originale et de la voix transformée (WER si le texte de référence est connu).

Limites : Whisper peut « halluciner » du texte sur du silence ou du bruit ;
le VAD est appliqué avant pour l'éviter. Licence : MIT (code et poids).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class TranscriptResult:
    text: str
    language: str
    segments: list[dict] = field(default_factory=list)  # {"start", "end", "text"}
    processing_s: float = 0.0


class Transcriber(Protocol):
    def transcribe(self, x: np.ndarray, language: str | None = None) -> TranscriptResult:
        ...


class WhisperTranscriber:
    def __init__(self, model_size: str, cache_dir: Path, default_language: str | None = None,
                 compute_type: str = "int8", cpu_threads: int = 0):
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.default_language = default_language
        self._model = WhisperModel(model_size, device="cpu", compute_type=compute_type,
                                   download_root=str(Path(cache_dir) / "whisper"),
                                   cpu_threads=cpu_threads)

    def transcribe(self, x: np.ndarray, language: str | None = None) -> TranscriptResult:
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            np.ascontiguousarray(x, dtype=np.float32),
            language=language or self.default_language,
            beam_size=5,
            condition_on_previous_text=False,  # limite les répétitions en boucle
        )
        segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
        text = " ".join(s["text"] for s in segs).strip()
        return TranscriptResult(text, info.language, segs, time.perf_counter() - t0)
