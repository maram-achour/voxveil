"""Configuration, modifiable par variables d'environnement (préfixe VOXVEIL_)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"VOXVEIL_{name}", default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(BACKEND_DIR / "runtime"))))
    samples_dir: Path = field(default_factory=lambda: Path(
        _env("SAMPLES_DIR", str(BACKEND_DIR.parent / "data" / "samples" / "synthetic"))))
    model_cache: Path = field(default_factory=lambda: Path(_env("MODEL_CACHE", str(BACKEND_DIR / "model_cache"))))
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))
    # Langue forcée pour Whisper ("fr", "en", ...) ; vide = détection automatique.
    whisper_language: str | None = field(default_factory=lambda: _env("WHISPER_LANGUAGE", "") or None)
    # Seuil de similarité cosinus ECAPA ; 0,25 est la valeur par défaut de SpeechBrain.
    # À recalibrer sur nos propres voix (voir README, étape 4).
    speaker_threshold: float = field(default_factory=lambda: float(_env("SPEAKER_THRESHOLD", "0.25")))
    max_upload_mb: float = 25.0
    max_duration_s: float = 120.0
    min_enroll_speech_s: float = 3.0
    # Fichiers audio de travail supprimés après ce délai (confidentialité).
    retention_minutes: int = field(default_factory=lambda: int(_env("RETENTION_MINUTES", "60")))
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")


settings = Settings()
