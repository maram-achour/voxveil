"""Lecture, écriture et rééchantillonnage des signaux audio.

Tout le reste du traitement travaille sur des signaux mono en float64,
à la fréquence d'échantillonnage de travail (16 kHz par défaut).
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16_000
MIN_DURATION_S = 0.1


class AudioError(ValueError):
    """Signal inexploitable : fichier illisible, vide, trop court ou corrompu."""


def to_mono(x: np.ndarray) -> np.ndarray:
    """Moyenne des canaux. Accepte (n,) ou (n, canaux)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x
    if x.ndim == 2:
        return x.mean(axis=1)
    raise AudioError(f"Forme de signal inattendue : {x.shape}")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Rééchantillonnage polyphase L/M.

    resample_poly applique un filtre passe-bas FIR (fenêtre de Kaiser) avant la
    décimation : les composantes au-dessus de la nouvelle fréquence de Nyquist
    sont atténuées au lieu de se replier dans la bande utile.
    """
    if sr_in <= 0 or sr_out <= 0:
        raise AudioError("Les fréquences d'échantillonnage doivent être positives.")
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float64)
    g = gcd(sr_in, sr_out)
    return resample_poly(np.asarray(x, dtype=np.float64), sr_out // g, sr_in // g)


def validate(x: np.ndarray, sr: int) -> None:
    """Vérifie qu'un signal mono est exploitable, sinon lève AudioError."""
    if x.size == 0:
        raise AudioError("Le signal est vide.")
    if not np.all(np.isfinite(x)):
        raise AudioError("Le signal contient des valeurs non finies (NaN ou infini).")
    if x.size < MIN_DURATION_S * sr:
        raise AudioError(
            f"Signal trop court : {x.size / sr * 1000:.0f} ms (minimum {MIN_DURATION_S * 1000:.0f} ms)."
        )
    if np.max(np.abs(x)) < 1e-6:
        raise AudioError("Le signal est silencieux (amplitude nulle).")


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Charge un fichier (WAV, FLAC, OGG, MP3), le passe en mono et le rééchantillonne."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"Fichier introuvable : {path}")
    try:
        data, sr = sf.read(str(path), dtype="float64", always_2d=False)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioError(f"Format illisible ou fichier corrompu : {path.name} ({exc})") from exc
    x = resample(to_mono(data), int(sr), target_sr)
    validate(x, target_sr)
    return x, target_sr


def save_audio(path: str | Path, x: np.ndarray, sr: int) -> Path:
    """Écrit un WAV PCM 16 bits. Le signal est écrêté à [-1, 1] pour éviter tout débordement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0), sr, subtype="PCM_16")
    return path


def peak_normalize(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Met le maximum absolu du signal à `peak` (sans effet sur un signal nul)."""
    m = np.max(np.abs(x)) if x.size else 0.0
    return x if m == 0 else x * (peak / m)
