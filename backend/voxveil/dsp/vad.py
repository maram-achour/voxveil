"""Détection d'activité vocale par énergie court terme et taux de passage par zéro.

- Énergie (dB) : les trames voisées sont nettement plus énergiques que le bruit.
- Taux de passage par zéro (ZCR) : élevé pour les fricatives (s, f, ch), qui sont
  peu énergiques mais restent de la parole.
Le seuil est adaptatif : plancher de bruit (10e percentile de l'énergie) + marge.
Un lissage temporel supprime les détections isolées et comble les courtes pauses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .framing import frame_signal


@dataclass
class VadResult:
    frame_mask: np.ndarray            # booléen, une valeur par trame
    hop_s: float
    energy_db: np.ndarray
    zcr: np.ndarray
    threshold_db: float
    segments: list[tuple[float, float]] = field(default_factory=list)  # (début, fin) en s

    @property
    def speech_ratio(self) -> float:
        return float(self.frame_mask.mean()) if self.frame_mask.size else 0.0

    def sample_mask(self, n_samples: int, sr: int) -> np.ndarray:
        """Masque par échantillon, construit à partir des segments."""
        m = np.zeros(n_samples, dtype=bool)
        for s, e in self.segments:
            m[int(s * sr):int(e * sr)] = True
        return m


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Plages [début, fin[ des valeurs True consécutives."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def energy_zcr_vad(x: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0,
                   margin_db: float = 12.0, abs_floor_db: float = -55.0, zcr_fricative: float = 0.25,
                   min_speech_ms: float = 100.0, max_gap_ms: float = 200.0) -> VadResult:
    frame_len = int(frame_ms * 1e-3 * sr)
    hop = int(hop_ms * 1e-3 * sr)
    frames, pad = frame_signal(np.asarray(x, dtype=np.float64), frame_len, hop)
    frames = frames * np.hanning(frame_len)

    energy_db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    noise_floor = np.percentile(energy_db, 10)
    threshold = max(noise_floor + margin_db, abs_floor_db)
    voiced = energy_db > threshold
    fricative = (energy_db > max(noise_floor + margin_db / 2, abs_floor_db)) & (zcr > zcr_fricative)
    mask = voiced | fricative

    # Comble les pauses courtes, puis supprime les segments trop brefs.
    max_gap = int(max_gap_ms / hop_ms)
    for s, e in _runs(~mask):
        if s > 0 and e < len(mask) and e - s <= max_gap:
            mask[s:e] = True
    min_len = int(min_speech_ms / hop_ms)
    for s, e in _runs(mask):
        if e - s < min_len:
            mask[s:e] = False

    hop_s = hop / sr
    offset = pad / sr  # les trames commencent avant le premier échantillon
    duration = len(x) / sr
    segments = [(max(0.0, s * hop_s - offset + frame_len / (2 * sr)),
                 min(duration, e * hop_s - offset + frame_len / (2 * sr))) for s, e in _runs(mask)]
    return VadResult(mask, hop_s, energy_db, zcr, float(threshold), segments)
