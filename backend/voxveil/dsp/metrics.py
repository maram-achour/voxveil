"""Mesures objectives sur les signaux."""

from __future__ import annotations

import numpy as np


def rms_db(x: np.ndarray) -> float:
    """Niveau efficace en dB relatif à la pleine échelle (dBFS)."""
    return float(10 * np.log10(np.mean(np.asarray(x) ** 2) + 1e-12))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Rapport signal/erreur en dB entre une référence et son estimation (même longueur)."""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.shape != estimate.shape:
        raise ValueError("Les deux signaux doivent avoir la même longueur.")
    noise = np.sum((reference - estimate) ** 2)
    return float(10 * np.log10(np.sum(reference ** 2) / max(noise, 1e-20)))
