"""Signaux de référence synthétiques dont les paramètres sont connus exactement."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

SR = 16_000
# Voyelle /a/ (valeurs typiques d'une voix d'homme) : (fréquence, largeur de bande) en Hz.
VOWEL_A = [(700.0, 80.0), (1220.0, 90.0), (2600.0, 120.0)]


def resonator(freq: float, bw: float, sr: int = SR) -> np.ndarray:
    """Dénominateur d'un résonateur du 2e ordre : pôles r e^{±jθ}."""
    r = np.exp(-np.pi * bw / sr)
    theta = 2 * np.pi * freq / sr
    return np.array([1.0, -2 * r * np.cos(theta), r * r])


def synthetic_vowel(duration: float = 1.0, f0: float = 100.0, formants=VOWEL_A,
                    sr: int = SR, peak: float = 0.5) -> np.ndarray:
    """Train d'impulsions à f0 filtré par une cascade de résonateurs (modèle source-filtre)."""
    n = int(duration * sr)
    excitation = np.zeros(n)
    excitation[::int(round(sr / f0))] = 1.0
    y = excitation
    for f, b in formants:
        y = lfilter([1.0], resonator(f, b, sr), y)
    return peak * y / np.max(np.abs(y))


def white_noise(duration: float, amplitude: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    return amplitude * np.random.default_rng(seed).standard_normal(int(duration * sr))


def sine(freq: float, duration: float, sr: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return amplitude * np.sin(2 * np.pi * freq * t)
