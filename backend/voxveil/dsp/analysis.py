"""Analyses destinées aux visualisations : forme d'onde, spectrogramme, trame LPC."""

from __future__ import annotations

import numpy as np

from .lpc import estimate_formants, lpc, lpc_envelope
from .mcadams import mcadams_poles

SPEC_FLOOR_DB = -100.0


def waveform_peaks(x: np.ndarray, buckets: int = 1200) -> dict:
    """Minimum et maximum par tranche : suffisant pour dessiner l'onde sans envoyer chaque échantillon."""
    buckets = max(1, min(buckets, len(x)))
    edges = np.linspace(0, len(x), buckets + 1).astype(int)
    mins = np.array([x[a:b].min() for a, b in zip(edges[:-1], edges[1:])])
    maxs = np.array([x[a:b].max() for a, b in zip(edges[:-1], edges[1:])])
    return {"min": np.round(mins, 4).tolist(), "max": np.round(maxs, 4).tolist()}


def spectrogram_db(x: np.ndarray, sr: int, n_fft: int = 512, hop: int = 160,
                   max_frames: int = 1500) -> dict:
    """Spectrogramme d'amplitude en dB (fenêtre de Hann, TFCT).

    Retourne une matrice (trames x fréquences) quantifiée sur 8 bits entre
    SPEC_FLOOR_DB et 0 dB, pour un transfert léger vers le navigateur.
    """
    win = np.hanning(n_fft)
    n = 1 + max(0, (len(x) - n_fft)) // hop
    step = max(1, int(np.ceil(n / max_frames)))  # sous-échantillonnage temporel des longs fichiers
    starts = np.arange(0, n, step) * hop
    pad = np.concatenate([x, np.zeros(n_fft)])
    frames = np.stack([pad[s:s + n_fft] * win for s in starts])
    mag = np.abs(np.fft.rfft(frames, axis=1)) / (np.sum(win) / 2)
    db = np.clip(20 * np.log10(mag + 1e-10), SPEC_FLOOR_DB, 0.0)
    q = np.round((db - SPEC_FLOOR_DB) / -SPEC_FLOOR_DB * 255).astype(np.uint8)
    return {
        "frames": int(q.shape[0]), "bins": int(q.shape[1]),
        "hop_s": hop * step / sr, "max_freq": sr / 2, "floor_db": SPEC_FLOOR_DB,
        "data": q,  # encodé en base64 par l'API
    }


def lpc_frame_view(x: np.ndarray, sr: int, t: float, alpha: float, order: int = 20,
                   frame_ms: float = 32.0, n_fft: int = 512) -> dict:
    """Analyse d'une trame à l'instant t : spectre, enveloppes LPC avant/après, pôles, formants."""
    n = int(frame_ms * 1e-3 * sr)
    center = int(np.clip(t * sr, n // 2, max(n // 2, len(x) - n // 2)))
    frame = x[center - n // 2:center - n // 2 + n]
    if len(frame) < n:
        frame = np.pad(frame, (0, n - len(frame)))
    fw = frame * np.hanning(n)
    a, g = lpc(fw, order)
    a_new, poles, new_poles = mcadams_poles(a, alpha)
    spec = 20 * np.log10(np.abs(np.fft.rfft(fw, n_fft)) + 1e-10)
    env = lpc_envelope(a, g, n_fft)
    env_new = lpc_envelope(a_new, g, n_fft)
    # Le spectre et les enveloppes sont recalés au même niveau maximal pour la superposition.
    offset = spec.max() - env.max()

    def pts(p):
        return [[round(float(z.real), 5), round(float(z.imag), 5)] for z in p]

    return {
        "t": center / sr, "order": order, "alpha": alpha,
        "freqs": np.round(np.arange(n_fft // 2 + 1) * sr / n_fft, 1).tolist(),
        "spectrum_db": np.round(spec, 2).tolist(),
        "envelope_db": np.round(env + offset, 2).tolist(),
        "envelope_new_db": np.round(env_new + offset, 2).tolist(),
        "poles": pts(poles), "poles_new": pts(new_poles),
        "formants": [round(f) for f, _ in estimate_formants(a, sr)[:4]],
        "formants_new": [round(f) for f, _ in estimate_formants(a_new, sr)[:4]],
        "silent": bool(np.max(np.abs(frame)) < 1e-4),
    }
