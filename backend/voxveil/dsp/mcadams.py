"""Anonymisation par coefficient de McAdams (Patino et al., Interspeech 2021).

Pour chaque trame :
  1. analyse LPC -> filtre A(z), résidu e[n] = A(z) s[n] ;
  2. pôles de 1/A(z) : chaque pôle complexe z = r e^{jθ} devient r e^{jθ^α},
     son conjugué suit ; les pôles réels sont inchangés ;
  3. synthèse : s'[n] = e[n] filtré par 1/A'(z).

Le module r de chaque pôle est conservé : le filtre modifié reste stable.
Avec α < 1, les angles inférieurs à 1 rad (≈ 2,5 kHz à 16 kHz) augmentent et
les angles supérieurs diminuent : les formants sont resserrés autour de 2,5 kHz.
L'excitation (donc la hauteur F0 et le contenu temporel) n'est pas modifiée.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from .framing import frame_signal, overlap_add, sqrt_hann
from .lpc import lpc

ALPHA_RANGE = (0.5, 0.9)  # tirage aléatoire du VoicePrivacy Challenge


@dataclass
class McAdamsResult:
    signal: np.ndarray
    sr: int
    alpha: float
    order: int
    n_frames: int
    processing_s: float

    @property
    def real_time_factor(self) -> float:
        """Temps de calcul / durée du signal (< 1 : plus rapide que le temps réel)."""
        return self.processing_s / (len(self.signal) / self.sr)


def mcadams_poles(a: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applique θ -> θ^α aux pôles complexes de 1/A(z).

    Retourne (a_nouveau, pôles_origine, pôles_nouveaux).
    """
    if np.allclose(a[1:], 0.0):
        p = np.zeros(0, dtype=complex)
        return a.copy(), p, p
    poles = np.roots(a)
    is_real = np.abs(np.imag(poles)) < 1e-10
    real_poles = np.real(poles[is_real])
    upper = poles[~is_real & (np.imag(poles) > 0)]
    theta = np.clip(np.angle(upper) ** alpha, 0.0, np.pi)
    new_upper = np.abs(upper) * np.exp(1j * theta)
    new_poles = np.concatenate([real_poles, new_upper, np.conj(new_upper)])
    a_new = np.real(np.poly(new_poles))
    return a_new, poles, new_poles


def draw_alpha(rng: np.random.Generator | None = None) -> float:
    """α aléatoire uniforme dans ALPHA_RANGE (une valeur par enregistrement)."""
    rng = rng or np.random.default_rng()
    return float(rng.uniform(*ALPHA_RANGE))


def anonymize_mcadams(x: np.ndarray, sr: int, alpha: float | None = 0.8, order: int = 20,
                      frame_ms: float = 20.0, hop_ms: float = 10.0, match_gain: bool = True,
                      seed: int | None = None) -> McAdamsResult:
    """Anonymise un signal mono. alpha=None tire α au hasard (reproductible avec seed)."""
    if alpha is None:
        alpha = draw_alpha(np.random.default_rng(seed))
    if not 0.0 < alpha <= 1.5:
        raise ValueError("α doit être dans ]0 ; 1,5].")
    t0 = time.perf_counter()
    frame_len = int(round(frame_ms * 1e-3 * sr))
    hop = int(round(hop_ms * 1e-3 * sr))
    w = sqrt_hann(frame_len)
    hann = w * w

    frames, pad = frame_signal(np.asarray(x, dtype=np.float64), frame_len, hop)
    out = np.empty_like(frames)
    for i, frame in enumerate(frames):
        fw = frame * w
        # Les coefficients sont estimés sur la trame fenêtrée par Hann (meilleure estimation
        # spectrale) ; le filtrage inverse puis direct reste exact à α = 1.
        a, _ = lpc(frame * hann, order)
        residual = lfilter(a, [1.0], fw)
        a_new = a if alpha == 1.0 else mcadams_poles(a, alpha)[0]
        y = lfilter([1.0], a_new, residual)
        if match_gain and alpha != 1.0:
            e_in, e_out = np.dot(fw, fw), np.dot(y, y)
            if e_out > 1e-20:
                y *= np.sqrt(e_in / e_out)
        out[i] = y * w

    y = overlap_add(out, hop, pad, len(x), window=hann)
    peak = np.max(np.abs(y))
    if peak > 0.99:  # protection contre l'écrêtage
        y *= 0.99 / peak
    return McAdamsResult(y, sr, float(alpha), order, len(frames), time.perf_counter() - t0)
