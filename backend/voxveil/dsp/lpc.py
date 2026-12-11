"""Prédiction linéaire (LPC) : modèle source-filtre de la parole.

Une trame s[n] est modélisée comme la sortie d'un filtre tout-pôle 1/A(z)
excité par un résidu e[n] :

    A(z) = 1 + a1 z^-1 + ... + ap z^-p,   e[n] = s[n] + sum_k a_k s[n-k]

Les coefficients sont obtenus par la méthode d'autocorrélation, résolue par
l'algorithme de Levinson-Durbin, implémenté ici.
"""

from __future__ import annotations

import numpy as np


def autocorrelation(frame: np.ndarray, order: int) -> np.ndarray:
    """Autocorrélation biaisée r[0..order] d'une trame (déjà fenêtrée)."""
    n = len(frame)
    if order >= n:
        raise ValueError("L'ordre LPC doit être inférieur à la longueur de la trame.")
    return np.array([np.dot(frame[:n - k], frame[k:]) for k in range(order + 1)])


def levinson_durbin(r: np.ndarray, order: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Résout les équations de Yule-Walker de manière récursive.

    Retourne (a, erreur_de_prédiction, coefficients_de_réflexion), avec a[0] = 1.
    Si r[0] est nul (trame silencieuse), retourne le filtre identité.
    Les |k_i| < 1 garantissent que 1/A(z) est stable.
    """
    a = np.zeros(order + 1)
    a[0] = 1.0
    k = np.zeros(order)
    err = float(r[0])
    if err <= 1e-12:
        return a, 0.0, k
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        ki = -acc / err
        k[i - 1] = ki
        a_prev = a.copy()
        a[1:i] = a_prev[1:i] + ki * a_prev[i - 1:0:-1]
        a[i] = ki
        err *= (1.0 - ki * ki)
        if err <= 1e-12:
            break
    return a, err, k


def lpc(frame: np.ndarray, order: int, lag_window_bw: float = 0.0,
        sr: int = 16_000) -> tuple[np.ndarray, float]:
    """Coefficients LPC d'une trame fenêtrée, et gain sqrt(erreur).

    Un léger « bruit blanc » (r[0] multiplié par 1 + 1e-9) évite les systèmes
    mal conditionnés. lag_window_bw > 0 applique une fenêtre de retard gaussienne
    (élargissement de bande en Hz), utile sur des voix très aiguës.
    """
    r = autocorrelation(frame, order)
    r[0] *= 1.0 + 1e-9
    if lag_window_bw > 0:
        lags = np.arange(order + 1)
        r = r * np.exp(-0.5 * (2 * np.pi * lag_window_bw * lags / sr) ** 2)
    a, err, _ = levinson_durbin(r, order)
    return a, float(np.sqrt(max(err, 0.0)))


def lpc_envelope(a: np.ndarray, gain: float, n_fft: int = 512) -> np.ndarray:
    """Enveloppe spectrale |G / A(e^jw)| en dB sur n_fft//2 + 1 points."""
    A = np.fft.rfft(a, n_fft)
    return 20 * np.log10(np.maximum(gain, 1e-12) / np.maximum(np.abs(A), 1e-12))


def estimate_formants(a: np.ndarray, sr: int, max_bandwidth: float = 400.0,
                      min_freq: float = 90.0) -> list[tuple[float, float]]:
    """Formants (fréquence, largeur de bande) en Hz à partir des pôles de 1/A(z).

    Pôle z = r e^{jθ} : fréquence f = θ sr / 2π, bande B = -ln(r) sr / π.
    On ne garde que les pôles étroits (B < max_bandwidth), triés par fréquence.
    """
    poles = np.roots(a)
    poles = poles[np.imag(poles) > 0]
    freqs = np.angle(poles) * sr / (2 * np.pi)
    bws = -np.log(np.abs(poles)) * sr / np.pi
    keep = (bws < max_bandwidth) & (freqs > min_freq)
    order = np.argsort(freqs[keep])
    return [(float(f), float(b)) for f, b in zip(freqs[keep][order], bws[keep][order])]
