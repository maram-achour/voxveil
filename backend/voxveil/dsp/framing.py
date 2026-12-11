"""Découpage en trames et reconstruction par recouvrement-addition (OLA).

Choix : fenêtre racine de Hann périodique en analyse ET en synthèse.
Le produit des deux vaut une fenêtre de Hann, dont les copies décalées de
la moitié de sa longueur somment exactement à 1 : sans traitement entre
l'analyse et la synthèse, la reconstruction est parfaite.
"""

from __future__ import annotations

import numpy as np


def sqrt_hann(n: int) -> np.ndarray:
    """Racine d'une fenêtre de Hann périodique de longueur n."""
    k = np.arange(n)
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * k / n))


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> tuple[np.ndarray, int]:
    """Découpe x en trames (non fenêtrées) de longueur frame_len, décalées de hop.

    Le signal est complété par des zéros de (frame_len - hop) échantillons au
    début et à la fin, pour que chaque échantillon d'origine soit couvert par
    le même nombre de trames. Retourne (trames, padding_début).
    """
    if hop <= 0 or frame_len <= 0 or hop > frame_len:
        raise ValueError("Il faut 0 < hop <= frame_len.")
    pad = frame_len - hop
    n_frames = int(np.ceil((len(x) + pad) / hop))
    total = (n_frames - 1) * hop + frame_len
    padded = np.zeros(total)
    padded[pad:pad + len(x)] = x
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return padded[idx], pad


def overlap_add(frames: np.ndarray, hop: int, pad: int, length: int,
                window: np.ndarray | None = None) -> np.ndarray:
    """Recolle des trames déjà fenêtrées en synthèse.

    Si `window` (fenêtre d'analyse x synthèse) est fourni, on divise par la
    somme des fenêtres décalées : cela corrige les bords du signal, où moins
    de trames se recouvrent.
    """
    n_frames, frame_len = frames.shape
    total = (n_frames - 1) * hop + frame_len
    y = np.zeros(total)
    for i in range(n_frames):
        y[i * hop:i * hop + frame_len] += frames[i]
    if window is not None:
        wsum = np.zeros(total)
        for i in range(n_frames):
            wsum[i * hop:i * hop + frame_len] += window
        y = y / np.maximum(wsum, 1e-3)
    return y[pad:pad + length]
