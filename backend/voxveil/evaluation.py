"""Métriques de vérification et d'identification du locuteur.

EER (Equal Error Rate) : taux d'erreur au seuil où le taux de fausses acceptations
(un imposteur accepté) égale le taux de faux rejets (la bonne personne rejetée).
  - EER ≈ 0 %  : l'attaquant distingue parfaitement les locuteurs (aucune protection) ;
  - EER ≈ 50 % : l'attaquant ne fait pas mieux que le hasard (protection maximale).
"""

from __future__ import annotations

import numpy as np


def compute_eer(target: np.ndarray, nontarget: np.ndarray) -> tuple[float, float]:
    """Retourne (EER, seuil). target : scores des essais « même personne », nontarget : « personnes différentes »."""
    target = np.asarray(target, dtype=np.float64)
    nontarget = np.asarray(nontarget, dtype=np.float64)
    if target.size == 0 or nontarget.size == 0:
        raise ValueError("Il faut au moins un essai cible et un essai non-cible.")
    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones_like(target), np.zeros_like(nontarget)])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    s = scores[order]
    # Seuil placé juste au-dessus du i-ème score trié : les i premiers sont rejetés.
    frr = np.concatenate([[0.0], np.cumsum(labels) / target.size])
    far = np.concatenate([[1.0], 1.0 - np.cumsum(1 - labels) / nontarget.size])
    idx = int(np.argmin(np.abs(frr - far)))
    # Interpolation linéaire entre les deux points qui encadrent le croisement.
    if idx > 0 and (frr[idx] - far[idx]) * (frr[idx - 1] - far[idx - 1]) < 0:
        d0 = frr[idx - 1] - far[idx - 1]
        d1 = frr[idx] - far[idx]
        w = d0 / (d0 - d1)
        eer = frr[idx - 1] + w * (frr[idx] - frr[idx - 1])
    else:
        eer = (frr[idx] + far[idx]) / 2
    threshold = s[idx - 1] if idx > 0 else s[0]
    return float(eer), float(threshold)


def identification_accuracy(score_matrix: np.ndarray, true_index: np.ndarray) -> float:
    """Proportion d'essais où le bon locuteur obtient le meilleur score (identification fermée, rang 1)."""
    return float(np.mean(np.argmax(score_matrix, axis=1) == np.asarray(true_index)))


def far_frr_at(target: np.ndarray, nontarget: np.ndarray, threshold: float) -> tuple[float, float]:
    """Taux de fausses acceptations et de faux rejets à un seuil fixé (ex. le seuil de l'application)."""
    return float(np.mean(np.asarray(nontarget) >= threshold)), float(np.mean(np.asarray(target) < threshold))
