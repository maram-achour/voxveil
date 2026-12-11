"""Vérification du locuteur : ECAPA-TDNN préentraîné (SpeechBrain, VoxCeleb).

Rôle dans VoxVeil : l'« attaquant ». Il transforme 16 kHz de parole en un vecteur
de 192 dimensions (empreinte vocale). Deux enregistrements d'une même personne
donnent des vecteurs proches (similarité cosinus élevée).

Limites : entraîné sur VoxCeleb (célébrités, majoritairement anglophones, audio
de YouTube) ; le seuil de décision doit être recalibré sur nos enregistrements.
Licence : Apache 2.0 (code et modèle).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


class SpeakerEncoder(Protocol):
    def embed(self, x: np.ndarray) -> np.ndarray:
        """Signal mono 16 kHz -> empreinte normalisée (norme 1)."""
        ...


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class EcapaSpeakerEncoder:
    def __init__(self, cache_dir: Path, device: str = "cpu"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self._torch = torch
        # LocalStrategy.COPY : copie au lieu de liens symboliques, qui exigent
        # des droits administrateur sous Windows.
        self._model = EncoderClassifier.from_hparams(
            source=ECAPA_SOURCE,
            savedir=str(Path(cache_dir) / "spkrec-ecapa-voxceleb"),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        self._model.eval()

    def embed(self, x: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        with self._torch.no_grad():
            e = self._model.encode_batch(wav).squeeze().cpu().numpy().astype(np.float64)
        n = np.linalg.norm(e)
        return e / n if n > 0 else e
