"""Adaptateurs vers les modèles préentraînés utilisés comme instruments de mesure.

Aucun de ces modèles n'est entraîné par nous. Ils sont chargés une seule fois
(paresseusement) et partagés par l'API et le banc d'évaluation.
"""

from .speaker import SpeakerEncoder, cosine_similarity
from .asr import Transcriber, TranscriptResult

__all__ = ["SpeakerEncoder", "cosine_similarity", "Transcriber", "TranscriptResult"]
