"""Taux d'erreur sur les mots (WER) avec normalisation du texte.

WER = (substitutions + suppressions + insertions) / nombre de mots de la référence,
calculé par distance d'édition (jiwer). Le texte est normalisé avant le calcul pour
ne pas compter la ponctuation ou la casse comme des erreurs.
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[’'\-]", " ", text)   # l'équipe -> l équipe, peut-être -> peut être
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def word_error_rate(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        raise ValueError("Le texte de référence est vide.")
    out = jiwer.process_words(ref, hyp if hyp else "")
    return {
        "wer": out.wer,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "reference_words": len(ref.split()),
    }
