"""Tests avec les vrais modèles (ECAPA + Whisper) sur les échantillons synthétiques Windows.

Prérequis : scripts/download_models.py puis scripts/make_tts_samples.ps1.
Lancement : python -m pytest -m models -v
Les seuils sont volontairement larges : ce sont des tests de bon fonctionnement,
pas l'évaluation scientifique (étape 4, sur LibriSpeech).
"""

import json
from pathlib import Path

import pytest

from voxveil.config import settings as real_settings
from voxveil.dsp import anonymize_mcadams, load_audio
from voxveil.models.speaker import cosine_similarity
from voxveil.textmetrics import word_error_rate

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples" / "synthetic"
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not (SAMPLES / "samples.json").is_file(), reason="échantillons absents"),
    pytest.mark.skipif(not (real_settings.model_cache / "spkrec-ecapa-voxceleb").is_dir(), reason="modèles absents"),
]


@pytest.fixture(scope="module")
def data():
    meta = {m["id"]: m for m in json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))}
    return {k: (load_audio(SAMPLES / m["file"])[0], m["text"]) for k, m in meta.items()}


@pytest.fixture(scope="module")
def encoder():
    from voxveil.models.speaker import EcapaSpeakerEncoder
    return EcapaSpeakerEncoder(real_settings.model_cache)


@pytest.fixture(scope="module")
def asr():
    from voxveil.models.asr import WhisperTranscriber
    return WhisperTranscriber(real_settings.whisper_model, real_settings.model_cache)


def test_ecapa_separates_voices(data, encoder):
    e = {k: encoder.embed(x) for k, (x, _) in data.items()}
    same = cosine_similarity(e["hortense_1"], e["hortense_2"])
    other = cosine_similarity(e["hortense_1"], e["zira_1"])
    assert same > 0.7 and other < 0.5


def test_mcadams_reduces_speaker_similarity(data, encoder):
    x, _ = data["hortense_2"]
    ref = encoder.embed(data["hortense_1"][0])
    before = cosine_similarity(ref, encoder.embed(x))
    after = cosine_similarity(ref, encoder.embed(anonymize_mcadams(x, 16000, alpha=0.8).signal))
    assert after < real_settings.speaker_threshold < before


def test_whisper_transcribes_original_and_anonymized(data, asr):
    x, text = data["hortense_2"]
    assert word_error_rate(text, asr.transcribe(x, "fr").text)["wer"] < 0.15
    y = anonymize_mcadams(x, 16000, alpha=0.8).signal
    assert word_error_rate(text, asr.transcribe(y, "fr").text)["wer"] < 0.25
