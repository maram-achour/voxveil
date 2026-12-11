import base64

import numpy as np

from voxveil.api.app import create_app
from voxveil.services.core import VoxVeilService
from fastapi.testclient import TestClient
from tests.conftest import VOICE_A, VOICE_B, FakeTranscriber, speech, wav_bytes
from tests.synthetic import white_noise


def error_code(r):
    return r.json()["error"]["code"]


# ------------------------------------------------------------------ état
def test_health_reports_models_not_loaded_yet(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok"
    assert r["speaker_model"]["state"] == "not_loaded" and r["asr_model"]["state"] == "not_loaded"


# ------------------------------------------------------------------ import
def test_upload_detects_speech(upload):
    meta = upload(speech(1.5))
    assert meta["kind"] == "original" and meta["sr"] == 16000
    assert abs(meta["duration_s"] - 2.1) < 0.01
    assert len(meta["segments"]) == 1 and meta["warnings"] == []


def test_upload_noise_only_warns(upload):
    meta = upload(white_noise(1.0, 0.01))
    assert meta["segments"] == [] and "Aucune parole" in meta["warnings"][0]


def test_upload_rejects_corrupted_file(client):
    r = client.post("/api/audio", files={"file": ("x.wav", b"pas de l'audio", "audio/wav")})
    assert r.status_code == 422 and error_code(r) == "audio_invalid"


def test_upload_rejects_empty_and_silent_files(client):
    r = client.post("/api/audio", files={"file": ("x.wav", b"", "audio/wav")})
    assert r.status_code == 422
    r = client.post("/api/audio", files={"file": ("x.wav", wav_bytes(np.zeros(16000)), "audio/wav")})
    assert r.status_code == 422 and "silencieux" in r.json()["error"]["message"]


def test_upload_rejects_too_long_audio(client, service):
    long = white_noise(service.settings.max_duration_s + 1, 0.1)
    r = client.post("/api/audio", files={"file": ("x.wav", wav_bytes(long), "audio/wav")})
    assert r.status_code == 422 and "trop long" in r.json()["error"]["message"]


def test_unknown_or_malformed_id_gives_404(client):
    assert client.get("/api/audio/" + "0" * 32).status_code == 404
    assert client.get("/api/audio/../../secret").status_code == 404


def test_audio_file_is_served_as_wav(client, upload):
    meta = upload(speech())
    r = client.get(f"/api/audio/{meta['id']}/file")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"


# ---------------------------------------------------------------- exemples
def test_samples_list_only_existing_files(client):
    assert [s["id"] for s in client.get("/api/samples").json()] == ["voix_a"]


def test_loading_a_sample_keeps_its_reference_text(client):
    meta = client.post("/api/samples/voix_a").json()
    assert meta["source"] == "sample" and meta["synthetic"] and meta["reference_text"] == "bonjour tout le monde"
    assert client.get(f"/api/audio/{meta['id']}").json()["reference_text"] == "bonjour tout le monde"
    anon = client.post(f"/api/audio/{meta['id']}/anonymize", json={}).json()
    assert anon["reference_text"] == "bonjour tout le monde"
    assert client.post("/api/samples/absent").status_code == 404


# ------------------------------------------------------------ transformation
def test_anonymize_creates_new_audio(client, upload):
    src = upload(speech())
    r = client.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": 0.7})
    assert r.status_code == 201
    out = r.json()
    assert out["kind"] == "anonymized" and out["parent"] == src["id"]
    assert out["params"]["alpha"] == 0.7 and out["duration_s"] == src["duration_s"]
    assert out["real_time_factor"] < 1


def test_anonymize_with_random_alpha_is_reproducible(client, upload):
    src = upload(speech())
    a = client.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": None, "seed": 3}).json()
    b = client.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": None, "seed": 3}).json()
    assert 0.5 <= a["params"]["alpha"] <= 0.9 and a["params"]["alpha"] == b["params"]["alpha"]


def test_anonymize_validates_parameters(client, upload):
    src = upload(speech())
    assert client.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": 0}).status_code == 422
    assert client.post(f"/api/audio/{src['id']}/anonymize", json={"order": 2}).status_code == 422
    r = client.post(f"/api/audio/{src['id']}/anonymize", json={"method": "inconnue"})
    assert r.status_code == 400


# ---------------------------------------------------------------- analyses
def test_analysis_returns_waveform_and_spectrogram(client, upload):
    meta = upload(speech())
    r = client.get(f"/api/audio/{meta['id']}/analysis").json()
    spec = r["spectrogram"]
    assert len(base64.b64decode(spec["data"])) == spec["frames"] * spec["bins"]
    assert spec["bins"] == 257 and spec["max_freq"] == 8000
    assert len(r["waveform"]["min"]) == len(r["waveform"]["max"]) > 100


def test_lpc_view_moves_poles_without_changing_magnitudes(client, upload):
    meta = upload(speech())
    r = client.get(f"/api/audio/{meta['id']}/lpc", params={"t": 1.0, "alpha": 0.8}).json()
    mags = sorted(np.hypot(*p) for p in r["poles"])
    mags_new = sorted(np.hypot(*p) for p in r["poles_new"])
    assert len(r["poles"]) == 20 and np.allclose(mags, mags_new, atol=1e-4)
    assert r["formants"][0] < r["formants_new"][0]  # F1 monte avec α < 1
    assert len(r["spectrum_db"]) == len(r["envelope_db"]) == 257


# ---------------------------------------------------------------- transcription
def test_transcribe_with_reference_computes_wer(client, upload):
    meta = upload(speech())
    r = client.post(f"/api/audio/{meta['id']}/transcribe", json={"reference": "Bonjour à tout le monde !"}).json()
    assert r["text"] == FakeTranscriber.text
    assert r["wer"]["deletions"] == 1 and abs(r["wer"]["wer"] - 0.2) < 1e-9


def test_transcribe_skips_audio_without_speech(client, upload):
    meta = upload(white_noise(1.0, 0.01))
    r = client.post(f"/api/audio/{meta['id']}/transcribe", json={}).json()
    assert r["text"] == "" and "Aucune parole" in r["warning"]


# ---------------------------------------------------------------- locuteurs
def test_speaker_requires_consent(client):
    r = client.post("/api/speakers", json={"name": "Alice", "consent": False})
    assert r.status_code == 400 and "consentement" in r.json()["error"]["message"]


def test_enroll_identify_and_delete(client, upload):
    alice = client.post("/api/speakers", json={"name": "Alice", "consent": True}).json()
    bob = client.post("/api/speakers", json={"name": "Bob", "consent": True}).json()
    for spk, voice in ((alice, VOICE_A), (bob, VOICE_B)):
        audio = upload(speech(4.0, voice))
        r = client.post(f"/api/speakers/{spk['id']}/samples", json={"audio_id": audio["id"]})
        assert r.status_code == 201 and r.json()["samples"] == 1

    test = upload(speech(2.0, VOICE_A, seed=5))
    r = client.post(f"/api/audio/{test['id']}/identify").json()
    assert r["best"]["name"] == "Alice" and r["accepted"]
    assert [s["name"] for s in r["scores"]] == ["Alice", "Bob"]

    assert client.delete(f"/api/speakers/{alice['id']}").status_code == 204
    assert [s["name"] for s in client.get("/api/speakers").json()] == ["Bob"]


def test_enroll_needs_enough_speech(client, upload):
    spk = client.post("/api/speakers", json={"name": "Alice", "consent": True}).json()
    short = upload(speech(1.0))
    r = client.post(f"/api/speakers/{spk['id']}/samples", json={"audio_id": short["id"]})
    assert r.status_code == 422 and error_code(r) == "not_enough_speech"


def test_identify_without_enrolled_speaker_is_an_error(client, upload):
    meta = upload(speech())
    r = client.post(f"/api/audio/{meta['id']}/identify")
    assert r.status_code == 400 and "Aucun locuteur" in r.json()["error"]["message"]


def test_compare_before_and_after(client, upload):
    spk = client.post("/api/speakers", json={"name": "Alice", "consent": True}).json()
    client.post(f"/api/speakers/{spk['id']}/samples", json={"audio_id": upload(speech(4.0))["id"]})
    src = upload(speech(2.0, seed=7))
    anon = client.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": 0.6}).json()
    r = client.post("/api/compare", json={"original_id": src["id"], "transformed_id": anon["id"],
                                          "reference": "bonjour tout le monde"}).json()
    assert r["identity_before"]["best"]["score"] > r["identity_after"]["best"]["score"]
    assert r["original_vs_transformed"] < 1
    assert r["transcript_before"]["wer"]["wer"] == 0 and "transcript_consistency" in r


# ---------------------------------------------------------------- pannes
def test_model_failure_gives_503_and_is_reported(settings, tmp_path):
    def broken(_):
        raise RuntimeError("poids introuvables")

    svc = VoxVeilService(settings, encoder_factory=broken, transcriber_factory=lambda s: FakeTranscriber())
    with TestClient(create_app(svc, settings, warm_up=False)) as c:
        spk = c.post("/api/speakers", json={"name": "A", "consent": True}).json()
        audio = c.post("/api/audio", files={"file": ("a.wav", wav_bytes(speech(4.0)), "audio/wav")}).json()
        r = c.post(f"/api/speakers/{spk['id']}/samples", json={"audio_id": audio["id"]})
        assert r.status_code == 503 and error_code(r) == "model_unavailable"
        assert c.get("/api/health").json()["speaker_model"]["state"] == "error"
