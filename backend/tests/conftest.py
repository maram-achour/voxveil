import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voxveil.api.app import create_app
from voxveil.config import Settings
from voxveil.models.asr import TranscriptResult
from voxveil.services.core import VoxVeilService
from tests.synthetic import SR, synthetic_vowel, white_noise


class FakeEncoder:
    """Empreinte factice : spectre moyen en dB sur 64 bandes, centré et normalisé.

    Il distingue des voyelles aux formants différents, ce qui suffit à tester la logique
    (enrôlement, identification, seuil) sans charger ECAPA.
    """

    def embed(self, x):
        n = 512
        frames = [x[i:i + n] * np.hanning(n) for i in range(0, len(x) - n, n // 2)]
        spec = np.mean([np.abs(np.fft.rfft(f)) for f in frames], axis=0)[:256]
        v = 20 * np.log10(spec.reshape(64, 4).mean(axis=1) + 1e-9)
        v -= v.mean()
        return v / np.linalg.norm(v)


class FakeTranscriber:
    text = "bonjour tout le monde"

    def transcribe(self, x, language=None):
        return TranscriptResult(self.text, language or "fr", [{"start": 0.0, "end": 1.0, "text": self.text}], 0.01)


def wav_bytes(x, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def speech(duration=1.5, formants=None, seed=0):
    kw = {"formants": formants} if formants else {}
    return np.concatenate([white_noise(0.3, 0.001, seed=seed), synthetic_vowel(duration, **kw),
                           white_noise(0.3, 0.001, seed=seed + 1)])


VOICE_A = [(700.0, 80.0), (1220.0, 90.0), (2600.0, 120.0)]   # /a/
VOICE_B = [(300.0, 60.0), (2300.0, 100.0), (3000.0, 150.0)]  # /i/


@pytest.fixture
def settings(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    sf.write(samples / "voix_a.wav", speech(2.0), SR, subtype="PCM_16")
    (samples / "samples.json").write_text(
        '[{"id": "voix_a", "file": "voix_a.wav", "voice": "Test", "text": "bonjour tout le monde", "synthetic": true},'
        ' {"id": "absent", "file": "absent.wav", "voice": "Test", "text": "x", "synthetic": true}]', encoding="utf-8")
    return Settings(data_dir=tmp_path / "runtime", model_cache=tmp_path / "models", samples_dir=samples)


@pytest.fixture
def service(settings):
    return VoxVeilService(settings, encoder_factory=lambda s: FakeEncoder(),
                          transcriber_factory=lambda s: FakeTranscriber())


@pytest.fixture
def client(service, settings):
    with TestClient(create_app(service, settings, warm_up=False)) as c:
        yield c


@pytest.fixture
def upload(client):
    def _upload(x, name="test.wav"):
        r = client.post("/api/audio", files={"file": (name, wav_bytes(x), "audio/wav")})
        assert r.status_code == 201, r.text
        return r.json()
    return _upload
