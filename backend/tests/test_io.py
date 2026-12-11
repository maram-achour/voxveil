import numpy as np
import pytest
import soundfile as sf

from voxveil.dsp import AudioError, load_audio, resample, save_audio, to_mono
from voxveil.dsp.metrics import rms_db
from tests.synthetic import sine


def dominant_freq(x, sr):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.argmax(spec) * sr / len(x)


def test_resample_keeps_frequency_and_duration():
    x = sine(1000, 1.0, 48_000)
    y = resample(x, 48_000, 16_000)
    assert len(y) == 16_000
    assert abs(dominant_freq(y, 16_000) - 1000) < 2


def test_resample_removes_content_above_new_nyquist():
    # 10 kHz > 8 kHz (Nyquist à 16 kHz) : sans filtre, il se replierait à 6 kHz.
    x = sine(10_000, 1.0, 48_000)
    y = resample(x, 48_000, 16_000)
    assert rms_db(y) - rms_db(x) < -35


def test_to_mono_averages_channels():
    stereo = np.stack([np.ones(10), -np.ones(10) * 0.5], axis=1)
    assert np.allclose(to_mono(stereo), 0.25)


def test_save_then_load_roundtrip(tmp_path):
    x = sine(440, 0.5, 16_000)
    path = save_audio(tmp_path / "a.wav", x, 16_000)
    y, sr = load_audio(path)
    assert sr == 16_000 and len(y) == len(x)
    assert np.max(np.abs(x - y)) < 1e-3  # quantification 16 bits


def test_load_converts_stereo_48k_to_mono_16k(tmp_path):
    x = sine(440, 0.5, 48_000)
    sf.write(tmp_path / "s.wav", np.stack([x, x], axis=1), 48_000)
    y, sr = load_audio(tmp_path / "s.wav")
    assert sr == 16_000 and y.ndim == 1 and len(y) == 8000


@pytest.mark.parametrize("content, message", [
    (np.zeros(16_000), "silencieux"),
    (np.full(100, 0.1), "trop court"),
])
def test_unusable_signals_raise(tmp_path, content, message):
    sf.write(tmp_path / "bad.wav", content, 16_000)
    with pytest.raises(AudioError, match=message):
        load_audio(tmp_path / "bad.wav")


def test_corrupted_file_raises(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"pas un fichier audio")
    with pytest.raises(AudioError, match="illisible"):
        load_audio(bad)


def test_missing_file_raises(tmp_path):
    with pytest.raises(AudioError, match="introuvable"):
        load_audio(tmp_path / "absent.wav")
