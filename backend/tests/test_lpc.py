import numpy as np
import pytest
from scipy.linalg import solve_toeplitz

from voxveil.dsp import autocorrelation, estimate_formants, framing, levinson_durbin, lpc, lpc_envelope
from tests.synthetic import SR, VOWEL_A, synthetic_vowel, white_noise


def middle_frame(x, ms=40):
    n = int(ms * 1e-3 * SR)
    start = len(x) // 2 - n // 2
    return x[start:start + n] * np.hanning(n)


def test_levinson_matches_direct_yule_walker_solution():
    frame = middle_frame(synthetic_vowel() + white_noise(1.0, 0.01))
    order = 16
    r = autocorrelation(frame, order)
    a, err, k = levinson_durbin(r, order)
    expected = solve_toeplitz(r[:order], -r[1:order + 1])
    assert a[0] == 1.0
    assert np.allclose(a[1:], expected, atol=1e-8)
    assert np.all(np.abs(k) < 1)  # stabilité de 1/A(z)
    assert err > 0


def test_lpc_filter_is_stable():
    for seed in range(5):
        a, _ = lpc(middle_frame(white_noise(1.0, 0.3, seed=seed)), 20)
        assert np.all(np.abs(np.roots(a)) < 1)


def test_silent_frame_gives_identity_filter():
    a, gain = lpc(np.zeros(320), 20)
    assert np.allclose(a, np.r_[1.0, np.zeros(20)]) and gain == 0.0


@pytest.mark.parametrize("target", [f for f, _ in VOWEL_A])
def test_formants_of_synthetic_vowel_are_recovered(target):
    a, _ = lpc(middle_frame(synthetic_vowel()), 12)
    found = [f for f, _ in estimate_formants(a, SR)]
    assert min(abs(f - target) / target for f in found) < 0.08


def test_envelope_peaks_near_first_formant():
    a, g = lpc(middle_frame(synthetic_vowel()), 12)
    env = lpc_envelope(a, g, n_fft=1024)
    freqs = np.arange(len(env)) * SR / 1024
    low = freqs < 1000
    assert abs(freqs[low][np.argmax(env[low])] - 700) < 70


def test_frame_then_overlap_add_is_perfect():
    x = white_noise(0.73, 0.3)
    n, hop = 320, 160
    w = framing.sqrt_hann(n)
    frames, pad = framing.frame_signal(x, n, hop)
    y = framing.overlap_add(frames * w * w, hop, pad, len(x), window=w * w)
    assert np.allclose(x, y, atol=1e-10)
