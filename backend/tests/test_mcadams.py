import numpy as np
import pytest

from voxveil.dsp import anonymize_mcadams, estimate_formants, lpc, mcadams_poles, snr_db
from tests.synthetic import SR, synthetic_vowel, white_noise


def middle_formants(x, order=12):
    n = int(0.04 * SR)
    start = len(x) // 2 - n // 2
    a, _ = lpc(x[start:start + n] * np.hanning(n), order)
    return [f for f, _ in estimate_formants(a, SR)]


def mcadams_freq(f, alpha):
    return (2 * np.pi * f / SR) ** alpha * SR / (2 * np.pi)


def test_alpha_one_reconstructs_the_signal():
    x = synthetic_vowel() + white_noise(1.0, 0.02)
    result = anonymize_mcadams(x, SR, alpha=1.0)
    assert len(result.signal) == len(x)
    assert snr_db(x, result.signal) > 40


def test_pole_transform_keeps_magnitudes_and_stability():
    rng = np.random.default_rng(1)
    for _ in range(20):
        frame = rng.standard_normal(320) * np.hanning(320)
        a, _ = lpc(frame, 20)
        a_new, poles, new_poles = mcadams_poles(a, 0.7)
        assert np.allclose(np.sort(np.abs(poles)), np.sort(np.abs(new_poles)), atol=1e-8)
        assert np.all(np.abs(np.roots(a_new)) < 1)
        assert np.all(np.isreal(a_new))


@pytest.mark.parametrize("f_orig, index", [(700.0, 0), (1220.0, 1)])
def test_formants_move_as_predicted(f_orig, index):
    # α = 0,8 : θ -> θ^0,8. F1 700 Hz -> ~906 Hz, F2 1220 Hz -> ~1413 Hz.
    y = anonymize_mcadams(synthetic_vowel(), SR, alpha=0.8).signal
    found = middle_formants(y)
    expected = mcadams_freq(f_orig, 0.8)
    assert min(abs(f - expected) / expected for f in found) < 0.10
    assert found[index] > f_orig * 1.1


def test_formant_near_one_radian_barely_moves():
    # 2600 Hz ≈ 1,02 rad à 16 kHz : point fixe approximatif de θ^α.
    y = anonymize_mcadams(synthetic_vowel(), SR, alpha=0.8).signal
    assert min(abs(f - 2600) / 2600 for f in middle_formants(y)) < 0.06


def test_output_is_finite_same_length_and_not_clipped():
    x = synthetic_vowel(peak=0.98) + white_noise(1.0, 0.05)
    y = anonymize_mcadams(x, SR, alpha=0.6).signal
    assert len(y) == len(x) and np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 0.99


def test_loudness_is_preserved():
    x = synthetic_vowel()
    y = anonymize_mcadams(x, SR, alpha=0.7).signal
    assert abs(10 * np.log10(np.mean(y ** 2) / np.mean(x ** 2))) < 2.0


def test_random_alpha_is_in_range_and_reproducible():
    x = synthetic_vowel(0.3)
    r1 = anonymize_mcadams(x, SR, alpha=None, seed=42)
    r2 = anonymize_mcadams(x, SR, alpha=None, seed=42)
    assert 0.5 <= r1.alpha <= 0.9 and r1.alpha == r2.alpha
    assert np.array_equal(r1.signal, r2.signal)


def test_faster_than_real_time():
    result = anonymize_mcadams(synthetic_vowel(3.0), SR, alpha=0.8)
    assert result.real_time_factor < 1.0


def test_invalid_alpha_is_rejected():
    with pytest.raises(ValueError):
        anonymize_mcadams(synthetic_vowel(0.2), SR, alpha=0.0)
