import numpy as np

from voxveil.dsp import energy_zcr_vad
from tests.synthetic import SR, synthetic_vowel, white_noise


def test_detects_the_speech_segment_between_silences():
    x = np.concatenate([white_noise(0.5, 0.001, seed=1), synthetic_vowel(1.0),
                        white_noise(0.5, 0.001, seed=2)])
    result = energy_zcr_vad(x, SR)
    assert len(result.segments) == 1
    start, end = result.segments[0]
    assert abs(start - 0.5) < 0.05 and abs(end - 1.5) < 0.05
    assert 0.4 < result.speech_ratio < 0.6


def test_noise_only_has_no_speech():
    assert energy_zcr_vad(white_noise(2.0, 0.001), SR).segments == []


def test_short_pause_is_bridged():
    x = np.concatenate([white_noise(0.3, 0.001, seed=1), synthetic_vowel(0.5),
                        white_noise(0.1, 0.001, seed=2), synthetic_vowel(0.5),
                        white_noise(0.3, 0.001, seed=3)])
    assert len(energy_zcr_vad(x, SR).segments) == 1


def test_low_energy_fricative_is_kept():
    # Bruit « type s » : peu énergique mais au taux de passage par zéro élevé.
    rng = np.random.default_rng(4)
    fricative = 0.02 * np.diff(rng.standard_normal(int(0.3 * SR) + 1))
    x = np.concatenate([white_noise(0.5, 0.001, seed=1), fricative,
                        white_noise(0.5, 0.001, seed=2)])
    seg = energy_zcr_vad(x, SR).segments
    assert len(seg) == 1 and abs(seg[0][0] - 0.5) < 0.05


def test_sample_mask_matches_segments():
    x = np.concatenate([white_noise(0.5, 0.001), synthetic_vowel(1.0), white_noise(0.5, 0.001)])
    r = energy_zcr_vad(x, SR)
    m = r.sample_mask(len(x), SR)
    assert m[int(1.0 * SR)] and not m[int(0.2 * SR)]
