import numpy as np
import pytest

from voxveil.evaluation import compute_eer, far_frr_at, identification_accuracy


def test_perfect_separation_gives_zero_eer():
    eer, thr = compute_eer(np.array([0.8, 0.9, 0.7]), np.array([0.1, 0.2, 0.3]))
    assert eer == 0.0 and 0.3 <= thr <= 0.7


def test_identical_distributions_give_about_half():
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(rng.normal(size=5000), rng.normal(size=5000))
    assert abs(eer - 0.5) < 0.03


def test_known_gaussian_overlap():
    # Deux gaussiennes d'écart-type 1 séparées de 2 : EER théorique = Φ(-1) ≈ 15,9 %.
    rng = np.random.default_rng(1)
    eer, thr = compute_eer(rng.normal(1, 1, 20000), rng.normal(-1, 1, 20000))
    assert abs(eer - 0.1587) < 0.01 and abs(thr) < 0.05


def test_inverted_scores_give_full_error():
    eer, _ = compute_eer(np.array([0.1, 0.2]), np.array([0.8, 0.9]))
    assert eer == pytest.approx(1.0)


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError):
        compute_eer(np.array([]), np.array([0.1]))


def test_identification_accuracy():
    m = np.array([[0.9, 0.1, 0.2], [0.3, 0.2, 0.8], [0.1, 0.7, 0.6]])
    assert identification_accuracy(m, np.array([0, 1, 1])) == pytest.approx(2 / 3)


def test_far_frr_at_threshold():
    far, frr = far_frr_at(np.array([0.9, 0.2]), np.array([0.3, 0.1, 0.0]), 0.25)
    assert far == pytest.approx(1 / 3) and frr == pytest.approx(1 / 2)
