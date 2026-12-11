import pytest

from voxveil.textmetrics import normalize_text, word_error_rate


def test_normalization_ignores_case_punctuation_and_apostrophes():
    assert normalize_text("L'équipe, peut-être ?  OUI.") == "l équipe peut être oui"


def test_identical_texts_have_zero_wer():
    assert word_error_rate("Bonjour à tous.", "bonjour à tous")["wer"] == 0


def test_wer_counts_each_error_type():
    r = word_error_rate("le chat dort sur le canapé", "le chien dort le canapé rouge")
    assert (r["substitutions"], r["deletions"], r["insertions"]) == (1, 1, 1)
    assert r["wer"] == pytest.approx(3 / 6)


def test_empty_hypothesis_is_all_deletions():
    assert word_error_rate("un deux trois", "")["wer"] == 1


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        word_error_rate("  ", "texte")
