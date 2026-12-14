"""Regression tests: scoring must match the real claimed-identity verifier."""
import numpy as np

from biometric import trainer


def test_hierarchy_evaluation_rejects_non_winner_even_over_threshold(monkeypatch):
    classes = ["registered_1", "registered_2"]
    probabilities = np.array([[0.40, 0.60], [0.20, 0.80]], dtype=float)
    bundle = {
        "classes": classes,
        "selected": {mode: "SVM" for mode in ("face", "voice", "fusion")},
        **{mode: {"SVM": {"model": object(), "threshold": 0.30}}
           for mode in ("face", "voice", "fusion")},
    }
    vectors = {mode: np.ones((2, 1)) for mode in ("face", "voice", "fusion")}
    monkeypatch.setattr(trainer, "probabilities_in_order", lambda _model, _x, _classes: probabilities)

    result = trainer._evaluate_hierarchy(
        bundle, vectors, np.asarray(classes), np.asarray([0, 1]),
    )
    # First user's claimed score clears .30 but another registered person is top1.
    # Their genuine claim MUST fail, just like the actual runtime verifier.
    assert result["genuine_trials"] == 2
    assert result["frr"] == 0.5
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]


def test_hierarchy_evaluation_for_multiple_claims_remains_fail_closed(monkeypatch):
    classes = [f"person_{i}" for i in range(5)]
    probabilities = np.full((5, 5), 0.02, dtype=float)
    for i in range(5):
        probabilities[i, i] = 0.92
    bundle = {
        "classes": classes,
        "selected": {mode: "SVM" for mode in ("face", "voice", "fusion")},
        **{mode: {"SVM": {"model": object(), "threshold": 0.5}}
           for mode in ("face", "voice", "fusion")},
    }
    vectors = {mode: np.ones((5, 1)) for mode in ("face", "voice", "fusion")}
    monkeypatch.setattr(trainer, "probabilities_in_order", lambda _model, _x, _classes: probabilities)
    result = trainer._evaluate_hierarchy(
        bundle, vectors, np.asarray(classes), np.arange(5),
    )
    assert result["genuine_trials"] == 5
    assert result["impostor_trials"] == 20
    assert result["far"] == 0.0
    assert result["frr"] == 0.0
