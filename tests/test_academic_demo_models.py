from __future__ import annotations

import numpy as np
import pytest

from biometric.academic_demo_models import (
    fit_academic_demo_bundle,
    latest_academic_demo_artifacts,
    save_academic_demo_artifacts,
    select_demo_algorithms_and_thresholds,
)
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES


def _evaluation_report():
    folds = []
    for index in range(12):
        folds.append({
            "inner_selection_mean_scores": {
                "face": {"SVM": 0.8, "Random Forest": 0.9},
                "voice": {"SVM": 0.82, "Random Forest": 0.81},
                "fusion": {"SVM": 0.7, "Random Forest": 0.88},
            },
            "branches": {
                mode: {
                    algorithm: {"threshold": 0.5 + 0.01 * index}
                    for algorithm in ("SVM", "Random Forest")
                }
                for mode in ("face", "voice", "fusion")
            },
        })
    return {
        "evaluation_status": "SAME_SITTING_EXPLORATORY",
        "identity_scope": list(OFFICIAL_TEAM_IDENTITIES),
        "session_counts": {"person_a_01": 8, "person_b_04": 9, "person_c_03": 8},
        "folds": folds,
        "protocol": {"outer_splits": 4, "inner_splits": 2,
                     "repeats": 3, "random_state": 3701},
    }


def test_model_choice_uses_saved_inner_validation_scores_and_thresholds():
    selection, thresholds = select_demo_algorithms_and_thresholds(_evaluation_report())

    assert selection == {"face": "Random Forest", "voice": "SVM", "fusion": "Random Forest"}
    assert thresholds["face"]["SVM"] == pytest.approx(0.555)
    assert thresholds["fusion"]["Random Forest"] == pytest.approx(0.555)


def test_fit_creates_three_identity_face_voice_and_fusion_bundle():
    rng = np.random.default_rng(4401)
    labels = np.asarray([identity for identity in OFFICIAL_TEAM_IDENTITIES for _ in range(6)])
    centers = {identity: float(index * 4) for index, identity in enumerate(OFFICIAL_TEAM_IDENTITIES)}
    face = np.stack([rng.normal(centers[label], 0.1, 12) for label in labels])
    voice = np.stack([rng.normal(centers[label], 0.1, 8) for label in labels])

    bundle, report = fit_academic_demo_bundle(face, voice, labels, _evaluation_report())

    assert set(bundle["classes"]) == set(OFFICIAL_TEAM_IDENTITIES)
    assert set(bundle["selected"]) == {"face", "voice", "fusion"}
    assert all(bundle[mode][name]["model"] is not None
               for mode in ("face", "voice", "fusion")
               for name in ("SVM", "Random Forest"))
    assert report["training_sessions"] == len(labels)
    assert report["evaluation_status"] == "SAME_SITTING_EXPLORATORY"


def test_fit_rejects_nonofficial_identity_scope():
    labels = np.asarray([identity for identity in OFFICIAL_TEAM_IDENTITIES for _ in range(4)])
    labels[0] = "person_e_01"
    with pytest.raises(ValueError, match="exactly the official three identities"):
        fit_academic_demo_bundle(
            np.ones((12, 4)), np.ones((12, 3)), labels, _evaluation_report()
        )


def test_save_requires_a_new_destination_inside_academic_root(tmp_path):
    with pytest.raises(ValueError, match="inside the academic demo artifact root"):
        save_academic_demo_artifacts(
            {"synthetic": True}, {"synthetic": True},
            tmp_path / "outside", tmp_path / "allowed",
        )


def test_academic_discovery_never_searches_production_candidate_directories(tmp_path):
    root = tmp_path / "artifacts" / "academic_demo" / "team_models"
    run = root / "run_20261115T000000Z"
    run.mkdir(parents=True)
    (run / "biometric_bundle.joblib").write_bytes(b"synthetic")
    (run / "academic_demo_metrics.json").write_text(
        '{"format":"identityguard-same-sitting-academic-demo-v1",'
        '"evaluation_status":"SAME_SITTING_EXPLORATORY",'
        '"identity_scope":["person_a_01","person_b_04","person_c_03"]}',
        encoding="utf-8",
    )
    assert latest_academic_demo_artifacts(root) == run
    with pytest.raises(ValueError, match="academic demo root"):
        latest_academic_demo_artifacts(tmp_path / "artifacts" / "team_candidates")
