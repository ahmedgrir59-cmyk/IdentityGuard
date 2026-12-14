from __future__ import annotations

import numpy as np
import pytest

from biometric import three_modality_fusion
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES
from biometric.three_modality_fusion import (
    ThreeModalityEarlyFusionClassifier,
    ThreeModalityFusionEncoder,
    validate_group_partitions,
)


def _synthetic_features():
    rng = np.random.default_rng(271828)
    labels = np.asarray([identity for identity in OFFICIAL_TEAM_IDENTITIES for _ in range(3)])
    centers = {identity: index * 5.0 for index, identity in enumerate(OFFICIAL_TEAM_IDENTITIES)}
    faces = np.stack([rng.normal(centers[x], 0.2, 24) for x in labels]).astype(np.float32)
    voices = np.stack([rng.normal(centers[x], 0.2, 8) for x in labels]).astype(np.float32)
    fingerprints = np.stack([rng.normal(centers[x], 0.2, 30) for x in labels]).astype(np.float32)
    return faces, voices, fingerprints, labels


def test_raw_feature_adapter_reuses_existing_extractors_without_changing_order(monkeypatch):
    seen = []
    monkeypatch.setattr(
        three_modality_fusion, "face_features",
        lambda source: (seen.append(("face", source)) or np.asarray([1, 2])),
    )
    monkeypatch.setattr(
        three_modality_fusion, "voice_features",
        lambda source: (seen.append(("voice", source)) or np.asarray([3, 4, 5])),
    )
    monkeypatch.setattr(
        three_modality_fusion, "fingerprint_features",
        lambda source: (seen.append(("fingerprint", source)) or np.asarray([6, 7, 8, 9])),
    )

    vectors = three_modality_fusion.extract_three_modality_features(
        b"synthetic face bytes", b"synthetic voice bytes", b"synthetic fingerprint bytes"
    )

    assert [vector.shape for vector in vectors] == [(2,), (3,), (4,)]
    assert np.array_equal(vectors[0], [1, 2])
    assert np.array_equal(vectors[1], [3, 4, 5])
    assert np.array_equal(vectors[2], [6, 7, 8, 9])
    assert [name for name, _ in seen] == ["face", "voice", "fingerprint"]


def test_three_modality_encoder_builds_distinct_concatenated_feature_blocks():
    faces, voices, fingerprints, _ = _synthetic_features()
    encoder = ThreeModalityFusionEncoder().fit(faces, voices, fingerprints)
    fused = encoder.transform(faces, voices, fingerprints)

    assert fused.shape == (9, encoder.output_dimensions_)
    assert encoder.modality_dimensions_ == {"face": 8, "voice": 8, "fingerprint": 8}
    assert fused.shape[1] == 24
    assert np.isfinite(fused).all()


def test_evaluation_transform_does_not_refit_training_preprocessors():
    faces, voices, fingerprints, _ = _synthetic_features()
    encoder = ThreeModalityFusionEncoder().fit(faces[:6], voices[:6], fingerprints[:6])
    fitted_state = (
        encoder.face_scaler.mean_.copy(),
        encoder.voice_scaler.mean_.copy(),
        encoder.fingerprint_scaler.mean_.copy(),
    )
    evaluation_faces = faces[6:] + 10000
    evaluation_voices = voices[6:] + 10000
    evaluation_fingerprints = fingerprints[6:] + 10000

    transformed = encoder.transform(
        evaluation_faces, evaluation_voices, evaluation_fingerprints
    )

    assert transformed.shape == (3, encoder.output_dimensions_)
    assert np.array_equal(encoder.face_scaler.mean_, fitted_state[0])
    assert np.array_equal(encoder.voice_scaler.mean_, fitted_state[1])
    assert np.array_equal(encoder.fingerprint_scaler.mean_, fitted_state[2])


@pytest.mark.parametrize("algorithm", ["SVM", "Random Forest"])
def test_three_identity_classifier_trains_only_on_official_classes_and_checks_claim(algorithm):
    faces, voices, fingerprints, labels = _synthetic_features()
    model = ThreeModalityEarlyFusionClassifier(algorithm=algorithm).fit(
        faces, voices, fingerprints, labels
    )

    predictions = model.predict(faces, voices, fingerprints)
    verification = model.verify_claim(
        OFFICIAL_TEAM_IDENTITIES[0], faces[:1], voices[:1], fingerprints[:1]
    )

    assert set(model.classes_) == set(OFFICIAL_TEAM_IDENTITIES)
    assert set(predictions) <= set(OFFICIAL_TEAM_IDENTITIES)
    assert verification["claimed_identity"] == OFFICIAL_TEAM_IDENTITIES[0]
    assert verification["predicted_identity"] == OFFICIAL_TEAM_IDENTITIES[0]
    assert verification["accepted"] is True


def test_three_identity_classifier_rejects_nonofficial_or_incomplete_scope():
    faces, voices, fingerprints, labels = _synthetic_features()
    labels[0] = "person_e_01"

    with pytest.raises(ValueError, match="exactly the official three identities"):
        ThreeModalityEarlyFusionClassifier().fit(faces, voices, fingerprints, labels)


def test_three_modality_encoder_rejects_unfitted_invalid_or_misaligned_inputs():
    faces, voices, fingerprints, _ = _synthetic_features()
    encoder = ThreeModalityFusionEncoder()

    with pytest.raises(ValueError, match="not been fitted"):
        encoder.transform(faces, voices, fingerprints)
    with pytest.raises(ValueError, match="same nonzero number of rows"):
        encoder.fit(faces, voices[:-1], fingerprints)

    bad_faces = faces.copy()
    bad_faces[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite numeric matrices"):
        encoder.fit(bad_faces, voices, fingerprints)


def test_group_partition_manifest_keeps_paired_sessions_and_source_subjects_disjoint():
    partitions = {
        "train": {
            "face_voice_session_ids": ["fv-train"],
            "face_voice_sitting_ids": ["sitting-train"],
            "fingerprint_source_subject_ids": ["3"],
            "fingerprint_image_ids": ["img-train-real", "img-train-altered"],
        },
        "validation": {
            "face_voice_session_ids": ["fv-validation"],
            "face_voice_sitting_ids": ["sitting-validation"],
            "fingerprint_source_subject_ids": ["25"],
            "fingerprint_image_ids": ["img-validation-real", "img-validation-altered"],
        },
        "test": {
            "face_voice_session_ids": ["fv-test"],
            "face_voice_sitting_ids": ["sitting-test"],
            "fingerprint_source_subject_ids": ["12"],
            "fingerprint_image_ids": ["img-test-real", "img-test-altered"],
        },
    }

    normalized = validate_group_partitions(partitions)

    assert normalized["train"]["fingerprint_source_subject_ids"] == ["3"]
    assert normalized["validation"]["face_voice_sitting_ids"] == ["sitting-validation"]


@pytest.mark.parametrize(
    ("group_type", "duplicate"),
    [("fingerprint_source_subject_ids", "3"),
     ("fingerprint_image_ids", "img-train-altered"),
     ("face_voice_sitting_ids", "sitting-train"),
     ("face_voice_session_ids", "fv-train")],
)
def test_group_partition_manifest_rejects_cross_split_leakage(group_type, duplicate):
    partitions = {
        "train": {
            "face_voice_session_ids": ["fv-train"],
            "face_voice_sitting_ids": ["sitting-train"],
            "fingerprint_source_subject_ids": ["3"],
            "fingerprint_image_ids": ["img-train-real", "img-train-altered"],
        },
        "validation": {
            "face_voice_session_ids": ["fv-validation"],
            "face_voice_sitting_ids": ["sitting-validation"],
            "fingerprint_source_subject_ids": ["25"],
            "fingerprint_image_ids": ["img-validation-real", "img-validation-altered"],
        },
        "test": {
            "face_voice_session_ids": ["fv-test"],
            "face_voice_sitting_ids": ["sitting-test"],
            "fingerprint_source_subject_ids": ["12"],
            "fingerprint_image_ids": ["img-test-real", "img-test-altered"],
        },
    }
    partitions["test"][group_type].append(duplicate)

    with pytest.raises(ValueError, match="cross-partition group leakage"):
        validate_group_partitions(partitions)
