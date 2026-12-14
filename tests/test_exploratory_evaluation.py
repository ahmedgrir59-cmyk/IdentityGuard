import hashlib

import numpy as np
import pytest

from biometric import exploratory_evaluation as exploratory
from biometric import trainer


IDENTITIES = ("person_a_01", "person_b_04", "person_c_03")


class _SyntheticClassifier:
    def fit(self, vectors, labels):
        self.classes_ = np.asarray(sorted(set(map(str, labels))))
        self.centers_ = np.stack([vectors[np.asarray(labels) == identity].mean(axis=0)
                                  for identity in self.classes_])
        return self

    def predict_proba(self, vectors):
        distances = np.stack([np.linalg.norm(vectors - center, axis=1)
                              for center in self.centers_], axis=1)
        scores = np.exp(-distances)
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, vectors):
        return self.classes_[np.argmin(np.stack([
            np.linalg.norm(vectors - center, axis=1) for center in self.centers_
        ], axis=1), axis=1)]


def _fixture(monkeypatch, *, counts=(8, 9, 8), duplicate=False, event_groups=None):
    identities = IDENTITIES
    records, session_rows, event_rows, features = [], [], [], {}
    approved_ids = []
    for class_index, (identity, count) in enumerate(zip(identities, counts)):
        for sample_index in range(count):
            session_id = f"{identity}-synthetic-{sample_index:02d}"
            default_event = f"sitting-{identity}-1"
            if identity == "person_a_01" and sample_index >= 6:
                default_event = "sitting-person_a_02"
            event_id = (event_groups or {}).get((identity, sample_index), default_event)
            face_hash = hashlib.sha256(f"face-{session_id}".encode()).hexdigest()
            voice_hash = hashlib.sha256(f"voice-{session_id}".encode()).hexdigest()
            if duplicate and identity == "person_a_01" and sample_index == 1:
                face_hash = hashlib.sha256(b"repeated-face").hexdigest()
                session_rows[0]["face_sha256"] = face_hash
            record = {
                "id": session_id, "person": identity, "stored_person": identity,
                "label_override_applied": False, "consent_confirmed": True,
                "face": f"synthetic-face:{session_id}",
                "voice": f"synthetic-voice:{session_id}",
                "fingerprint": None, "fingerprint_label": None,
            }
            records.append(record)
            approved_ids.append(session_id)
            consent_reviewer = f"consent-reviewer-{identity}"
            identity_reviewer = f"identity-reviewer-{identity}"
            quality_reviewer = f"quality-reviewer-{identity}"
            session_rows.append({
                "session_id": session_id, "identity_id": identity,
                "face_session_id": session_id, "voice_session_id": session_id,
                "face_sha256": face_hash, "voice_sha256": voice_hash,
                "consent": {
                    "confirmed": True, "scope": "training_and_evaluation",
                    "evidence_reference": f"consent-evidence:{session_id}",
                    "verification_status": "APPROVED", "reviewer_id": consent_reviewer,
                },
                "collection": {
                    "owner_present_confirmed": True,
                    "collector_id": f"collector-{identity}",
                },
                "identity_review": {
                    "decision": "APPROVED", "status": "APPROVED",
                    "reviewer_id": identity_reviewer,
                    "authorization_method": "in_person_institution_id_checked",
                    "authorization_reference": f"auth-evidence:{session_id}",
                    "evidence_reference": f"identity-evidence:{session_id}",
                },
                "quality_review": {
                    "decision": "APPROVED", "status": "APPROVED",
                    "reviewer_id": quality_reviewer,
                    "notes": "Synthetic sample accepted for evaluator tests.",
                },
                "recording_event": {
                    "event_id": event_id, "review_status": "APPROVED",
                    "owner_reviewed": True,
                    "provenance_kind": "owner_reported",
                    "provenance_reference": f"owner-event-review:{event_id}",
                },
            })
            event_rows.append({
                "session_id": session_id, "event_id": event_id,
                "owner_reviewed": True,
                "provenance_reference": f"owner-event-review:{event_id}",
            })
            face = np.zeros(20, dtype=np.float32)
            voice = np.zeros(8, dtype=np.float32)
            face[class_index] = 5.0 + sample_index * 0.01
            voice[class_index] = 4.0 + sample_index * 0.01
            features[session_id] = (face, voice)
    manifest = {
        "format": exploratory.STUDY_MANIFEST_FORMAT,
        "study_id": "synthetic-study-01", "status": "APPROVED",
        "identity_scope": list(IDENTITIES), "approved_session_ids": approved_ids,
        "evaluation": {
            "mode": "SAME_SITTING_EXPLORATORY", "outer_splits": 4,
            "inner_splits": 3, "repeats": 1, "random_state": 31,
        },
        "owner_review": {
            "status": "APPROVED", "reviewer_id": "synthetic-owner-reviewer",
            "evidence_reference": "synthetic-study-review",
        },
        "sessions": session_rows,
    }
    monkeypatch.setattr(exploratory, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "build_classifier",
                        lambda *args, **kwargs: _SyntheticClassifier())
    provider_calls = []

    def feature_provider(record):
        provider_calls.append(record["id"])
        return features[record["id"]]

    return records, manifest, feature_provider, provider_calls


def _evaluate(monkeypatch, **kwargs):
    records, manifest, provider, calls = _fixture(monkeypatch)
    digest_provider = _synthetic_hash_provider(manifest)
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, feature_provider=provider,
        hash_provider=digest_provider, **kwargs,
    )
    return result, manifest, records, calls


def _synthetic_hash_provider(manifest):
    rows = {row["session_id"]: row for row in manifest["sessions"]}
    return lambda record: (
        rows[record["id"]]["face_sha256"], rows[record["id"]]["voice_sha256"],
    )


def test_same_sitting_workflow_reports_three_paths_and_both_classifiers(monkeypatch):
    result, _, _, calls = _evaluate(monkeypatch)
    assert result["evaluation_status"] == "SAME_SITTING_EXPLORATORY"
    assert result["identity_scope"] == list(IDENTITIES)
    assert len(calls) == 25
    assert set(result["aggregate"]) == {"face", "voice", "fusion", "hierarchical"}
    for modality in ("face", "voice", "fusion"):
        assert set(result["aggregate"][modality]) == {"SVM", "Random Forest"}


def test_study_manifest_template_marks_unresolved_fields_pending():
    template = exploratory.create_draft_study_manifest_template(
        ["session-placeholder"],
    )
    assert template["status"] == "DRAFT"
    assert template["owner_review"]["status"] == "PENDING"
    assert template["sessions"][0]["consent"]["confirmed"] == "PENDING"
    assert template["sessions"][0]["recording_event"]["event_id"] == "PENDING"
    assert template["evaluation"]["partition_policy"]["outer_folds"] == "PENDING"


@pytest.mark.parametrize("mutation,match", [
    (lambda m: m.pop("approved_session_ids"), "allowlist"),
    (lambda m: m.update(identity_scope=[*IDENTITIES, "person_e_01"]), "identity scope"),
    (lambda m: m["approved_session_ids"].__setitem__(0, "unknown-session"), "allowlist|unknown"),
    (lambda m: m["sessions"][0]["consent"].update(confirmed=False), "consent"),
    (lambda m: m["sessions"][0]["consent"].update(evidence_reference=""), "consent"),
    (lambda m: m["sessions"][0]["consent"].update(reviewer_id="identity-reviewer-person_a_01"), "Consent"),
    (lambda m: m["sessions"][0]["quality_review"].update(status="PENDING"), "review"),
    (lambda m: m["sessions"][0]["recording_event"].pop("owner_reviewed"), "owner-reviewed"),
    (lambda m: m["sessions"][0].update(voice_session_id="different-session"), "pair"),
])
def test_invalid_study_manifests_fail_closed_before_feature_access(
        monkeypatch, mutation, match):
    _, manifest, provider, calls = _fixture(monkeypatch)
    mutation(manifest)
    with pytest.raises(ValueError, match=match):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, feature_provider=provider,
        )
    assert calls == []


def test_historical_person_a_rows_outside_allowlist_are_not_included(monkeypatch):
    records, manifest, provider, _ = _fixture(monkeypatch)
    historical = {
        "id": "person_a-legacy-unknown-consent", "person": "person_a_01",
        "stored_person": "person_a_01", "label_override_applied": False,
        "face": "synthetic-legacy-face", "voice": "synthetic-legacy-voice",
    }
    records.append(historical)
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, feature_provider=provider,
        hash_provider=_synthetic_hash_provider(manifest),
    )
    assert historical["id"] not in result["study_manifest"]["approved_session_ids"]


@pytest.mark.parametrize("identity", ["person_e_01", "person_d_02"])
def test_corrected_away_sessions_cannot_be_reassigned_to_person_a(monkeypatch, identity):
    records, manifest, provider, calls = _fixture(monkeypatch)
    records[0]["person"] = identity
    records[0]["stored_person"] = "person_a_01"
    records[0]["label_override_applied"] = True
    with pytest.raises(ValueError, match="identity|ownership|official"):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, feature_provider=provider,
        )
    assert calls == []


def test_pairs_stay_atomic_and_fold_partitions_never_split_face_from_voice(monkeypatch):
    result, manifest, _, _ = _evaluate(monkeypatch)
    pair_by_id = {row["session_id"]: (row["face_session_id"], row["voice_session_id"])
                  for row in manifest["sessions"]}
    for fold in result["folds"]:
        assert all(row["face_session_id"] == row["voice_session_id"] == row["session_id"]
                   for row in fold["outer_test_pairs"])
        assert set(fold["outer_train_session_ids"]).isdisjoint(fold["outer_test_session_ids"])
        assert all(pair_by_id[session_id] == (session_id, session_id)
                   for session_id in fold["outer_test_session_ids"])


def test_duplicate_face_or_voice_hashes_are_grouped_into_one_fold(monkeypatch):
    records, manifest, provider, _ = _fixture(monkeypatch, duplicate=True)
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, feature_provider=provider,
        hash_provider=_synthetic_hash_provider(manifest),
    )
    duplicate_sessions = {
        row["session_id"] for row in manifest["sessions"]
        if row["face_sha256"] == manifest["sessions"][0]["face_sha256"]
    }
    assert len(duplicate_sessions) == 2
    for fold in result["folds"]:
        sides = [bool(duplicate_sessions & set(fold[name]))
                 for name in ("outer_train_session_ids", "outer_test_session_ids")]
        assert sides in ([True, False], [False, True])


def test_preprocessing_model_selection_and_thresholds_use_only_training_and_inner_validation(
        monkeypatch):
    result, _, _, _ = _evaluate(monkeypatch)
    for fold in result["folds"]:
        outer_test = set(fold["outer_test_session_ids"])
        outer_train = set(fold["outer_train_session_ids"])
        assert set(fold["outer_preprocessing_fit_session_ids"]) <= outer_train
        assert not (set(fold["outer_preprocessing_fit_session_ids"]) & outer_test)
        for inner in fold["inner_folds"]:
            assert set(inner["preprocessing_fit_session_ids"]) <= set(inner["train_session_ids"])
            assert set(inner["train_session_ids"]).isdisjoint(inner["validation_session_ids"])
            assert not (set(inner["train_session_ids"]) & outer_test)
        for mode in ("face", "voice", "fusion"):
            for algorithm in ("SVM", "Random Forest"):
                audit = fold["branches"][mode][algorithm]
                assert set(audit["model_selection_validation_session_ids"]) <= outer_train
                assert set(audit["threshold_calibration_session_ids"]) <= outer_train
                assert not (set(audit["model_selection_validation_session_ids"]) & outer_test)
                assert not (set(audit["threshold_calibration_session_ids"]) & outer_test)


def test_metrics_report_correct_classification_and_claim_denominators(monkeypatch):
    result, _, _, _ = _evaluate(monkeypatch)
    for fold in result["folds"]:
        tested = len(fold["outer_test_session_ids"])
        for mode in ("face", "voice", "fusion"):
            metrics = fold["branches"][mode]["SVM"]["metrics"]
            assert metrics["genuine_trials"] == tested
            assert metrics["impostor_trials"] == tested * 2
            assert len(metrics["identity_confusion_matrix"]) == 3
            assert {row["identity_id"] for row in metrics["per_identity_metrics"]} == set(IDENTITIES)
        hierarchy = fold["hierarchical"]["metrics"]
        assert hierarchy["genuine_trials"] == tested
        assert hierarchy["impostor_trials"] == tested * 2
        assert hierarchy["identity_confusion_labels"] == [*IDENTITIES, "REJECT"]


def test_event_disjoint_request_fails_when_owner_reported_sittings_are_insufficient(
        monkeypatch):
    records, manifest, provider, calls = _fixture(monkeypatch)
    manifest["evaluation"]["mode"] = "EVENT_DISJOINT"
    with pytest.raises(ValueError, match="independent|recording-event|sitting"):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, feature_provider=provider,
        )
    assert calls == []


def test_event_disjoint_mode_works_only_with_sufficient_reviewed_sittings(monkeypatch):
    event_groups = {
        (identity, index): f"{identity}-sitting-{index // 2 + 1}"
        for identity, count in zip(IDENTITIES, (8, 9, 8))
        for index in range(count)
    }
    records, manifest, provider, _ = _fixture(monkeypatch, event_groups=event_groups)
    manifest["evaluation"]["mode"] = "EVENT_DISJOINT"
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, feature_provider=provider,
        hash_provider=_synthetic_hash_provider(manifest),
    )
    assert result["evaluation_status"] == "EVENT_DISJOINT"
    for fold in result["folds"]:
        train_events = {row["recording_event"]["event_id"] for row in manifest["sessions"]
                        if row["session_id"] in fold["outer_train_session_ids"]}
        test_events = {row["recording_event"]["event_id"] for row in manifest["sessions"]
                       if row["session_id"] in fold["outer_test_session_ids"]}
        assert train_events.isdisjoint(test_events)


def test_evaluator_does_not_load_serialize_or_activate_models(monkeypatch):
    import joblib

    def forbidden(*args, **kwargs):
        pytest.fail("Exploratory evaluator must not load or serialize a candidate.")

    monkeypatch.setattr(joblib, "load", forbidden)
    monkeypatch.setattr(joblib, "dump", forbidden)
    monkeypatch.setattr(trainer, "activate_team_candidate", forbidden)
    result, _, _, _ = _evaluate(monkeypatch)
    assert result["candidate_saved"] is False
    assert result["candidate_activated"] is False


def test_historical_production_partition_minimum_is_unchanged():
    labels = np.asarray([identity for identity in IDENTITIES for _ in range(9)])
    session_ids = [f"{identity}-{index}" for identity in IDENTITIES for index in range(9)]
    partitions = {"train": [], "validation": [], "holdout": []}
    for identity in IDENTITIES:
        partitions["train"].extend(f"{identity}-{index}" for index in range(4))
        partitions["validation"].extend(f"{identity}-{index}" for index in range(4, 7))
        partitions["holdout"].extend(f"{identity}-{index}" for index in range(7, 9))
    with pytest.raises(ValueError, match="at least 3 samples in the holdout"):
        trainer._explicit_partition_indices(labels, session_ids, partitions)


def test_three_identity_candidate_remains_blocked_by_production_activation_gate(
        monkeypatch, tmp_path):
    users = {identity: {"role": "Guest"} for identity in (*IDENTITIES, "person_e_01", "person_d_02")}
    monkeypatch.setattr(trainer, "list_users", lambda: users)
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(
        trainer, "_validated_candidate_evidence",
        lambda *args, **kwargs: (
            {"per_person_sessions": {identity: 10 for identity in IDENTITIES},
             "test_sessions_per_identity": {identity: 3 for identity in IDENTITIES}},
            {"classes": list(IDENTITIES)}, None,
        ),
    )
    with pytest.raises(ValueError, match="identities do not match the current registry"):
        trainer.activate_team_candidate(tmp_path / "synthetic-candidate", explicit_approval=True)

