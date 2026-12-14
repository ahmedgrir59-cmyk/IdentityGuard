import json

import numpy as np
import pytest

from biometric import live_evaluation, trainer


def _records(identities):
    rows = []
    for identity, session_ids in identities.items():
        for session_id in session_ids:
            rows.append({
                "id": session_id, "person": identity, "stored_person": identity,
                "label_override_applied": False,
                "face": f"face:{session_id}", "voice": f"voice:{session_id}",
                "fingerprint": None,
            })
    return rows


def test_quality_manifest_excludes_unsuitable_and_noisy_without_touching_records(tmp_path):
    records = _records({
        "person_a_01": ["clean", "unsuitable", "noisy"],
        "person_c_01": ["new-user-session"],
    })
    source_before = [dict(row) for row in records]
    audit = tmp_path / "review" / "remaining_test" / "remaining_voice_label_audit_decisions.json"
    audit.parent.mkdir(parents=True)
    audit.write_text(json.dumps({
        "format": "identityguard-remaining-voice-label-review-v1",
        "decision_count": 3,
        "decisions": [
            {"session_id": "clean", "registered_identity_id": "person_a_01",
             "reviewed_voice_speaker": "person_a_01", "voice_review_status": "identified",
             "quality_flags": []},
            {"session_id": "unsuitable", "registered_identity_id": "person_a_01",
             "reviewed_voice_speaker": "person_a_01", "voice_review_status": "identified",
             "quality_flags": ["unsuitable"]},
            {"session_id": "noisy", "registered_identity_id": "person_a_01",
             "reviewed_voice_speaker": "person_a_01", "voice_review_status": "identified",
             "quality_flags": ["noisy"]},
        ],
    }), encoding="utf-8")

    manifest = trainer.build_training_eligibility_manifest(
        records, registered_users={"person_a_01": {}, "person_c_01": {}},
        voice_audit_path=audit,
    )

    decisions = {row["session_id"]: row for row in manifest["sessions"]}
    assert decisions["clean"]["eligible"] is True
    assert decisions["unsuitable"]["eligible"] is False
    assert decisions["noisy"]["eligible"] is False
    assert decisions["new-user-session"]["eligible"] is True
    assert records == source_before


def test_quality_flagged_existing_holdout_stays_test_only_and_never_enters_fit(tmp_path, monkeypatch):
    records = _records({"person_a": [f"a{i}" for i in range(6)],
                        "person_b": [f"b{i}" for i in range(6)]})
    audit = tmp_path / "review" / "remaining_test" / "remaining_voice_label_audit_decisions.json"
    audit.parent.mkdir(parents=True)
    audit.write_text(json.dumps({
        "format": "identityguard-remaining-voice-label-review-v1",
        "decision_count": 1,
        "decisions": [{"session_id": "a5", "registered_identity_id": "person_a",
                       "reviewed_voice_speaker": "person_a", "voice_review_status": "identified",
                       "quality_flags": ["unsuitable"]}],
    }), encoding="utf-8")
    rng = np.random.default_rng(44)
    vectors = {
        key: rng.normal(size=24 if key.startswith("face:") else 30).astype(np.float32)
        for row in records for key in (row["face"], row["voice"])
    }
    monkeypatch.setattr(trainer, "list_users", lambda: {"person_a": {}, "person_b": {}})
    monkeypatch.setattr(trainer, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(trainer, "VOICE_AUDIT_ROOT", audit.parents[1])
    monkeypatch.setattr(trainer, "face_features", lambda path: vectors[path])
    monkeypatch.setattr(trainer, "voice_features", lambda path: vectors[path])

    _, report = trainer.train_all(
        artifact_dir=tmp_path / "candidate", test_session_ids=["a5", "a4", "b5"],
    )

    partitions = report["partition_session_ids"]
    assert "a5" in partitions["test"]
    assert "a5" not in partitions["train"]
    assert "a5" not in partitions["validation"]
    assert report["evaluation_only_sessions"] == ["a5"]
    manifest_row = next(row for row in json.loads(
        (tmp_path / "candidate" / "training_eligibility.json").read_text(encoding="utf-8")
    )["sessions"] if row["session_id"] == "a5")
    assert manifest_row["training_eligible"] is False
    assert manifest_row["evaluation_only"] is True


def test_readiness_lists_every_registered_identity_including_zero_samples(tmp_path, monkeypatch):
    records = _records({"person_a_01": ["a1", "a2", "a3", "a4"],
                        "person_d_02": ["m1", "m2", "m3", "m4"]})
    features = {key: np.ones(4, dtype=np.float32) for row in records
                for key in (row["face"], row["voice"])}
    monkeypatch.setattr(trainer, "list_users", lambda: {
        "person_a_01": {}, "person_d_02": {}, "person_c_01": {},
    })
    monkeypatch.setattr(trainer, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "face_features", lambda path: features[path])
    monkeypatch.setattr(trainer, "voice_features", lambda path: features[path])
    monkeypatch.setattr(trainer, "VOICE_AUDIT_ROOT", tmp_path / "no-audit")

    report = trainer.inspect_training_readiness()

    assert report["ready"] is False
    assert report["per_identity"]["person_c_01"]["valid_sessions"] == 0
    assert report["per_identity"]["person_c_01"]["ready"] is False
    assert set(report["per_identity"]) == {"person_a_01", "person_d_02", "person_c_01"}


def test_train_all_refuses_to_drop_a_registered_identity_before_writing_candidate(tmp_path, monkeypatch):
    records = _records({"person_a_01": ["a1", "a2", "a3", "a4"],
                        "person_d_02": ["m1", "m2", "m3", "m4"]})
    features = {key: np.ones(4, dtype=np.float32) for row in records
                for key in (row["face"], row["voice"])}
    monkeypatch.setattr(trainer, "list_users", lambda: {
        "person_a_01": {}, "person_d_02": {}, "person_c_01": {},
    })
    monkeypatch.setattr(trainer, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "face_features", lambda path: features[path])
    monkeypatch.setattr(trainer, "voice_features", lambda path: features[path])
    monkeypatch.setattr(trainer, "VOICE_AUDIT_ROOT", tmp_path / "no-audit")

    with pytest.raises(trainer.TrainingReadinessError, match="person_c_01"):
        trainer.train_all(artifact_dir=tmp_path / "candidate")

    assert not (tmp_path / "candidate" / "models.joblib").exists()


def test_live_candidate_comparison_supports_candidate_only_identity_without_fake_production_result():
    active = {"classes": ["person_a_01", "person_d_02", "person_e_01"]}
    candidate = {"classes": ["person_a_01", "person_d_02", "person_e_01", "person_c_01"]}
    calls = []

    def verifier(bundle, claimed_identity, *, mode, **_kwargs):
        calls.append((bundle, claimed_identity, mode))
        return {"verified": False, "status": "REJECTED", "stages": [],
                "rejection_reason": "test rejection"}

    result = live_evaluation.compare_live_inputs(
        active, candidate, "person_c_01", b"fresh-face", b"fresh-voice",
        consent_confirmed=True, verifier=verifier,
    )

    production = result["models"]["production"]["modes"]
    candidate_result = result["models"]["corrected_candidate"]["modes"]
    assert all(mode_result["status"] == "IDENTITY_NOT_ENROLLED"
               for mode_result in production.values())
    assert all(mode_result["status"] == "REJECTED" for mode_result in candidate_result.values())
    assert len(calls) == 4
    assert result["authenticated_session_created"] is False


def test_candidate_comparison_gate_accepts_four_or_more_dynamic_identities():
    classes = {"person_a_01", "person_d_02", "person_e_01", "person_c_01", "sama_01"}
    metrics = {
        "per_person_sessions": {identity: 6 for identity in classes},
        "label_overrides_applied": sorted(trainer.VERIFIED_CORRECTION_SESSION_IDS),
    }

    assert trainer.is_dynamic_candidate_comparable(
        metrics, {"classes": sorted(classes)},
        {"classes": ["person_a_01", "person_d_02", "person_e_01"]},
    )
    assert not trainer.is_dynamic_candidate_comparable(
        metrics, {"classes": ["person_a_01", "person_d_02", "person_e_01"]},
        {"classes": ["person_a_01", "person_d_02", "person_e_01"]},
    )

