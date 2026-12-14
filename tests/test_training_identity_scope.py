import json

import numpy as np
import pytest

from biometric import trainer


OFFICIAL_IDENTITIES = ("person_a_01", "person_b_04", "person_c_03")
ALL_IDENTITIES = OFFICIAL_IDENTITIES + ("person_e_01", "person_d_02")


def _synthetic_records(per_identity=10):
    rng = np.random.default_rng(812)
    records = []
    features = {"face": {}, "voice": {}}
    partitions = {"train": [], "validation": [], "holdout": []}
    for identity_index, identity in enumerate(ALL_IDENTITIES):
        for sample_index in range(per_identity):
            session_id = f"synthetic-{identity}-{sample_index:02d}"
            face_key = f"face-{session_id}"
            voice_key = f"voice-{session_id}"
            features["face"][face_key] = (
                np.full(28, identity_index * 8, dtype=np.float32)
                + rng.normal(0, 0.15, 28).astype(np.float32)
            )
            features["voice"][voice_key] = (
                np.full(30, identity_index * 6, dtype=np.float32)
                + rng.normal(0, 0.15, 30).astype(np.float32)
            )
            records.append({
                "id": session_id,
                "person": identity,
                "face": face_key,
                "voice": voice_key,
                "training_partition": (
                    "train" if sample_index < 4 else
                    "validation" if sample_index < 7 else "holdout"
                ),
            })
            if sample_index < 4:
                partitions["train"].append(session_id)
            elif sample_index < 7:
                partitions["validation"].append(session_id)
            else:
                partitions["holdout"].append(session_id)
    return records, features, partitions


def _patch_synthetic_inputs(monkeypatch, tmp_path, records, features):
    users = {identity: {"role": "Guest"} for identity in ALL_IDENTITIES}
    monkeypatch.setattr(trainer, "list_users", lambda: users)
    monkeypatch.setattr(trainer, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "face_features", features["face"].__getitem__)
    monkeypatch.setattr(trainer, "voice_features", features["voice"].__getitem__)
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(trainer, "VOICE_AUDIT_ROOT", tmp_path / "no-voice-audit")
    return users


def _official_reviewed_inputs(records, partitions):
    selected = [row for row in records if row["person"] in OFFICIAL_IDENTITIES]
    selected_ids = {row["id"] for row in selected}
    scoped_partitions = {
        name: [session_id for session_id in partitions[name] if session_id in selected_ids]
        for name in ("train", "validation", "holdout")
    }
    approvals = []
    events = []
    assignment = {
        session_id: name for name, values in scoped_partitions.items() for session_id in values
    }
    for row in selected:
        session_id = row["id"]
        row["consent_confirmed"] = True
        approvals.append({
            "session_id": session_id, "identity_id": row["person"],
            "consent_confirmed": True, "consent_scope": "training_and_evaluation",
            "consent_evidence_reference": f"synthetic-consent:{session_id}",
            "consent_verification_status": "APPROVED",
            "consent_reviewer_id": "synthetic-consent-reviewer",
            "owner_present_confirmed": True,
            "identity_authorization_reference": f"synthetic-auth:{session_id}",
            "identity_evidence_reference": f"synthetic-identity:{session_id}",
            "identity_decision": "APPROVED", "identity_review_status": "APPROVED",
            "quality_decision": "APPROVED", "quality_review_status": "APPROVED",
            "collector_id": "synthetic-collector",
            "identity_reviewer_id": "synthetic-identity-reviewer",
            "quality_reviewer_id": "synthetic-quality-reviewer",
            "quality_review_notes": "Synthetic fixture reviewed for tests.",
            "intended_partition": assignment[session_id],
        })
        events.append({"session_id": session_id, "event_id": f"event-{session_id}"})
    approval_manifest = {
        "format": trainer.OFFICIAL_SESSION_APPROVAL_FORMAT,
        "owner_reviewed": True, "reviewer_id": "synthetic-owner-reviewer",
        "review_evidence_reference": "synthetic-approval-fixture", "sessions": approvals,
    }
    event_manifest = {
        "format": trainer.RECORDING_EVENT_MANIFEST_FORMAT,
        "owner_reviewed": True, "reviewer_id": "synthetic-owner-reviewer",
        "review_evidence_reference": "synthetic-event-fixture", "events": events,
    }
    return selected, scoped_partitions, approval_manifest, event_manifest


def test_official_candidate_uses_exact_scope_through_readiness_and_training(
        tmp_path, monkeypatch):
    records, features, partitions = _synthetic_records()
    users = _patch_synthetic_inputs(monkeypatch, tmp_path, records, features)
    selected, scoped_partitions, approval_manifest, event_manifest = _official_reviewed_inputs(
        records, partitions,
    )
    users_before = {identity: profile.copy() for identity, profile in users.items()}
    pointer = trainer.ARTIFACTS / "active_team_model.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text('{"active_candidate":"historical"}', encoding="utf-8")
    pointer_before = pointer.read_bytes()
    readiness_calls = []
    actual_inspector = trainer.inspect_training_readiness

    def inspect_spy(*, records=None, registered_users=None, identity_scope=None,
                    **kwargs):
        readiness_calls.append((identity_scope, tuple(registered_users)))
        return actual_inspector(
            records=records, registered_users=registered_users,
            identity_scope=identity_scope, **kwargs,
        )

    monkeypatch.setattr(trainer, "inspect_training_readiness", inspect_spy)
    target = trainer.ARTIFACTS / "team_candidates" / "synthetic-candidate"
    bundle, report = trainer.train_official_team_candidate(
        artifact_dir=target, records=selected,
        partition_session_ids=scoped_partitions,
        approved_session_ids=[row["id"] for row in selected],
        session_approval_manifest=approval_manifest,
        recording_event_manifest=event_manifest,
    )

    assert trainer.OFFICIAL_TEAM_IDENTITIES == OFFICIAL_IDENTITIES
    assert readiness_calls == [(OFFICIAL_IDENTITIES, OFFICIAL_IDENTITIES)]
    assert bundle["classes"] == list(OFFICIAL_IDENTITIES)
    assert report["identity_scope"] == list(OFFICIAL_IDENTITIES)
    assert report["per_person_sessions"] == {identity: 10 for identity in OFFICIAL_IDENTITIES}
    manifest = json.loads(
        (target / report["training_eligibility_manifest"]).read_text(encoding="utf-8")
    )
    assert set(manifest["registered_identities"]) == set(OFFICIAL_IDENTITIES)
    assert {row["identity_id"] for row in manifest["sessions"]} == set(OFFICIAL_IDENTITIES)
    scoped_ids = set().union(*(
        set(report["partition_session_ids"][name])
        for name in ("train", "validation", "test")
    ))
    assert len(scoped_ids) == 30
    assert all("person_e_01" not in session_id and "person_d_02" not in session_id
               for session_id in scoped_ids)
    assert set(users) == set(ALL_IDENTITIES)
    assert users == users_before
    assert pointer.read_bytes() == pointer_before
    assert (target / "metrics.json").is_file()
    assert (target / "models.joblib").is_file()


def test_official_candidate_refuses_to_fall_back_to_the_normal_session_inventory(
        tmp_path, monkeypatch):
    records, features, _ = _synthetic_records()
    _patch_synthetic_inputs(monkeypatch, tmp_path, records, features)

    with pytest.raises(ValueError, match="explicit session allowlist"):
        trainer.train_official_team_candidate()
    assert trainer.team_candidate_dirs() == []


def test_readiness_scope_filters_records_but_default_still_uses_all_users(
        tmp_path, monkeypatch):
    records, features, _ = _synthetic_records(per_identity=4)
    _patch_synthetic_inputs(monkeypatch, tmp_path, records, features)

    full_report = trainer.inspect_training_readiness()
    scoped_report = trainer.inspect_training_readiness(
        identity_scope=OFFICIAL_IDENTITIES,
    )

    assert set(full_report["per_identity"]) == set(ALL_IDENTITIES)
    assert set(scoped_report["per_identity"]) == set(OFFICIAL_IDENTITIES)
    assert set(scoped_report["eligibility_manifest"]["registered_identities"]) == set(
        OFFICIAL_IDENTITIES
    )
    assert {row["person"] for row in scoped_report["_extracted_records"]} == set(
        OFFICIAL_IDENTITIES
    )


def test_unscoped_train_all_keeps_its_historical_readiness_call(
        tmp_path, monkeypatch):
    received = []

    class StopAfterReadiness(Exception):
        pass

    def capture(**kwargs):
        received.append(kwargs)
        raise StopAfterReadiness

    monkeypatch.setattr(trainer, "inspect_training_readiness", capture)
    target = tmp_path / "historical-output"

    with pytest.raises(StopAfterReadiness):
        trainer.train_all(artifact_dir=target)

    assert received == [{"evaluation_session_ids": ()}]
    assert not target.exists()


def test_unscoped_candidate_keeps_all_registered_classes_and_report_schema(
        tmp_path, monkeypatch):
    records, features, partitions = _synthetic_records()
    _patch_synthetic_inputs(monkeypatch, tmp_path, records, features)

    bundle, report = trainer.train_all(
        artifact_dir=tmp_path / "historical-candidate",
        records=records, partition_session_ids=partitions,
    )

    assert bundle["classes"] == sorted(ALL_IDENTITIES)
    assert "identity_scope" not in report


@pytest.mark.parametrize("invalid_scope", [
    (),
    ("person_a_01", "person_a_01"),
    ("person_a_01", "unknown_person"),
    "person_a_01",
])
def test_invalid_scope_fails_before_reserving_or_writing_candidate(
        tmp_path, monkeypatch, invalid_scope):
    users = {identity: {"role": "Guest"} for identity in ALL_IDENTITIES}
    monkeypatch.setattr(trainer, "list_users", lambda: users)
    target = tmp_path / "candidate"

    with pytest.raises(ValueError, match="identity scope"):
        trainer.train_all(identity_scope=invalid_scope, artifact_dir=target)

    assert not target.exists()


@pytest.mark.parametrize("invalid_scope", [
    (),
    ("person_a_01", "person_a_01"),
    "person_a_01",
    (" person_a_01",),
])
def test_malformed_scope_fails_before_reading_storage(
        tmp_path, monkeypatch, invalid_scope):
    def unexpected_storage_access():
        pytest.fail("Malformed scope must be rejected before storage access.")

    monkeypatch.setattr(trainer, "list_users", unexpected_storage_access)
    monkeypatch.setattr(trainer, "sessions", unexpected_storage_access)

    with pytest.raises(ValueError, match="identity scope"):
        trainer.train_all(identity_scope=invalid_scope,
                          artifact_dir=tmp_path / "candidate")
    with pytest.raises(ValueError, match="identity scope"):
        trainer.inspect_training_readiness(identity_scope=invalid_scope)


def test_scoped_training_keeps_the_existing_explicit_partition_minimums(
        tmp_path, monkeypatch):
    records, features, _ = _synthetic_records(per_identity=9)
    _patch_synthetic_inputs(monkeypatch, tmp_path, records, features)
    partitions = {"train": [], "validation": [], "holdout": []}
    for row in records:
        if row["person"] not in OFFICIAL_IDENTITIES:
            continue
        number = int(row["id"].rsplit("-", 1)[1])
        partitions[
            "train" if number < 4 else "validation" if number < 7 else "holdout"
        ].append(row["id"])
    target = tmp_path / "candidate"
    selected, _, approval_manifest, event_manifest = _official_reviewed_inputs(
        records, partitions,
    )

    with pytest.raises(ValueError, match="at least 3 samples in the holdout"):
        trainer.train_official_team_candidate(
            artifact_dir=target, records=selected,
            partition_session_ids=partitions,
            approved_session_ids=[row["id"] for row in selected],
            session_approval_manifest=approval_manifest,
            recording_event_manifest=event_manifest,
        )

    assert not target.exists()


def test_three_identity_candidate_remains_blocked_by_existing_five_user_activation_gate(
        tmp_path, monkeypatch):
    users = {identity: {"role": "Guest"} for identity in ALL_IDENTITIES}
    monkeypatch.setattr(trainer, "list_users", lambda: users)
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "artifacts")
    pointer = trainer.ARTIFACTS / "active_team_model.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text('{"active_candidate":"historical"}', encoding="utf-8")
    pointer_before = pointer.read_bytes()
    monkeypatch.setattr(
        trainer, "_validated_candidate_evidence",
        lambda *args, **kwargs: (
            {
                "per_person_sessions": {identity: 10 for identity in OFFICIAL_IDENTITIES},
                "test_sessions_per_identity": {
                    identity: 3 for identity in OFFICIAL_IDENTITIES
                },
            },
            {"classes": list(OFFICIAL_IDENTITIES)}, None,
        ),
    )

    with pytest.raises(ValueError, match="identities do not match the current registry"):
        trainer.activate_team_candidate(
            tmp_path / "synthetic-candidate", explicit_approval=True,
        )

    assert pointer.read_bytes() == pointer_before
