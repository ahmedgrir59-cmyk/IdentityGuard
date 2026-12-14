import json
from pathlib import Path

import pytest

from biometric import training_intake
from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore
from biometric.admin_recovery import AdminRecoveryAuthenticator


IDENTITIES = ("person_a_01", "person_d_02", "person_e_01")
USERS = {identity: {"name": identity, "role": "Guest"} for identity in IDENTITIES}
FACE = b"\x89PNG\r\n\x1a\nsynthetic-face"
VOICE = b"RIFF\x00\x00\x00\x00WAVEsynthetic-voice"


def _collect(tmp_path, monkeypatch, *, identity="person_a_01", partition="train", **overrides):
    monkeypatch.setattr(training_intake, "DATA", tmp_path / "data")
    monkeypatch.setattr(training_intake, "list_users", lambda: USERS)
    values = {
        "face_bytes": FACE,
        "voice_bytes": VOICE,
        "partition": partition,
        "consent_confirmed": True,
        "consent_evidence_reference": "consent-form-2026-01",
        "owner_present_confirmed": True,
        "identity_authorization_method": "in_person_institution_id_checked",
        "identity_authorization_reference": "witness-log-2026-01",
        "collector_id": "collector-01",
    }
    values.update(overrides)
    return training_intake.collect_training_intake_sample(identity, **values)


def test_new_training_sample_is_quarantined_pending_and_never_authenticated(tmp_path, monkeypatch):
    saved = _collect(tmp_path, monkeypatch, partition="validation")
    sample_dir = tmp_path / "data" / "training_quarantine" / "person_a_01" / saved
    intake = json.loads((sample_dir / "intake.json").read_text(encoding="utf-8"))

    assert (sample_dir / "face.png").is_file()
    assert (sample_dir / "voice.wav").is_file()
    assert intake["identity_review_status"] == "PENDING_REVIEW"
    assert intake["quality_review_status"] == "PENDING_HUMAN_REVIEW"
    assert intake["training_eligible"] is False
    assert intake["intended_partition"] == "validation"
    assert intake["consent_evidence_reference"] == "consent-form-2026-01"
    assert intake["identity_authorization_reference"] == "witness-log-2026-01"
    assert intake["authenticated_session_created"] is False
    assert intake["permissions_granted"] is False
    assert training_intake.load_approved_training_intake() == []


def test_pipeline_training_collection_returns_no_session_or_access(tmp_path, monkeypatch):
    monkeypatch.setattr(training_intake, "DATA", tmp_path / "data")
    admin_users = {**USERS, "person_a_01": {"name": "Person_A", "role": "Admin"}}
    monkeypatch.setattr(training_intake, "list_users", lambda: admin_users)
    monkeypatch.setattr("biometric.pipeline.list_users", lambda: admin_users)
    session_store = VerifiedSessionStore(clock=lambda: 1000.0)
    admin_token = session_store.issue(
        person="person_a_01", mode="Hierarchical",
        dataset_source="Team Custom Dataset", model_revision="synthetic-model",
        fingerprint_status="NOT ENROLLED",
    )
    pipeline = BiometricCommandPipeline(
        session_store=session_store,
        audit_path=tmp_path / "audit.jsonl",
    )
    result = pipeline.collect_training_sample(
        "person_a_01", admin_token=admin_token, model_revision="synthetic-model",
        face_bytes=FACE, voice_bytes=VOICE,
        dataset_source="Team Custom Dataset", partition="train",
        consent_confirmed=True, consent_evidence_reference="consent-form-2026-01",
        owner_present_confirmed=True,
        identity_authorization_method="in_person_institution_id_checked",
        identity_authorization_reference="witness-log-2026-01",
        collector_id="collector-01",
    )
    assert result["status"] == "PENDING_REVIEW"
    assert result["training_eligible"] is False
    assert result["token"] is None
    assert result["session"] is None
    assert set(pipeline.sessions._records) == {admin_token}


def test_training_collection_requires_active_admin_and_never_saves_on_denial(tmp_path, monkeypatch):
    monkeypatch.setattr("biometric.pipeline.list_users", lambda: USERS)
    pipeline = BiometricCommandPipeline(
        session_store=VerifiedSessionStore(clock=lambda: 1000.0),
        audit_path=tmp_path / "audit.jsonl",
    )
    with pytest.raises(ValueError, match="Admin session"):
        pipeline.collect_training_sample(
            "person_a_01", admin_token=None, model_revision="synthetic-model",
            face_bytes=FACE, voice_bytes=VOICE,
            dataset_source="Team Custom Dataset", partition="train",
            consent_confirmed=True, consent_evidence_reference="consent-form-test",
            owner_present_confirmed=True,
            identity_authorization_method="in_person_institution_id_checked",
            identity_authorization_reference="witness-log-test",
            collector_id="collector-test",
        )
    assert not (tmp_path / "data" / "training_quarantine").exists()
    assert pipeline.sessions._records == {}


def test_remote_training_sample_requires_reviewed_documented_identity_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(training_intake, "DATA", tmp_path / "data")
    monkeypatch.setattr(training_intake, "list_users", lambda: USERS)
    sample_id = training_intake.collect_training_intake_sample(
        "person_a_01", face_bytes=FACE + b"remote", voice_bytes=VOICE + b"remote",
        partition="train", consent_confirmed=True,
        consent_evidence_reference="remote-consent-invite-123",
        owner_present_confirmed=False,
        identity_authorization_method="documented_institution_authorization",
        identity_authorization_reference="remote-identity-proof-123",
        collector_id="remote-submitter:person_a_01",
        remote_invitation_id="invite-123",
        remote_consent_timestamp_utc="2026-11-10T12:00:00+00:00",
    )
    assert training_intake.load_approved_training_intake() == []
    training_intake.record_training_intake_review(
        sample_id, identity_decision="APPROVED", quality_decision="APPROVED",
        identity_reviewer_id="identity-reviewer-remote",
        quality_reviewer_id="quality-reviewer-remote",
        identity_evidence_reference="documented-identity-proof-123",
        quality_review_notes="Synthetic remote fixture is clear and suitable.",
    )

    rows = training_intake.load_approved_training_intake()
    assert len(rows) == 1
    assert rows[0]["training_intake"]["remote_identity_authorization_status"] == "APPROVED"
    from biometric import trainer
    manifest = trainer.build_training_eligibility_manifest(
        rows, registered_users=USERS, voice_audit_path=tmp_path / "no-audit.json",
    )
    assert manifest["sessions"][0]["eligible"] is True
    assert manifest["sessions"][0]["source_provenance"]["remote_invitation_id"] == "invite-123"


def test_unprivileged_collection_stays_quarantined_and_requires_authenticated_admin_review(
        tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(training_intake, "DATA", data)
    admin_users = {**USERS, "person_a_01": {"name": "Person_A", "role": "Admin"}}
    monkeypatch.setattr(training_intake, "list_users", lambda: admin_users)
    monkeypatch.setattr("biometric.pipeline.list_users", lambda: admin_users)
    auth = AdminRecoveryAuthenticator(
        credential_path=tmp_path / "admin-recovery.json", clock=lambda: 1000.0,
    )
    pipeline = BiometricCommandPipeline(
        session_store=VerifiedSessionStore(clock=lambda: 1000.0),
        admin_recovery=auth, clock=lambda: 1000.0,
        audit_path=tmp_path / "audit.jsonl",
    )
    collected = pipeline.collect_training_sample_unprivileged(
        "person_a_01", face_bytes=FACE + b"unprivileged", voice_bytes=VOICE + b"unprivileged",
        dataset_source="Team Custom Dataset", partition="train",
        consent_confirmed=True, consent_evidence_reference="consent-2026-22",
        owner_present_confirmed=True,
        identity_authorization_method="in_person_institution_id_checked",
        identity_authorization_reference="witness-2026-22", collector_id="Person_A",
    )
    assert collected["status"] == "PENDING_REVIEW"
    assert collected["token"] is None and collected["session"] is None
    assert pipeline.sessions._records == {}
    with pytest.raises(ValueError, match="Admin session"):
        pipeline.review_training_intake_sample(
            None, collected["sample_id"], dataset_source="Team Custom Dataset",
            model_revision="synthetic-model", identity_decision="APPROVED",
            quality_decision="APPROVED", identity_reviewer_id="reviewer-1",
            quality_reviewer_id="reviewer-2", identity_evidence_reference="proof-22",
            quality_review_notes="Synthetic sample reviewed; clear and complete.",
        )

    code = auth.provision("person_a_01", registered_users=admin_users)
    recovery_token = pipeline.authenticate_admin_recovery("person_a_01", code)
    assert pipeline.get_admin_session(
        recovery_token, dataset_source="Team Custom Dataset", model_revision="synthetic-model",
    )["mode"] == "Admin Recovery"
    assert pipeline.get_session(
        recovery_token, dataset_source="Team Custom Dataset", model_revision="synthetic-model",
    ) is None
    with pytest.raises(ValueError, match="biometric Admin session"):
        pipeline.create_offline_command_package(
            recovery_token, "person_a_01", dataset_source="Team Custom Dataset",
            model_revision="synthetic-model",
        )
    media = pipeline.preview_training_intake_for_admin(
        recovery_token, collected["sample_id"], dataset_source="Team Custom Dataset",
        model_revision="synthetic-model",
    )
    assert media == {"face_bytes": FACE + b"unprivileged", "voice_bytes": VOICE + b"unprivileged"}
    review = pipeline.review_training_intake_sample(
        recovery_token, collected["sample_id"], dataset_source="Team Custom Dataset",
        model_revision="synthetic-model", identity_decision="APPROVED",
        quality_decision="APPROVED", identity_reviewer_id="identity-reviewer",
        quality_reviewer_id="quality-reviewer", identity_evidence_reference="proof-22",
        quality_review_notes="Synthetic sample reviewed; clear and complete.",
    )
    assert review["training_eligible"] is True
    assert len(training_intake.load_approved_training_intake()) == 1
    rows = pipeline.list_training_intake_for_admin(
        recovery_token, dataset_source="Team Custom Dataset", model_revision="synthetic-model",
    )
    assert rows[0]["review_status"] == "REVIEWED"
    with pytest.raises(ValueError, match="biometric Admin session"):
        pipeline._active_biometric_admin_session(
            recovery_token, dataset_source="Team Custom Dataset", model_revision="synthetic-model",
        )


@pytest.mark.parametrize(("field", "value", "message"), [
    ("consent_confirmed", False, "consent"),
    ("consent_evidence_reference", "", "consent evidence"),
    ("owner_present_confirmed", False, "owner"),
    ("identity_authorization_reference", "", "authorization evidence"),
    ("collector_id", "", "collector"),
    ("partition", "random", "partition"),
])
def test_collection_requires_consent_authorization_provenance_and_partition(
        tmp_path, monkeypatch, field, value, message):
    with pytest.raises(ValueError, match=message):
        _collect(tmp_path, monkeypatch, **{field: value})


def test_independent_review_is_required_before_sample_is_trainable(tmp_path, monkeypatch):
    saved = _collect(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="independent"):
        training_intake.record_training_intake_review(
            saved, identity_decision="APPROVED", quality_decision="APPROVED",
            identity_reviewer_id="collector-01", quality_reviewer_id="quality-02",
            identity_evidence_reference="identity-check-1",
            quality_review_notes="Clear paired samples.",
        )
    with pytest.raises(ValueError, match="distinct"):
        training_intake.record_training_intake_review(
            saved, identity_decision="APPROVED", quality_decision="APPROVED",
            identity_reviewer_id="reviewer-01", quality_reviewer_id="reviewer-01",
            identity_evidence_reference="identity-check-1",
            quality_review_notes="Clear paired samples.",
        )


def test_approved_sample_carries_reviews_and_fixed_partition_into_training_view(
        tmp_path, monkeypatch):
    saved = _collect(tmp_path, monkeypatch, partition="holdout")
    training_intake.record_training_intake_review(
        saved, identity_decision="APPROVED", quality_decision="APPROVED",
        identity_reviewer_id="identity-reviewer-01",
        quality_reviewer_id="quality-reviewer-01",
        identity_evidence_reference="identity-check-1",
        quality_review_notes="Single face, readable image, clear speech.",
    )
    rows = training_intake.load_approved_training_intake()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == saved
    assert row["person"] == "person_a_01"
    assert row["training_partition"] == "holdout"
    assert row["training_intake"]["identity_reviewer_id"] == "identity-reviewer-01"
    assert row["training_intake"]["quality_reviewer_id"] == "quality-reviewer-01"
    assert row["quality_review_status"] == "APPROVED"


def test_rejected_or_tampered_sample_never_enters_approved_training_view(tmp_path, monkeypatch):
    rejected = _collect(tmp_path, monkeypatch, partition="train")
    training_intake.record_training_intake_review(
        rejected, identity_decision="APPROVED", quality_decision="REJECTED",
        identity_reviewer_id="identity-reviewer-01",
        quality_reviewer_id="quality-reviewer-01",
        identity_evidence_reference="identity-check-1",
        quality_review_notes="Voice clip is clipped and unclear.",
    )
    assert training_intake.load_approved_training_intake() == []

    approved = _collect(
        tmp_path, monkeypatch, identity="person_d_02", partition="train",
        face_bytes=FACE + b"different-synthetic-face",
        voice_bytes=VOICE + b"different-synthetic-voice",
    )
    training_intake.record_training_intake_review(
        approved, identity_decision="APPROVED", quality_decision="APPROVED",
        identity_reviewer_id="identity-reviewer-02",
        quality_reviewer_id="quality-reviewer-02",
        identity_evidence_reference="identity-check-2",
        quality_review_notes="Both modalities are usable.",
    )
    path = tmp_path / "data" / "training_quarantine" / "person_d_02" / approved / "voice.wav"
    path.write_bytes(VOICE + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        training_intake.load_approved_training_intake()


def test_fresh_holdout_manifest_is_complete_and_samples_cannot_be_reused(
        tmp_path, monkeypatch):
    monkeypatch.setattr(training_intake, "DATA", tmp_path / "data")
    monkeypatch.setattr(training_intake, "list_users", lambda: USERS)
    for identity in IDENTITIES:
        for index in range(3):
            suffix = f"{identity}-{index}".encode("ascii")
            sample_id = _collect(
                tmp_path, monkeypatch, identity=identity, partition="holdout",
                face_bytes=b"\x89PNG\r\n\x1a\n" + suffix,
                voice_bytes=b"RIFF\x00\x00\x00\x00WAVE" + suffix,
                collector_id=f"collector-{identity}-{index}",
            )
            training_intake.record_training_intake_review(
                sample_id, identity_decision="APPROVED", quality_decision="APPROVED",
                identity_reviewer_id=f"identity-{identity}-{index}",
                quality_reviewer_id=f"quality-{identity}-{index}",
                identity_evidence_reference=f"identity-proof-{identity}-{index}",
                quality_review_notes="Synthetic holdout sample passes review.",
            )

    manifest_path = training_intake.create_fresh_holdout_manifest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["partition"] == "holdout"
    assert manifest["sample_counts"] == {identity: 3 for identity in sorted(IDENTITIES)}
    assert len(manifest["samples"]) == 9
    assert len(manifest["mismatched_trials"]) == 54
    assert all((manifest_path.parent / row["face_path"]).is_file()
               and (manifest_path.parent / row["voice_path"]).is_file()
               for row in manifest["samples"])
    with pytest.raises(ValueError, match="already assigned"):
        training_intake.create_fresh_holdout_manifest()


def _legacy_fixture(tmp_path, monkeypatch, *, partition="train", quality_flags=None):
    data = tmp_path / "data"
    artifacts = tmp_path / "artifacts"
    candidate = artifacts / "team_candidates" / "candidate_staged_synthetic"
    evidence = artifacts / "private_review_evidence" / "recovered_synthetic"
    session_id = "a1b2c3d4e5f6"
    source_dir = data / "sessions" / "person_a_01" / session_id
    source_dir.mkdir(parents=True)
    evidence.mkdir(parents=True)
    face = b"\x89PNG\r\n\x1a\nlegacy-synthetic-face"
    voice = b"RIFF\x00\x00\x00\x00WAVElegacy-synthetic-voice"
    (source_dir / "face.png").write_bytes(face)
    (source_dir / "voice.wav").write_bytes(voice)
    (source_dir / "session.json").write_text(
        json.dumps({"id": session_id, "created_utc": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    (candidate / "metrics.json").parent.mkdir(parents=True)
    (candidate / "metrics.json").write_text(json.dumps({
        "partition_session_ids": {
            "train": [session_id] if partition == "train" else [],
            "validation": [session_id] if partition == "validation" else [],
            "test": [session_id] if partition == "test" else [],
        },
    }), encoding="utf-8")
    (evidence / "face_review_decisions.json").write_text(json.dumps({
        "decisions": [{
            "session_id": session_id,
            "identity_id": "person_a_01",
            "decision": "Needs further review",
        }],
    }), encoding="utf-8")
    (evidence / "voice_review_decisions.json").write_text(json.dumps({
        "decisions": [],
    }), encoding="utf-8")
    (evidence / "remaining_voice_label_audit_decisions.json").write_text(json.dumps({
        "decisions": [{
            "session_id": session_id,
            "registered_identity_id": "person_a_01",
            "reviewed_voice_speaker": "person_a_01",
            "voice_review_status": "identified",
            "quality_flags": quality_flags or [],
        }],
    }), encoding="utf-8")
    hashes = {
        name: training_intake.hashlib.sha256((evidence / name).read_bytes()).hexdigest()
        for name in training_intake.LEGACY_REVIEW_SHA256
    }
    (data / "session_identity_overrides.json").write_text(json.dumps({
        "format": "identityguard-session-label-overrides-v1",
        "source_reviews": {
            "face": {"sha256": hashes["face_review_decisions.json"]},
            "voice": {"sha256": hashes["voice_review_decisions.json"]},
        },
        "overrides": [],
        "quality_review": [{
            "session_id": session_id,
            "identity_id": "person_a_01",
            "quality_status": "PENDING_HUMAN_REVIEW",
        }],
    }), encoding="utf-8")
    monkeypatch.setattr(training_intake, "DATA", data)
    monkeypatch.setattr(training_intake, "ARTIFACTS", artifacts)
    monkeypatch.setattr(training_intake, "list_users", lambda: USERS)
    monkeypatch.setattr(training_intake, "sessions", lambda: [{
        "id": session_id,
        "person": "person_a_01",
        "stored_person": "person_a_01",
        "label_override_applied": False,
        "quality_review_status": "PENDING_HUMAN_REVIEW",
        "face": source_dir / "face.png",
        "voice": source_dir / "voice.wav",
    }])
    monkeypatch.setattr(training_intake, "LEGACY_REVIEW_SHA256", hashes)
    return session_id, source_dir, candidate, evidence


def test_legacy_import_is_quarantined_pending_and_keeps_source_unchanged(tmp_path, monkeypatch):
    session_id, source_dir, candidate, _evidence = _legacy_fixture(tmp_path, monkeypatch)
    original_face = (source_dir / "face.png").read_bytes()
    original_voice = (source_dir / "voice.wav").read_bytes()

    imported_id = training_intake.import_legacy_training_session(
        session_id, candidate_id=candidate.name,
        consent_confirmed=True, consent_evidence_reference="consent-record-42",
        owner_present_confirmed=True,
        identity_authorization_method="documented_institution_authorization",
        identity_authorization_reference="authorization-record-42",
        collector_id="collector-42", source_provenance_reference="collection-log-42",
    )

    assert imported_id == session_id
    sample_dir = tmp_path / "data" / "training_quarantine" / "person_a_01" / session_id
    intake = json.loads((sample_dir / "intake.json").read_text(encoding="utf-8"))
    assert intake["source_kind"] == "legacy_session"
    assert intake["legacy_source_partition"] == "train"
    assert intake["identity_review_status"] == "PENDING_REVIEW"
    assert intake["quality_review_status"] == "PENDING_HUMAN_REVIEW"
    assert intake["training_eligible"] is False
    assert (sample_dir / "face.png").read_bytes() == original_face
    assert (sample_dir / "voice.wav").read_bytes() == original_voice
    assert (source_dir / "face.png").read_bytes() == original_face
    assert (source_dir / "voice.wav").read_bytes() == original_voice
    assert training_intake.load_approved_training_intake() == []

    training_intake.record_training_intake_review(
        session_id, identity_decision="APPROVED", quality_decision="APPROVED",
        identity_reviewer_id="identity-reviewer-42",
        quality_reviewer_id="quality-reviewer-42",
        identity_evidence_reference="face-review-42",
        quality_review_notes="Synthetic fixture is clear and suitable.",
    )
    loaded = training_intake.load_approved_training_intake()
    assert len(loaded) == 1
    assert loaded[0]["training_partition"] == "train"
    assert training_intake.load_approved_training_intake(partitions={"validation"}) == []
    with pytest.raises(ValueError, match="partition filter"):
        training_intake.load_approved_training_intake(partitions={"holdout", "unknown"})
    assert loaded[0]["training_intake"]["legacy_source_session_id"] == session_id
    from biometric import trainer
    manifest = trainer.build_training_eligibility_manifest(
        loaded, registered_users=USERS, voice_audit_path=tmp_path / "no-audit.json",
    )
    manifest_row = manifest["sessions"][0]
    assert manifest_row["eligible"] is True
    assert manifest_row["source_provenance"]["legacy_source_session_id"] == session_id
    assert manifest_row["source_provenance"]["legacy_source_partition"] == "train"


@pytest.mark.parametrize(("partition", "flags", "message"), [
    ("test", [], "train or validation"),
    ("train", ["unsuitable"], "Quality-flagged"),
    ("train", ["noisy"], "Quality-flagged"),
])
def test_legacy_import_rejects_test_or_flagged_sessions(
        tmp_path, monkeypatch, partition, flags, message):
    session_id, _source_dir, candidate, _evidence = _legacy_fixture(
        tmp_path, monkeypatch, partition=partition, quality_flags=flags,
    )
    with pytest.raises(ValueError, match=message):
        training_intake.import_legacy_training_session(
            session_id, candidate_id=candidate.name,
            consent_confirmed=True, consent_evidence_reference="consent-record-42",
            owner_present_confirmed=True,
            identity_authorization_method="documented_institution_authorization",
            identity_authorization_reference="authorization-record-42",
            collector_id="collector-42", source_provenance_reference="collection-log-42",
        )


def test_legacy_import_requires_consent_and_review_evidence_integrity(tmp_path, monkeypatch):
    session_id, _source_dir, candidate, evidence = _legacy_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="consent"):
        training_intake.import_legacy_training_session(
            session_id, candidate_id=candidate.name,
            consent_confirmed=False, consent_evidence_reference="consent-record-42",
            owner_present_confirmed=True,
            identity_authorization_method="documented_institution_authorization",
            identity_authorization_reference="authorization-record-42",
            collector_id="collector-42", source_provenance_reference="collection-log-42",
        )
    (evidence / "face_review_decisions.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        training_intake.import_legacy_training_session(
            session_id, candidate_id=candidate.name,
            consent_confirmed=True, consent_evidence_reference="consent-record-42",
            owner_present_confirmed=True,
            identity_authorization_method="documented_institution_authorization",
            identity_authorization_reference="authorization-record-42",
            collector_id="collector-42", source_provenance_reference="collection-log-42",
        )
