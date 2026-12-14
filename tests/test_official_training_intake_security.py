import json

import pytest

from biometric import store, trainer


OFFICIAL = ("person_a_01", "person_b_04", "person_c_03")


def _approved_inputs():
    records = []
    partitions = {"train": [], "validation": [], "holdout": []}
    approvals = []
    events = []
    for identity in OFFICIAL:
        for index, partition in enumerate(("train", "train", "train", "train",
                                            "validation", "validation", "validation",
                                            "holdout", "holdout", "holdout")):
            session_id = f"{identity}-session-{index}"
            record = {
                "id": session_id, "person": identity, "stored_person": identity,
                "label_override_applied": False,
                "consent_confirmed": True,
                "face": f"synthetic-face:{session_id}",
                "voice": f"synthetic-voice:{session_id}",
            }
            records.append(record)
            partitions[partition].append(session_id)
            approvals.append({
                "session_id": session_id, "identity_id": identity,
                "consent_confirmed": True,
                "consent_scope": "training_and_evaluation",
                "consent_evidence_reference": f"synthetic-consent:{session_id}",
                "consent_verification_status": "APPROVED",
                "consent_reviewer_id": "synthetic-consent-reviewer",
                "owner_present_confirmed": True,
                "identity_authorization_method": "in_person_institution_id_checked",
                "identity_authorization_reference": f"synthetic-auth:{session_id}",
                "identity_evidence_reference": f"synthetic-identity:{session_id}",
                "identity_decision": "APPROVED", "identity_review_status": "APPROVED",
                "quality_decision": "APPROVED", "quality_review_status": "APPROVED",
                "collector_id": "synthetic-collector",
                "identity_reviewer_id": "synthetic-identity-reviewer",
                "quality_reviewer_id": "synthetic-quality-reviewer",
                "quality_review_notes": "Synthetic fixture reviewed for test coverage.",
                "intended_partition": partition,
            })
            events.append({
                "session_id": session_id, "event_id": f"reviewed-event-{session_id}",
            })
    approval_manifest = {
        "format": trainer.OFFICIAL_SESSION_APPROVAL_FORMAT,
        "owner_reviewed": True, "reviewer_id": "synthetic-owner-reviewer",
        "review_evidence_reference": "synthetic-approval-manifest",
        "sessions": approvals,
    }
    event_manifest = {
        "format": trainer.RECORDING_EVENT_MANIFEST_FORMAT,
        "owner_reviewed": True, "reviewer_id": "synthetic-owner-reviewer",
        "review_evidence_reference": "synthetic-event-manifest",
        "events": events,
    }
    return records, partitions, approval_manifest, event_manifest


def _prepare(records=None, partitions=None, approval=None, events=None,
             approved_ids=None, canonical=None):
    defaults = _approved_inputs()
    records = defaults[0] if records is None else records
    partitions = defaults[1] if partitions is None else partitions
    approval = defaults[2] if approval is None else approval
    events = defaults[3] if events is None else events
    approved_ids = ([row["id"] for row in records if row["person"] in OFFICIAL]
                    if approved_ids is None else approved_ids)
    canonical = records if canonical is None else canonical
    return trainer.validate_official_training_inputs(
        canonical_records=canonical, records=records,
        approved_session_ids=approved_ids,
        session_approval_manifest=approval,
        recording_event_manifest=events,
        partition_session_ids=partitions,
    )


def test_official_intake_includes_only_explicitly_approved_sessions():
    selected, groups = _prepare()
    assert len(selected) == 30
    assert {row["person"] for row in selected} == set(OFFICIAL)
    assert set(groups) == {row["id"] for row in selected}
    assert all(row["training_intake"]["consent_confirmed"] is True for row in selected)


def test_unapproved_historical_sessions_cannot_enter_official_selection():
    records, partitions, approval, events = _approved_inputs()
    historical = [{
        "id": f"person_a-historical-no-consent-{index}", "person": "person_a_01",
        "stored_person": "person_a_01", "label_override_applied": False,
        "face": f"synthetic-historical-face-{index}",
        "voice": f"synthetic-historical-voice-{index}",
    } for index in range(6)]
    canonical = records + historical
    selected, _ = _prepare(records, partitions, approval, events, canonical=canonical)
    assert not ({row["id"] for row in historical} & {row["id"] for row in selected})
    with pytest.raises(ValueError, match="allowlist|approval|event"):
        _prepare(records, partitions, approval, events,
                 approved_ids=[row["id"] for row in records]
                 + [row["id"] for row in historical],
                 canonical=canonical)


def test_undocumented_consent_needs_separate_independent_evidence():
    records, partitions, approval, events = _approved_inputs()
    records[0].pop("consent_confirmed")
    approved_ids = [row["id"] for row in records]
    with pytest.raises(ValueError, match="independent evidence"):
        _prepare(records, partitions, approval, events, approved_ids=approved_ids)
    approval["sessions"][0]["independent_consent_evidence_verified"] = True
    approval["sessions"][0]["independent_consent_evidence_reference"] = "reviewed-legacy-consent-proof"
    selected, _ = _prepare(records, partitions, approval, events, approved_ids=approved_ids)
    assert len(selected) == len(records)


@pytest.mark.parametrize("field,value", [
    ("consent_confirmed", False),
    ("consent_confirmed", None),
    ("consent_scope", "unknown"),
    ("consent_evidence_reference", ""),
    ("consent_verification_status", "PENDING"),
])
def test_official_intake_rejects_unverified_consent(field, value):
    records, partitions, approval, events = _approved_inputs()
    approval["sessions"][0][field] = value
    with pytest.raises(ValueError, match="consent|approval"):
        _prepare(records, partitions, approval, events)


def test_official_intake_rejects_missing_allowlist_before_storage_or_extraction(
        monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Missing allowlist must fail before storage or feature extraction.")

    monkeypatch.setattr(trainer, "sessions", forbidden)
    monkeypatch.setattr(trainer, "face_features", forbidden)
    with pytest.raises(ValueError, match="allowlist"):
        trainer.train_official_team_candidate(artifact_dir=tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()


@pytest.mark.parametrize("approved_ids", [
    [], ["person_a_01-session-0", "person_a_01-session-0"], ["nonexistent-session"],
])
def test_official_intake_rejects_empty_duplicate_or_unknown_session_ids(approved_ids):
    with pytest.raises(ValueError, match="session|allowlist|approved"):
        _prepare(approved_ids=approved_ids)


@pytest.mark.parametrize("corrected_identity", ["person_e_01", "person_d_02"])
def test_official_intake_checks_corrected_identity_ownership(corrected_identity):
    records, partitions, approval, events = _approved_inputs()
    records[0]["person"] = corrected_identity
    records[0]["stored_person"] = "person_a_01"
    records[0]["label_override_applied"] = True
    approval["sessions"][0]["identity_id"] = "person_a_01"
    approved_ids = [session_id for values in partitions.values() for session_id in values]
    with pytest.raises(ValueError, match="identity|ownership|corrected"):
        _prepare(records, partitions, approval, events, approved_ids=approved_ids)


def test_caller_records_cannot_relabel_or_change_paths_from_canonical_inventory():
    records, partitions, approval, events = _approved_inputs()
    canonical = [dict(row) for row in records]
    records[0] = {
        **records[0], "person": "person_c_03", "face": "other-path",
        "fingerprint": "other-fingerprint-path", "fingerprint_label": "left_thumb",
    }
    canonical[0]["fingerprint"] = "canonical-fingerprint-path"
    canonical[0]["fingerprint_label"] = "left_index"
    with pytest.raises(ValueError, match="canonical|identity|path"):
        _prepare(records, partitions, approval, events, canonical=canonical)


def test_caller_fingerprint_metadata_must_match_canonical_storage():
    records, partitions, approval, events = _approved_inputs()
    canonical = [dict(row) for row in records]
    canonical[0]["fingerprint"] = "canonical-fingerprint-path"
    records[0] = {**records[0], "fingerprint": "attacker-selected-fingerprint-path"}
    with pytest.raises(ValueError, match="canonical|fingerprint"):
        _prepare(records, partitions, approval, events, canonical=canonical)


def test_event_groups_must_be_disjoint_across_partitions():
    records, partitions, approval, events = _approved_inputs()
    events["events"][4]["event_id"] = events["events"][0]["event_id"]
    with pytest.raises(ValueError, match="event|sitting|overlap"):
        _prepare(records, partitions, approval, events)


def test_event_disjoint_partitions_are_returned_for_all_approved_sessions():
    selected, groups = _prepare()
    partitions = {"train": [], "validation": [], "holdout": []}
    for row in selected:
        index = int(row["id"].rsplit("-", 1)[1])
        partitions["train" if index < 4 else "validation" if index < 7 else "holdout"].append(row["id"])
    trainer.validate_recording_event_partitions(partitions, groups)


def test_store_exposes_existing_consent_metadata_without_mutating_it(tmp_path, monkeypatch):
    data = tmp_path / "data"
    folder = data / "sessions" / "person_a_01" / "synthetic-session"
    folder.mkdir(parents=True)
    (folder / "face.png").write_bytes(b"synthetic placeholder")
    (folder / "voice.wav").write_bytes(b"synthetic placeholder")
    metadata = {
        "id": "synthetic-session", "consent_confirmed": True,
        "enrollment_type": "synthetic_fixture",
    }
    (folder / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(store, "DATA", data)
    monkeypatch.setattr(store, "init_storage", lambda: None)
    monkeypatch.setattr(store, "list_users", lambda: {"person_a_01": {"role": "Guest"}})

    rows = store.sessions()
    assert rows[0]["consent_confirmed"] is True
    assert rows[0]["enrollment_type"] == "synthetic_fixture"
    assert rows[0]["consent_scope"] is None


def test_missing_or_unreviewed_event_mapping_fails_closed():
    records, partitions, approval, events = _approved_inputs()
    events["owner_reviewed"] = False
    with pytest.raises(ValueError, match="event|review"):
        _prepare(records, partitions, approval, events)


def test_invalid_approval_stops_before_feature_extraction_or_candidate_write(
        monkeypatch, tmp_path):
    records, partitions, approval, events = _approved_inputs()
    approval["sessions"][0]["consent_confirmed"] = False
    users = {identity: {"role": "Guest"} for identity in OFFICIAL}
    monkeypatch.setattr(trainer, "list_users", lambda: users)
    monkeypatch.setattr(trainer, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "face_features", lambda *_: pytest.fail("features must not run"))
    target = tmp_path / "blocked-candidate"
    with pytest.raises(ValueError, match="consent"):
        trainer.train_official_team_candidate(
            artifact_dir=target, approved_session_ids=[row["id"] for row in records],
            session_approval_manifest=approval, recording_event_manifest=events,
            partition_session_ids=partitions,
        )
    assert not target.exists()



