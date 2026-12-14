import json
from pathlib import Path
from unittest.mock import patch

from biometric import store


def test_reviewed_label_override_changes_training_view_without_touching_original_session(tmp_path):
    root = tmp_path / "data"
    session = root / "sessions" / "person_a_01" / "session-001"
    session.mkdir(parents=True)
    face, voice = session / "face.png", session / "voice.wav"
    face.write_bytes(b"unchanged-face")
    voice.write_bytes(b"unchanged-voice")
    original_bytes = (face.read_bytes(), voice.read_bytes())
    (root / "users.json").write_text(json.dumps({
        "person_a_01": {"name": "Person_A", "role": "Admin"},
        "person_d_02": {"name": "Person_D", "role": "Guest"},
    }), encoding="utf-8")
    (root / "session_identity_overrides.json").write_text(json.dumps({
        "format": "identityguard-session-label-overrides-v1",
        "overrides": [{
            "session_id": "session-001",
            "stored_identity_id": "person_a_01",
            "corrected_identity_id": "person_d_02",
            "face_corrected_identity_id": "person_d_02",
            "face_review_status": "Wrong identity label",
            "voice_review_status": "identified",
            "voice_review_speaker": "person_d_02",
            "identity_decision": "confirmed_face_voice_agree",
        }],
        "quality_review": [{
            "session_id": "session-001",
            "identity_confirmed_by_user": True,
            "quality_status": "PENDING_HUMAN_REVIEW",
        }],
    }), encoding="utf-8")

    with patch.object(store, "DATA", root):
        records = store.sessions()

    assert len(records) == 1
    assert records[0]["person"] == "person_d_02"
    assert records[0]["stored_person"] == "person_a_01"
    assert records[0]["label_override_applied"] is True
    assert records[0]["quality_review_status"] == "PENDING_HUMAN_REVIEW"
    assert (face.read_bytes(), voice.read_bytes()) == original_bytes


def test_label_override_rejects_face_voice_disagreement(tmp_path):
    root = tmp_path / "data"
    session = root / "sessions" / "person_a_01" / "session-001"
    session.mkdir(parents=True)
    (session / "face.png").write_bytes(b"face")
    (session / "voice.wav").write_bytes(b"voice")
    (root / "users.json").write_text(json.dumps({
        "person_a_01": {"name": "Person_A", "role": "Admin"},
        "person_d_02": {"name": "Person_D", "role": "Guest"},
        "person_e_01": {"name": "Person_E", "role": "Guest"},
    }), encoding="utf-8")
    (root / "session_identity_overrides.json").write_text(json.dumps({
        "format": "identityguard-session-label-overrides-v1",
        "overrides": [{
            "session_id": "session-001",
            "stored_identity_id": "person_a_01",
            "corrected_identity_id": "person_d_02",
            "face_corrected_identity_id": "person_d_02",
            "face_review_status": "Wrong identity label",
            "voice_review_status": "identified",
            "voice_review_speaker": "person_e_01",
            "identity_decision": "confirmed_face_voice_agree",
        }],
        "quality_review": [],
    }), encoding="utf-8")

    with patch.object(store, "DATA", root):
        try:
            store.sessions()
        except ValueError as exc:
            assert "disagree" in str(exc).lower()
        else:
            raise AssertionError("Conflicting human reviews must fail closed")
