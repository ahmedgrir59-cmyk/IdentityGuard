from __future__ import annotations

from unittest.mock import Mock

import pytest

from biometric import academic_command_pipeline as academic
from biometric.fingerprint_simulation import SIMULATION_LABEL
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES


class FakeFingerprintRegistry:
    def assignments(self):
        return {
            "person_a_01": {"identityguard_identity_id": "person_a_01", "source_subject_id": "3", "label": SIMULATION_LABEL},
            "person_b_04": {"identityguard_identity_id": "person_b_04", "source_subject_id": "25", "label": SIMULATION_LABEL},
            "person_c_03": {"identityguard_identity_id": "person_c_03", "source_subject_id": "12", "label": SIMULATION_LABEL},
        }

    def identify_image(self, image, *, algorithm, calibration, claimed_identity):
        return {"assignment_label": SIMULATION_LABEL, "session_issued": False,
                "accepted": True, "claimed_identity": claimed_identity,
                "predicted_identity": claimed_identity}


@pytest.fixture
def setup_pipeline(monkeypatch):
    monkeypatch.setenv("IDENTITYGUARD_LOCAL_DEMO", "1")
    def three_factor(_bundle, _identity, **kwargs):
        if any(not kwargs.get(name) for name in
               ("face_bytes", "voice_bytes", "fingerprint_bytes")):
            return {"demo_only": True, "verified": False, "status": "MISSING_MODALITY",
                    "stages": [], "production_session_issued": False,
                    "protected_action_authorized": False}
        return {
            "demo_only": True, "verified": True, "status": "VERIFICATION_SUCCESS",
            "stages": [{"stage": name, "accepted": True}
                       for name in ("face", "voice", "fusion", "fingerprint")],
            "production_session_issued": False,
            "protected_action_authorized": False,
        }
    monkeypatch.setattr(academic, "verify_three_factor_demo", three_factor)
    recognize = Mock(return_value={"accepted": True, "command": "VIEW_REPORT",
                                  "spoken_word": "report", "confidence": 0.91,
                                  "identity": OFFICIAL_TEAM_IDENTITIES[0]})
    monkeypatch.setattr(academic, "recognize_isolated_command", recognize)
    return recognize


def _call(**overrides):
    values = {
        "claimed_identity": OFFICIAL_TEAM_IDENTITIES[0],
        "biometric_bundle": {"classes": list(OFFICIAL_TEAM_IDENTITIES)},
        "face_bytes": b"synthetic-face", "voice_bytes": b"synthetic-voice",
        "fingerprint_bytes": b"synthetic-fingerprint",
        "fingerprint_registry": FakeFingerprintRegistry(),
        "fingerprint_calibration": {"synthetic": True},
        "command_bundle": {"academic_demo_only": True,
                           "dataset_source": "Team Isolated Commands",
                           "classes": ["OPEN_DASHBOARD", "VIEW_REPORT", "LOCK_SESSION"],
                           "identities": {identity: {"confidence_threshold": 0.55}
                                          for identity in OFFICIAL_TEAM_IDENTITIES}},
        "command_audio": b"synthetic-command",
        "users": {OFFICIAL_TEAM_IDENTITIES[0]: {"role": "Guest"}},
    }
    values.update(overrides)
    return academic.run_three_factor_command_demo(**values)


def test_successful_verified_identity_recognizes_then_authorizes_demo_action(
        monkeypatch, setup_pipeline):
    result = _call()

    assert result["outcome"] == "DEMO_ACTION_READY"
    assert result["verified_identity"] == OFFICIAL_TEAM_IDENTITIES[0]
    assert result["recognized_command"] == "VIEW_REPORT"
    assert result["permission_status"] == "AUTHORIZED_FOR_DEMO"
    assert result["action_result"] == "Demo evaluation report opened."
    assert [stage["stage"] for stage in result["stages"]] == [
        "three_factor_verification", "identity_decision", "isolated_command", "permission",
    ]
    assert result["fusion_policy"] == "AND"
    assert result["production_session_issued"] is False
    assert result["protected_action_authorized"] is False
    assert result["demo_action_executed"] is False
    setup_pipeline.assert_called_once()
    assert setup_pipeline.call_args.args[1] == OFFICIAL_TEAM_IDENTITIES[0]


def test_biometric_rejection_stops_before_command_recognition(monkeypatch, setup_pipeline):
    monkeypatch.setattr(academic, "verify_three_factor_demo", lambda *a, **k: {
        "demo_only": True, "verified": False, "status": "IDENTITY_MISMATCH",
        "stages": [], "production_session_issued": False,
        "protected_action_authorized": False,
    })
    result = _call()
    assert result["outcome"] == "BIOMETRIC_REJECTED"
    assert result["recognized_command"] is None
    assert result["action_result"] is None
    setup_pipeline.assert_not_called()


def test_person_c_owner_reviewed_command_can_be_recognized_after_three_factors(setup_pipeline):
    identity = "person_c_03"
    setup_pipeline.return_value = {
        "accepted": True, "command": "VIEW_REPORT", "spoken_word": "report",
        "confidence": 0.91, "identity": identity,
    }
    result = _call(claimed_identity=identity, users={identity: {"role": "Guest"}})

    assert result["outcome"] == "DEMO_ACTION_READY"
    assert result["verified_identity"] == identity
    assert result["recognized_command"] == "VIEW_REPORT"
    setup_pipeline.assert_called_once()


def test_unknown_command_is_denied(monkeypatch, setup_pipeline):
    setup_pipeline.return_value = {"accepted": True, "command": "ERASE_DATA",
                                   "spoken_word": None, "confidence": 0.99,
                                   "identity": OFFICIAL_TEAM_IDENTITIES[0]}
    result = _call()
    assert result["outcome"] == "COMMAND_REJECTED"
    assert result["permission_status"] == "NOT CHECKED"
    assert result["action_result"] is None


def test_low_confidence_command_is_denied_even_if_recognizer_marks_it_accepted(setup_pipeline):
    setup_pipeline.return_value = {"accepted": True, "command": "VIEW_REPORT",
                                   "spoken_word": "report", "confidence": 0.54,
                                   "identity": OFFICIAL_TEAM_IDENTITIES[0]}
    result = _call()
    assert result["outcome"] == "COMMAND_REJECTED"
    assert result["action_result"] is None


def test_role_denial_has_no_demo_action(monkeypatch, setup_pipeline):
    setup_pipeline.return_value = {"accepted": True, "command": "OPEN_DASHBOARD",
                                   "spoken_word": "dashboard", "confidence": 0.99,
                                   "identity": OFFICIAL_TEAM_IDENTITIES[0]}
    result = _call()
    assert result["outcome"] == "ROLE_DENIED"
    assert result["permission_status"] == "DENIED"
    assert result["action_result"] is None


@pytest.mark.parametrize("missing", ["face_bytes", "voice_bytes", "fingerprint_bytes", "command_audio"])
def test_missing_input_fails_closed(missing, setup_pipeline):
    result = _call(**{missing: None})
    assert result["outcome"] in {"BIOMETRIC_REJECTED", "COMMAND_REJECTED"}
    assert result["action_result"] is None


def test_command_model_must_contain_verified_identity(setup_pipeline):
    result = _call(command_bundle={"dataset_source": "Team Isolated Commands",
                                   "identities": {"person_b_04": {}}})
    assert result["outcome"] == "COMMAND_MODEL_UNAVAILABLE"
    setup_pipeline.assert_not_called()


def test_missing_academic_command_model_stops_after_three_factor_verification(monkeypatch,
                                                                               setup_pipeline):
    result = _call(command_bundle=None)

    assert result["outcome"] == "COMMAND_MODEL_UNAVAILABLE"
    assert result["identity_decision"] == "VERIFIED_FOR_ACADEMIC_DEMO"
    assert result["demo_action_executed"] is False
    assert result["production_session_issued"] is False
    setup_pipeline.assert_not_called()


def test_protected_command_model_must_cover_exact_official_identity_scope(setup_pipeline):
    result = _call(command_bundle={
        "dataset_source": "Team Isolated Commands",
        "identities": {OFFICIAL_TEAM_IDENTITIES[0]: {}},
    })
    assert result["outcome"] == "COMMAND_MODEL_UNAVAILABLE"
    assert result["identity_decision"] == "VERIFIED_FOR_ACADEMIC_DEMO"
    setup_pipeline.assert_not_called()


def test_unverified_simple_demo_command_model_is_not_accepted(setup_pipeline):
    result = _call(command_bundle={
        "type": "unverified_command_demo_only",
        "identities": {OFFICIAL_TEAM_IDENTITIES[0]: {}},
    })
    assert result["outcome"] == "COMMAND_MODEL_UNAVAILABLE"
    setup_pipeline.assert_not_called()


def test_non_academic_protected_bundle_is_not_loaded_by_academic_pipeline(setup_pipeline):
    result = _call(command_bundle={
        "dataset_source": "Team Isolated Commands",
        "identities": {identity: {} for identity in OFFICIAL_TEAM_IDENTITIES},
    })
    assert result["outcome"] == "COMMAND_MODEL_UNAVAILABLE"
    setup_pipeline.assert_not_called()


def test_recognizer_identity_must_match_three_factor_identity(setup_pipeline):
    setup_pipeline.return_value = {"accepted": True, "command": "VIEW_REPORT",
                                   "spoken_word": "report", "confidence": 0.99,
                                   "identity": "person_b_04"}
    result = _call()
    assert result["outcome"] == "COMMAND_REJECTED"
    assert result["action_result"] is None
