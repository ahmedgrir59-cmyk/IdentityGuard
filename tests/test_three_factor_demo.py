from __future__ import annotations

import pytest

from biometric.fingerprint_simulation import SIMULATION_LABEL
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES
from biometric.three_factor_demo import verify_three_factor_demo


class FakeFingerprintRegistry:
    def __init__(self, *, result=None, error=None, assignments=None):
        self.result = result or {
            "assignment_label": SIMULATION_LABEL,
            "claimed_identity": "person_a_01",
            "predicted_identity": "person_a_01",
            "accepted": True,
            "status": "CLAIM_VERIFIED",
            "session_issued": False,
        }
        self.error = error
        self.calls = []
        self._assignments = assignments or {
            "person_a_01": {"identityguard_identity_id": "person_a_01",
                          "source_subject_id": "3", "label": SIMULATION_LABEL},
            "person_b_04": {"identityguard_identity_id": "person_b_04",
                            "source_subject_id": "25", "label": SIMULATION_LABEL},
            "person_c_03": {"identityguard_identity_id": "person_c_03",
                         "source_subject_id": "12", "label": SIMULATION_LABEL},
        }

    def assignments(self):
        return self._assignments

    def identify_image(self, image, *, algorithm, calibration, claimed_identity):
        self.calls.append((image, algorithm, calibration, claimed_identity))
        if self.error:
            raise self.error
        return {**self.result, "claimed_identity": claimed_identity}


def _bundle():
    return {"classes": list(OFFICIAL_TEAM_IDENTITIES)}


def _face_voice_result(*, verified=True, stages=None):
    return {
        "verified": verified,
        "status": "VERIFICATION_SUCCESS" if verified else "IDENTITY_MISMATCH",
        "rejection_reason": None if verified else "IDENTITY_MISMATCH",
        "stages": stages or [
            {"stage": name, "accepted": True, "status": "VERIFICATION_SUCCESS"}
            for name in ("face", "voice", "fusion")
        ],
    }


def test_three_factor_demo_accepts_consistent_hypothetical_identity(monkeypatch):
    registry = FakeFingerprintRegistry()
    face_voice_calls = []

    def verify_spy(bundle, claimed, **kwargs):
        face_voice_calls.append((bundle, claimed, kwargs))
        return _face_voice_result()

    monkeypatch.setattr("biometric.three_factor_demo.verify", verify_spy)
    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"synthetic-face",
        voice_bytes=b"synthetic-voice", fingerprint_bytes=b"synthetic-print",
        fingerprint_registry=registry, fingerprint_calibration={"synthetic": True},
    )

    assert result["verified"] is True
    assert result["status"] == "VERIFICATION_SUCCESS"
    assert [stage["stage"] for stage in result["stages"]] == [
        "face", "voice", "fusion", "fingerprint"
    ]
    assert face_voice_calls[0][2]["mode"] == "Hierarchical"
    assert "fingerprint_bytes" not in face_voice_calls[0][2]
    assert registry.calls == [
        (b"synthetic-print", "SVM", {"synthetic": True}, "person_a_01")
    ]


@pytest.mark.parametrize("failed_stage", ["face", "voice"])
def test_face_voice_identity_conflict_stops_before_fingerprint(monkeypatch, failed_stage):
    registry = FakeFingerprintRegistry()
    conflict = _face_voice_result(verified=False, stages=[
        {"stage": name, "accepted": name != failed_stage,
         "status": "IDENTITY_MISMATCH" if name == failed_stage else "VERIFICATION_SUCCESS",
         "rejection_reason": "IDENTITY_MISMATCH" if name == failed_stage else None}
        for name in ("face", "voice")
    ])
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: conflict)

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "IDENTITY_MISMATCH"
    assert registry.calls == []


def test_fingerprint_identity_mismatch_rejects_demo(monkeypatch):
    registry = FakeFingerprintRegistry(result={
        "assignment_label": SIMULATION_LABEL,
        "claimed_identity": "person_a_01",
        "predicted_identity": "person_b_04",
        "accepted": False,
        "status": "IDENTITY_MISMATCH",
        "session_issued": False,
    })
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: _face_voice_result())

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "IDENTITY_MISMATCH"
    assert result["stages"][-1]["stage"] == "fingerprint"


@pytest.mark.parametrize(
    ("face", "voice", "fingerprint", "missing_stage"),
    [(None, b"voice", b"print", "face"),
     (b"face", None, b"print", "voice"),
     (b"face", b"voice", None, "fingerprint")],
)
def test_missing_required_modality_fails_without_fallback(
    monkeypatch, face, voice, fingerprint, missing_stage
):
    registry = FakeFingerprintRegistry()
    monkeypatch.setattr(
        "biometric.three_factor_demo.verify",
        lambda *a, **k: pytest.fail("Face/voice verification must not run with missing input"),
    )

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=face, voice_bytes=voice,
        fingerprint_bytes=fingerprint, fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "MISSING_MODALITY"
    assert result["rejected_at"] == missing_stage
    assert registry.calls == []


def test_unknown_claim_is_rejected_before_any_verifier_call(monkeypatch):
    registry = FakeFingerprintRegistry()
    monkeypatch.setattr(
        "biometric.three_factor_demo.verify",
        lambda *a, **k: pytest.fail("Unknown identity reached face/voice verifier"),
    )

    result = verify_three_factor_demo(
        _bundle(), "person_e_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "INVALID_IDENTITY"
    assert registry.calls == []


def test_invalid_fingerprint_input_is_reported_without_feature_disclosure(monkeypatch):
    registry = FakeFingerprintRegistry(error=ValueError("corrupt synthetic fingerprint"))
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: _face_voice_result())

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"corrupt", fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "INVALID_FINGERPRINT"
    assert "corrupt synthetic" not in str(result)


def test_official_simulation_assignments_are_checked_before_matching(monkeypatch):
    wrong = FakeFingerprintRegistry(assignments={
        "person_a_01": {"identityguard_identity_id": "person_a_01",
                      "source_subject_id": "7", "label": SIMULATION_LABEL},
        "person_b_04": {"identityguard_identity_id": "person_b_04",
                        "source_subject_id": "25", "label": SIMULATION_LABEL},
        "person_c_03": {"identityguard_identity_id": "person_c_03",
                     "source_subject_id": "12", "label": SIMULATION_LABEL},
    })
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: _face_voice_result())

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=wrong,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "SIMULATION_ASSIGNMENT_INVALID"
    assert wrong.calls == []


def test_assignment_row_identity_must_match_its_registry_key(monkeypatch):
    tampered = FakeFingerprintRegistry(assignments={
        "person_a_01": {"identityguard_identity_id": "person_b_04",
                      "source_subject_id": "3", "label": SIMULATION_LABEL},
        "person_b_04": {"identityguard_identity_id": "person_b_04",
                        "source_subject_id": "25", "label": SIMULATION_LABEL},
        "person_c_03": {"identityguard_identity_id": "person_c_03",
                     "source_subject_id": "12", "label": SIMULATION_LABEL},
    })
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: _face_voice_result())

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=tampered,
        fingerprint_calibration={},
    )

    assert result["verified"] is False
    assert result["status"] == "SIMULATION_ASSIGNMENT_INVALID"
    assert tampered.calls == []


def test_hypothetical_result_never_claims_production_auth_or_command_permission(monkeypatch):
    registry = FakeFingerprintRegistry()
    monkeypatch.setattr("biometric.three_factor_demo.verify", lambda *a, **k: _face_voice_result())

    result = verify_three_factor_demo(
        _bundle(), "person_a_01", face_bytes=b"face", voice_bytes=b"voice",
        fingerprint_bytes=b"print", fingerprint_registry=registry,
        fingerprint_calibration={},
    )

    assert result["demo_only"] is True
    assert result["production_session_issued"] is False
    assert result["protected_action_authorized"] is False
    assert "features" not in result


