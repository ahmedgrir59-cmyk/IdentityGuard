from unittest.mock import Mock

import pytest

from biometric.live_evaluation import compare_live_inputs


def _accepted(mode):
    names = {"Face Only": ["face"], "Voice Only": ["voice"],
             "Early Fusion": ["fusion"],
             "Hierarchical": ["face", "voice", "fusion"]}[mode]
    return {
        "claim": "person_a_01", "mode": mode, "verified": True,
        "status": "VERIFICATION_SUCCESS", "rejection_reason": None,
        "rejected_at": None,
        "stages": [{
            "stage": name, "predicted_identity": "person_a_01",
            "claimed_score": 0.8, "threshold": 0.5,
            "accepted": True, "status": "VERIFICATION_SUCCESS",
            "rejection_reason": None,
        } for name in names],
    }


def test_live_compare_uses_same_ephemeral_inputs_for_both_bundles_and_never_authenticates():
    active = {"classes": ["person_a_01", "person_d_02"]}
    candidate = {"classes": ["person_d_02", "person_a_01"]}
    verifier = Mock(side_effect=lambda _bundle, _claim, *, mode, **_kwargs: _accepted(mode))
    face, voice = b"fresh-face", b"fresh-voice"

    result = compare_live_inputs(
        active, candidate, "person_a_01", face, voice,
        consent_confirmed=True, verifier=verifier,
    )

    assert verifier.call_count == 8
    assert result["authenticated_session_created"] is False
    assert result["protected_commands_enabled"] is False
    assert result["samples_persisted"] is False
    for call in verifier.call_args_list:
        assert call.kwargs["face_bytes"] is face
        assert call.kwargs["voice_bytes"] is voice
    assert set(result["models"]["production"]["modes"]) == {
        "Face Only", "Voice Only", "Early Fusion", "Hierarchical"
    }


def test_live_compare_preserves_rejection_reason_and_marks_hierarchy_stopped_stages():
    rejected = {
        "claim": "person_a_01", "mode": "Hierarchical", "verified": False,
        "status": "IDENTITY_MISMATCH", "rejection_reason": "IDENTITY_MISMATCH",
        "rejected_at": "face", "stages": [{
            "stage": "face", "predicted_identity": "person_d_02",
            "claimed_score": 0.7, "threshold": 0.5,
            "accepted": False, "status": "IDENTITY_MISMATCH",
            "rejection_reason": "IDENTITY_MISMATCH",
        }],
    }
    verifier = Mock(return_value=rejected)
    result = compare_live_inputs(
        {"classes": ["person_a_01"]}, {"classes": ["person_a_01"]},
        "person_a_01", b"face", b"voice", consent_confirmed=True,
        verifier=verifier,
    )

    hierarchy = result["models"]["production"]["modes"]["Hierarchical"]
    assert hierarchy["rejection_reason"] == "IDENTITY_MISMATCH"
    assert hierarchy["stages"][1]["execution_status"] == "NOT RUN"
    assert hierarchy["stages"][2]["execution_status"] == "NOT RUN"


def test_live_compare_requires_consent_before_running_any_verifier():
    verifier = Mock()
    with pytest.raises(PermissionError, match="consent"):
        compare_live_inputs(
            {"classes": ["person_a_01"]}, {"classes": ["person_a_01"]},
            "person_a_01", b"face", b"voice", consent_confirmed=False,
            verifier=verifier,
        )
    verifier.assert_not_called()


def test_live_compare_rejects_different_identity_sets():
    verifier = Mock()
    with pytest.raises(ValueError, match="identity sets"):
        compare_live_inputs(
            {"classes": ["person_a_01"]}, {"classes": ["person_d_02"]},
            "person_a_01", b"face", b"voice", consent_confirmed=True,
            verifier=verifier,
        )
    verifier.assert_not_called()
