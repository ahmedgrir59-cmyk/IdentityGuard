"""Opt-in, non-authenticating Face/Voice/SOCOFing academic demonstration."""
from __future__ import annotations

from .fingerprint_simulation import SIMULATION_LABEL
from .trainer import OFFICIAL_TEAM_IDENTITIES
from .verify import verify


HYPOTHETICAL_SOCOFING_SUBJECTS = {
    "person_a_01": "3",
    "person_b_04": "25",
    "person_c_03": "12",
}


def _stage_summary(name: str, *, accepted: bool, status: str, reason=None,
                   claimed_identity=None, predicted_identity=None) -> dict:
    return {
        "stage": name,
        "accepted": bool(accepted),
        "status": str(status),
        "reason": reason,
        "claimed_identity": claimed_identity,
        "predicted_identity": predicted_identity,
    }


def _result(claimed_identity, stages, *, verified: bool, status: str,
            rejected_at=None) -> dict:
    """Return a display-safe demo verdict with no production authority."""
    return {
        "claim": claimed_identity,
        "mode": "Face + Voice + Hypothetical SOCOFing",
        "demo_only": True,
        "verified": bool(verified),
        "status": status,
        "rejected_at": rejected_at,
        "stages": stages,
        "production_session_issued": False,
        "protected_action_authorized": False,
    }


def _official_bundle(bundle: dict) -> bool:
    classes = bundle.get("classes") if isinstance(bundle, dict) else None
    return (isinstance(classes, (list, tuple))
            and len(classes) == len(OFFICIAL_TEAM_IDENTITIES)
            and set(classes) == set(OFFICIAL_TEAM_IDENTITIES))


def _assignments_match_registry(registry) -> bool:
    assignments = registry.assignments()
    if not isinstance(assignments, dict):
        return False
    for identity, expected_subject in HYPOTHETICAL_SOCOFING_SUBJECTS.items():
        row = assignments.get(identity)
        if (not isinstance(row, dict)
                or row.get("identityguard_identity_id") != identity
                or row.get("label") != SIMULATION_LABEL
                or str(row.get("source_subject_id")) != expected_subject):
            return False
    return True


def _face_voice_stages(result: dict) -> list[dict]:
    summaries = []
    for row in result.get("stages", []):
        if not isinstance(row, dict):
            continue
        summaries.append(_stage_summary(
            str(row.get("stage", "face_voice")),
            accepted=bool(row.get("accepted")),
            status=str(row.get("status") or "REJECTED"),
            reason=row.get("rejection_reason"),
            claimed_identity=row.get("claimed_identity"),
            predicted_identity=row.get("predicted_identity"),
        ))
    return summaries


def verify_three_factor_demo(bundle: dict, claimed_identity: str, *,
                             face_bytes: bytes | None,
                             voice_bytes: bytes | None,
                             fingerprint_bytes: bytes | None,
                             fingerprint_registry,
                             fingerprint_calibration: dict,
                             fingerprint_algorithm: str = "SVM") -> dict:
    """Verify all required factors for an academic demo without issuing access.

    Face, voice, and SOCOFing inputs are supplied as bytes. Face/voice use the
    existing hierarchical verifier; the fingerprint registry performs the
    existing hypothetical SOCOFing gallery match. This function deliberately
    does not create pipeline sessions, authorize commands, or invoke actions.
    """
    if claimed_identity not in OFFICIAL_TEAM_IDENTITIES:
        stage = _stage_summary("identity", accepted=False, status="INVALID_IDENTITY",
                               reason="Only the three official demonstration identities are allowed.")
        return _result(claimed_identity, [stage], verified=False,
                       status="INVALID_IDENTITY", rejected_at="identity")
    if not _official_bundle(bundle):
        stage = _stage_summary("model_scope", accepted=False, status="MODEL_SCOPE_INVALID",
                               reason="The face/voice model must contain exactly the official three identities.")
        return _result(claimed_identity, [stage], verified=False,
                       status="MODEL_SCOPE_INVALID", rejected_at="model_scope")

    for name, value in (("face", face_bytes), ("voice", voice_bytes),
                        ("fingerprint", fingerprint_bytes)):
        if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
            stage = _stage_summary(name, accepted=False, status="MISSING_MODALITY",
                                   reason=f"Required {name} input is missing.",
                                   claimed_identity=claimed_identity)
            return _result(claimed_identity, [stage], verified=False,
                           status="MISSING_MODALITY", rejected_at=name)

    try:
        assignments_valid = _assignments_match_registry(fingerprint_registry)
    except Exception:
        assignments_valid = False
    if not assignments_valid:
        stage = _stage_summary(
            "fingerprint_assignment", accepted=False,
            status="SIMULATION_ASSIGNMENT_INVALID",
            reason="The fixed hypothetical SOCOFing assignments do not match the approved mapping.",
            claimed_identity=claimed_identity,
        )
        return _result(claimed_identity, [stage], verified=False,
                       status="SIMULATION_ASSIGNMENT_INVALID",
                       rejected_at="fingerprint_assignment")

    try:
        face_voice = verify(
            bundle, claimed_identity, face_bytes=bytes(face_bytes),
            voice_bytes=bytes(voice_bytes), mode="Hierarchical",
            require_fingerprint=False,
        )
    except Exception:
        stage = _stage_summary(
            "face_voice", accepted=False, status="FACE_VOICE_ERROR",
            reason="Existing face/voice verification could not complete.",
            claimed_identity=claimed_identity,
        )
        return _result(claimed_identity, [stage], verified=False,
                       status="FACE_VOICE_ERROR", rejected_at="face_voice")

    stages = _face_voice_stages(face_voice)
    required_face_voice_stages = {"face", "voice", "fusion"}
    passed_stages = {row["stage"] for row in stages if row["accepted"]}
    if (face_voice.get("verified") is not True
            or not required_face_voice_stages.issubset(passed_stages)):
        status = str(face_voice.get("status") or "FACE_VOICE_REJECTED")
        rejected_at = face_voice.get("rejected_at") or "face_voice"
        return _result(claimed_identity, stages, verified=False,
                       status=status, rejected_at=rejected_at)

    try:
        fingerprint = fingerprint_registry.identify_image(
            bytes(fingerprint_bytes), algorithm=fingerprint_algorithm,
            calibration=fingerprint_calibration,
            claimed_identity=claimed_identity,
        )
    except Exception:
        stage = _stage_summary(
            "fingerprint", accepted=False, status="INVALID_FINGERPRINT",
            reason="The hypothetical fingerprint input could not be verified.",
            claimed_identity=claimed_identity,
        )
        return _result(claimed_identity, [*stages, stage], verified=False,
                       status="INVALID_FINGERPRINT", rejected_at="fingerprint")

    valid_simulation_result = (
        isinstance(fingerprint, dict)
        and fingerprint.get("assignment_label") == SIMULATION_LABEL
        and fingerprint.get("session_issued") is False
    )
    predicted = fingerprint.get("predicted_identity") if isinstance(fingerprint, dict) else None
    accepted = bool(
        valid_simulation_result
        and fingerprint.get("accepted") is True
        and predicted == claimed_identity
        and fingerprint.get("claimed_identity") == claimed_identity
    )
    mismatch = valid_simulation_result and predicted not in (None, claimed_identity)
    fp_status = ("HYPOTHETICAL_VERIFIED" if accepted else
                 "IDENTITY_MISMATCH" if mismatch else
                 "FINGERPRINT_REJECTED" if valid_simulation_result else
                 "SIMULATION_RESULT_INVALID")
    fp_reason = None if accepted else (
        "The simulated fingerprint identity did not match the claim."
        if mismatch else "The hypothetical fingerprint match was not accepted."
    )
    stages.append(_stage_summary(
        "fingerprint", accepted=accepted, status=fp_status, reason=fp_reason,
        claimed_identity=claimed_identity, predicted_identity=predicted,
    ))
    return _result(
        claimed_identity, stages, verified=accepted,
        status="VERIFICATION_SUCCESS" if accepted else fp_status,
        rejected_at=None if accepted else "fingerprint",
    )
