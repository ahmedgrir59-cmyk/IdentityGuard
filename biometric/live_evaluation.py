"""Ephemeral, non-authenticating comparison of live input against Team models."""
from __future__ import annotations

from typing import Callable

from .verify import VerificationError, verify


ACADEMIC_MODES = ("Face Only", "Voice Only", "Early Fusion", "Hierarchical")
MODE_STAGES = {
    "Face Only": ("face",),
    "Voice Only": ("voice",),
    "Early Fusion": ("fusion",),
    "Hierarchical": ("face", "voice", "fusion"),
}


def _normalise_mode_result(mode: str, claimed_identity: str, outcome: dict) -> dict:
    raw_stages = {row.get("stage"): row for row in outcome.get("stages", [])}
    rejected_at = outcome.get("rejected_at")
    stages = []
    stopped = False
    for stage_name in MODE_STAGES[mode]:
        row = raw_stages.get(stage_name)
        if row is not None:
            stages.append({
                "stage": stage_name,
                "execution_status": "RAN",
                "model": row.get("model"),
                "claimed_identity": claimed_identity,
                "predicted_identity": row.get("predicted_identity"),
                "score": row.get("claimed_score", row.get("score")),
                "threshold": row.get("threshold"),
                "accepted": bool(row.get("accepted")),
                "status": row.get("status"),
                "rejection_reason": row.get("rejection_reason"),
            })
            if not row.get("accepted"):
                stopped = True
            continue
        if stopped or rejected_at:
            reason = f"Not run because sequential verification stopped at {rejected_at or 'an earlier stage'}."
            stages.append({
                "stage": stage_name, "execution_status": "NOT RUN",
                "model": None,
                "claimed_identity": claimed_identity, "predicted_identity": None,
                "score": None, "threshold": None, "accepted": None,
                "status": "NOT RUN", "rejection_reason": reason,
            })
            continue
        stages.append({
            "stage": stage_name, "execution_status": "NOT AVAILABLE",
            "model": None,
            "claimed_identity": claimed_identity, "predicted_identity": None,
            "score": None, "threshold": None, "accepted": False,
            "status": "MODEL_UNAVAILABLE",
            "rejection_reason": outcome.get("rejection_reason") or "Verification stage returned no result.",
        })
    return {
        "mode": mode,
        "claimed_identity": claimed_identity,
        "verified": bool(outcome.get("verified")),
        "status": outcome.get("status") or "REJECTED",
        "rejected_at": rejected_at,
        "rejection_reason": outcome.get("rejection_reason"),
        "stages": stages,
    }


def _evaluate_one(bundle: dict, claimed_identity: str, face_bytes: bytes,
                  voice_bytes: bytes, verifier: Callable) -> dict:
    modes = {}
    for mode in ACADEMIC_MODES:
        try:
            outcome = verifier(
                bundle, claimed_identity, mode=mode,
                face_bytes=face_bytes, voice_bytes=voice_bytes,
            )
            modes[mode] = _normalise_mode_result(mode, claimed_identity, outcome)
        except VerificationError as exc:
            modes[mode] = {
                "mode": mode,
                "claimed_identity": claimed_identity,
                "verified": False,
                "status": exc.status,
                "rejected_at": None,
                "rejection_reason": str(exc),
                "stages": [{
                    "stage": stage, "execution_status": "NOT AVAILABLE",
                    "model": None,
                    "claimed_identity": claimed_identity, "predicted_identity": None,
                    "score": None, "threshold": None, "accepted": False,
                    "status": exc.status, "rejection_reason": str(exc),
                } for stage in MODE_STAGES[mode]],
            }
        except Exception as exc:
            # Diagnostic-only failure; do not allow one broken bundle to stop comparison.
            modes[mode] = {
                "mode": mode, "claimed_identity": claimed_identity,
                "verified": False, "status": "EVALUATION_ERROR",
                "rejected_at": None, "rejection_reason": str(exc),
                "stages": [{
                    "stage": stage, "execution_status": "NOT AVAILABLE",
                    "model": None,
                    "claimed_identity": claimed_identity, "predicted_identity": None,
                    "score": None, "threshold": None, "accepted": False,
                    "status": "EVALUATION_ERROR", "rejection_reason": str(exc),
                } for stage in MODE_STAGES[mode]],
            }
    return modes


def _identity_unavailable(claimed_identity: str) -> dict:
    modes = {}
    for mode in ACADEMIC_MODES:
        stages = [{
            "stage": stage, "execution_status": "NOT AVAILABLE",
            "model": None, "claimed_identity": claimed_identity,
            "predicted_identity": None, "score": None, "threshold": None,
            "accepted": False, "status": "IDENTITY_NOT_ENROLLED",
            "rejection_reason": "Claimed identity is not enrolled in this model bundle.",
        } for stage in MODE_STAGES[mode]]
        modes[mode] = {
            "mode": mode, "claimed_identity": claimed_identity,
            "verified": False, "status": "IDENTITY_NOT_ENROLLED",
            "rejected_at": None,
            "rejection_reason": "Claimed identity is not enrolled in this model bundle.",
            "stages": stages,
        }
    return modes


def compare_live_inputs(active_bundle: dict, candidate_bundle: dict,
                        claimed_identity: str, face_bytes: bytes | None,
                        voice_bytes: bytes | None, *, consent_confirmed: bool,
                        verifier: Callable = verify) -> dict:
    """Compare the same fresh bytes against both bundles without auth or persistence.

    This deliberately calls the pure verification function, not the command pipeline.
    It creates no session, writes no audit/data file, and returns no captured bytes.
    """
    if consent_confirmed is not True:
        raise PermissionError("Explicit consent is required before evaluating live biometrics.")
    if not isinstance(face_bytes, bytes) or not face_bytes:
        raise ValueError("A fresh camera image is required.")
    if not isinstance(voice_bytes, bytes) or not voice_bytes:
        raise ValueError("A fresh microphone recording is required.")
    active_classes = set(active_bundle.get("classes", []))
    candidate_classes = set(candidate_bundle.get("classes", []))
    if (not active_classes or not candidate_classes
            or not active_classes.issubset(candidate_classes)):
        raise ValueError("Candidate identity sets must include all production identities.")
    if claimed_identity not in candidate_classes:
        raise ValueError("The claimed identity is not present in either comparable model bundle.")

    result = {
        "claimed_identity": claimed_identity,
        "models": {},
        "samples_persisted": False,
        "authenticated_session_created": False,
        "protected_commands_enabled": False,
        "note": "Ephemeral diagnostic only. No enrollment, training, authorization, or session issuance.",
    }
    for name, bundle in (("production", active_bundle), ("corrected_candidate", candidate_bundle)):
        result["models"][name] = {
            "classes": list(bundle["classes"]),
            "modes": (
                _evaluate_one(bundle, claimed_identity, face_bytes, voice_bytes, verifier)
                if claimed_identity in set(bundle.get("classes", []))
                else _identity_unavailable(claimed_identity)
            ),
        }
    return result
