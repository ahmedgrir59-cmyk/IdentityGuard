"""Non-authorizing classroom preview of the complete classical-ML workflow.

The existing protected command pipeline remains the only path that can execute
an authenticated demo action. Staged biometric candidates and unverified word
recordings are intentionally restricted to this result-only preview.
"""
from __future__ import annotations

from .simple_command_demo import _require_demo, preview_demo_command
from .store import list_users
from .verify import verify


def preview_linked_classroom_pipeline(*, claimed_identity: str,
                                     biometric_bundle: dict | None,
                                     command_bundle: dict | None,
                                     face_bytes: bytes | None,
                                     voice_bytes: bytes | None,
                                     command_audio: bytes | None) -> dict:
    """Run face → voice → fusion → isolated word → role, but NEVER authorize.

    Unlike ``BiometricCommandPipeline.verify_identity`` this function issues no
    session token, never invokes ``execute_command``, and changes no model/data.
    All successful outcomes are explicitly SIMULATED and non-authorizing.
    """
    _require_demo()
    if claimed_identity not in list_users():
        raise ValueError("Choose a currently registered person.")
    if not biometric_bundle or claimed_identity not in biometric_bundle.get("classes", ()):
        raise ValueError("The staged biometric model does not include this person.")
    if (not command_bundle
            or command_bundle.get("type") != "unverified_command_demo_only"
            or claimed_identity not in command_bundle.get("identities", {})):
        raise ValueError("Train a classroom command model for this person first.")
    if not face_bytes or not voice_bytes or not command_audio:
        raise ValueError("Record a fresh face, natural voice, and isolated command word.")

    verdict = verify(biometric_bundle, claimed_identity, mode="Hierarchical",
                     face_bytes=face_bytes, voice_bytes=voice_bytes)
    result = {
        "claimed_identity": claimed_identity,
        "verification": verdict,
        "command": None,
        "outcome": "BIOMETRIC_REJECTED",
        "actual_authorization": False,
        "session_issued": False,
        "executed": False,
        "action_result": None,
    }
    if not verdict.get("verified"):
        return result  # Fail closed: do not even classify the command.

    word = preview_demo_command(claimed_identity, command_audio, bundle=command_bundle)
    result["command"] = word
    if not word.get("recognized"):
        result["outcome"] = "COMMAND_REJECTED"
    elif not word.get("role_would_allow_if_verified"):
        result["outcome"] = "ROLE_DENIED"
    else:
        result["outcome"] = "WOULD_ALLOW_SIMULATED"
    return result
