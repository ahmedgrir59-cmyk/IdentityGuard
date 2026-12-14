"""Non-authorizing end-to-end academic demo for the official team identities.

The SOCOFing factor is a hypothetical assignment and must never issue a
production session. This workflow therefore returns only a simulated local
action result; production command execution remains in ``BiometricCommandPipeline``.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from .commands import ISOLATED_COMMAND_WORDS, authorize_command, recognize_isolated_command
from .store import ARTIFACTS
from .three_factor_demo import verify_three_factor_demo
from .trainer import OFFICIAL_TEAM_IDENTITIES


_DEMO_ACTION_RESULTS = {
    "OPEN_DASHBOARD": "Demo dashboard opened.",
    "VIEW_REPORT": "Demo evaluation report opened.",
    "LOCK_SESSION": "Demo verification session locked.",
}

ACADEMIC_COMMAND_ROOT = ARTIFACTS / "academic_demo" / "commands"
ACADEMIC_COMMAND_FORMAT = "identityguard-academic-isolated-command-demo-v1"


def latest_academic_command_artifacts(root: str | Path | None = None) -> Path | None:
    """Find an exact-scope academic command bundle; never inspect production runs."""
    base = Path(root or ACADEMIC_COMMAND_ROOT).resolve()
    if base.name != "commands" or base.parent.name != "academic_demo":
        raise ValueError("Academic command discovery must use the academic demo root.")
    for candidate in sorted(base.glob("run_*"), key=lambda path: path.name, reverse=True):
        if not candidate.is_dir() or not (candidate / "command_bundle.joblib").is_file():
            continue
        try:
            report = json.loads((candidate / "academic_command_metrics.json").read_text(
                encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (report.get("format") == ACADEMIC_COMMAND_FORMAT
                and report.get("academic_demo_only") is True
                and set(report.get("identity_scope", [])) == set(OFFICIAL_TEAM_IDENTITIES)):
            return candidate
    return None


def load_academic_command_bundle(artifact_dir: str | Path) -> dict:
    """Load only an explicit academic command bundle with exact official scope."""
    root = ACADEMIC_COMMAND_ROOT.resolve()
    target = Path(artifact_dir).resolve()
    model_path = target / "command_bundle.joblib"
    report_path = target / "academic_command_metrics.json"
    if not target.is_relative_to(root) or not model_path.is_file() or not report_path.is_file():
        raise ValueError("Explicit academic command artifacts are unavailable or outside their root.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("format") != ACADEMIC_COMMAND_FORMAT
            or report.get("academic_demo_only") is not True
            or set(report.get("identity_scope", [])) != set(OFFICIAL_TEAM_IDENTITIES)):
        raise ValueError("Academic command metadata failed its identity-scope checks.")
    bundle = joblib.load(model_path)
    if (not isinstance(bundle, dict) or bundle.get("format") != "identityguard-academic-command-bundle-v1"
            or bundle.get("academic_demo_only") is not True
            or bundle.get("dataset_source") != "Team Isolated Commands"
            or set(bundle.get("identities", {})) != set(OFFICIAL_TEAM_IDENTITIES)
            or set(bundle.get("classes", [])) != set(ISOLATED_COMMAND_WORDS)):
        raise ValueError("Academic command model failed its identity-scope checks.")
    for identity, config in bundle["identities"].items():
        if (not isinstance(config, dict)
                or config.get("selected") not in {"SVM", "Random Forest"}
                or not hasattr(config.get("model"), "predict_proba")
                or set(config.get("models", {})) != {"SVM", "Random Forest"}
                or not all(hasattr(model, "predict_proba")
                           for model in config["models"].values())):
            raise ValueError(f"Academic command model entry is invalid for {identity}.")
        threshold = config.get("confidence_threshold")
        if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"Academic command threshold is invalid for {identity}.")
    return bundle

THREE_MODALITY_FUSION_POLICY = "AND"
THREE_MODALITY_FUSION_DESCRIPTION = (
    "Face accepted AND voice accepted AND Face+Voice hierarchical fusion accepted "
    "AND the hypothetical SOCOFing assignment matches the same claimed identity."
)


def _result(identity: str, *, outcome: str, stages: list[dict],
            command: str | None = None, spoken_word: str | None = None,
            confidence: float | None = None, permission_status: str = "NOT CHECKED",
            action_result: str | None = None,
            identity_decision: str = "NOT_VERIFIED") -> dict:
    return {
        "claimed_identity": identity,
        "verified_identity": (
            identity if (outcome == "DEMO_ACTION_READY"
                         or identity_decision == "VERIFIED_FOR_ACADEMIC_DEMO") else None
        ),
        "identity_decision": identity_decision,
        "fusion_policy": THREE_MODALITY_FUSION_POLICY,
        "fusion_description": THREE_MODALITY_FUSION_DESCRIPTION,
        "outcome": outcome,
        "stages": stages,
        "recognized_command": command,
        "spoken_word": spoken_word,
        "confidence": confidence,
        "permission_status": permission_status,
        "action_status": "SIMULATED" if action_result else "NOT RUN",
        "action_result": action_result,
        "demo_action_executed": False,
        "production_session_issued": False,
        "protected_action_authorized": False,
    }


def run_three_factor_command_demo(*, claimed_identity: str,
                                  biometric_bundle: dict,
                                  face_bytes: bytes | None,
                                  voice_bytes: bytes | None,
                                  fingerprint_bytes: bytes | None,
                                  fingerprint_registry,
                                  fingerprint_calibration: dict,
                                  command_bundle: dict | None,
                                  command_audio: bytes | None,
                                  users: dict,
                                  fingerprint_algorithm: str = "SVM") -> dict:
    """Run hypothetical 3-factor verification before academic command recognition.

    This joins existing Face/Voice/SOCOFing verification with an academic-only,
    identity-scoped isolated-word classifier and role policy. Owner-reviewed
    command labels are not treated as protected-system speaker verification. It
    never creates a token or invokes ``BiometricCommandPipeline.execute_command``.
    The final action is a display-safe academic result only.
    """
    if claimed_identity not in OFFICIAL_TEAM_IDENTITIES:
        return _result(claimed_identity, outcome="INVALID_IDENTITY", stages=[{
            "stage": "identity", "accepted": False, "status": "INVALID_IDENTITY",
        }])
    if not isinstance(users, dict) or claimed_identity not in users:
        return _result(claimed_identity, outcome="IDENTITY_UNAVAILABLE", stages=[{
            "stage": "identity", "accepted": False, "status": "IDENTITY_UNAVAILABLE",
        }])

    try:
        biometric = verify_three_factor_demo(
            biometric_bundle, claimed_identity, face_bytes=face_bytes,
            voice_bytes=voice_bytes, fingerprint_bytes=fingerprint_bytes,
            fingerprint_registry=fingerprint_registry,
            fingerprint_calibration=fingerprint_calibration,
            fingerprint_algorithm=fingerprint_algorithm,
        )
    except Exception:
        biometric = {"verified": False, "status": "BIOMETRIC_ERROR", "stages": []}

    stages = [{"stage": "three_factor_verification",
               "accepted": biometric.get("verified") is True,
               "status": biometric.get("status", "BIOMETRIC_REJECTED"),
               "details": biometric.get("stages", [])}]
    if (biometric.get("demo_only") is not True
            or biometric.get("production_session_issued") is not False
            or biometric.get("protected_action_authorized") is not False
            or biometric.get("verified") is not True):
        stages.append({"stage": "identity_decision", "accepted": False,
                       "status": "REJECTED"})
        return _result(claimed_identity, outcome="BIOMETRIC_REJECTED", stages=stages)

    stages.append({"stage": "identity_decision", "accepted": True,
                   "status": "VERIFIED_FOR_ACADEMIC_DEMO",
                   "fusion_policy": THREE_MODALITY_FUSION_POLICY})

    identities = command_bundle.get("identities") if isinstance(command_bundle, dict) else None
    if (not isinstance(command_bundle, dict)
            or command_bundle.get("academic_demo_only") is not True
            or command_bundle.get("dataset_source") != "Team Isolated Commands"
            or not isinstance(identities, dict)
            or set(identities) != set(OFFICIAL_TEAM_IDENTITIES)
            or set(command_bundle.get("classes", [])) != set(ISOLATED_COMMAND_WORDS)):
        stages.append({"stage": "command_model", "accepted": False,
                       "status": "COMMAND_MODEL_UNAVAILABLE"})
        return _result(claimed_identity, outcome="COMMAND_MODEL_UNAVAILABLE", stages=stages,
                       identity_decision="VERIFIED_FOR_ACADEMIC_DEMO")
    if not isinstance(command_audio, (bytes, bytearray, memoryview)) or not command_audio:
        stages.append({"stage": "command_input", "accepted": False,
                       "status": "MISSING_COMMAND"})
        return _result(claimed_identity, outcome="COMMAND_REJECTED", stages=stages,
                       identity_decision="VERIFIED_FOR_ACADEMIC_DEMO")

    try:
        prediction = recognize_isolated_command(
            bytes(command_audio), claimed_identity, bundle=command_bundle,
        )
    except Exception:
        prediction = None
    command = prediction.get("command") if isinstance(prediction, dict) else None
    accepted = (isinstance(prediction, dict)
                and prediction.get("accepted") is True
                and prediction.get("identity") == claimed_identity
                and command in ISOLATED_COMMAND_WORDS)
    try:
        confidence = float(prediction.get("confidence")) if isinstance(prediction, dict) else float("nan")
        threshold = float(identities[claimed_identity].get("confidence_threshold"))
        accepted = accepted and 0.0 <= confidence <= 1.0 and confidence >= threshold
    except (TypeError, ValueError, AttributeError):
        confidence = None
        accepted = False
    stages.append({"stage": "isolated_command", "accepted": accepted,
                   "status": "COMMAND_RECOGNIZED" if accepted else "UNKNOWN_OR_REJECTED",
                   "confidence": confidence})
    if not accepted:
        return _result(claimed_identity, outcome="COMMAND_REJECTED", stages=stages,
                       command=command, identity_decision="VERIFIED_FOR_ACADEMIC_DEMO")

    role = users[claimed_identity].get("role") if isinstance(users[claimed_identity], dict) else None
    permission = authorize_command(command, role, identity_verified=True)
    stages.append({"stage": "permission", "accepted": permission["accepted"],
                   "status": "AUTHORIZED_FOR_DEMO" if permission["accepted"] else "ROLE_DENIED",
                   "reason": permission["reason"]})
    if not permission["accepted"]:
        return _result(claimed_identity, outcome="ROLE_DENIED", stages=stages,
                       command=command, spoken_word=prediction.get("spoken_word"),
                       confidence=prediction.get("confidence"), permission_status="DENIED",
                       identity_decision="VERIFIED_FOR_ACADEMIC_DEMO")

    return _result(
        claimed_identity, outcome="DEMO_ACTION_READY", stages=stages,
        command=command, spoken_word=prediction.get("spoken_word"),
        confidence=prediction.get("confidence"),
        permission_status="AUTHORIZED_FOR_DEMO",
        action_result=_DEMO_ACTION_RESULTS[command],
        identity_decision="VERIFIED_FOR_ACADEMIC_DEMO",
    )
