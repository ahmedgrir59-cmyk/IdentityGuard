"""Explicit opt-in, local-only *academic demo* enrollment and candidate training.

Never issues verified sessions or command permissions, and never activates models.
Do not run on a network-exposed Streamlit server.
"""
from __future__ import annotations

import os
import json
import hashlib
from collections import defaultdict
from pathlib import Path
from threading import RLock

from .store import DATA, ARTIFACTS, add_session, list_users, save_user, sessions, _safe_id
from .trainer import new_team_candidate_dir, train_all

DEMO_ENV = "IDENTITYGUARD_LOCAL_DEMO"
_REGISTRATION_LOCK = RLock()
_HOLDOUT_MANIFEST_NAME = "simple_demo_frozen_holdout.json"


def require_local_demo():
    if os.environ.get(DEMO_ENV) != "1":
        raise PermissionError("Local academic demo is disabled. Run run_simple_demo.cmd on this computer.")


def register_demo_identity(identifier: str, display_name: str, *, consent: bool) -> str:
    """Register a *Guest* identity for a local classroom demonstration only."""
    require_local_demo()
    if consent is not True:
        raise ValueError("The person must explicitly consent to biometric collection.")
    identifier = _safe_id(identifier)
    if identifier in list_users():
        raise ValueError("This ID already exists. Select Existing person to add new samples.")
    # Never permit a self-registered role with management or command privileges.
    save_user(identifier, display_name, "Guest")
    return identifier


def save_demo_pair(identifier: str, face_bytes: bytes | None,
                   voice_bytes: bytes | None, *, consent: bool) -> str:
    """Validate actual media, reject duplicate samples, and save a consented pair."""
    require_local_demo()
    if consent is not True:
        raise ValueError("The person must explicitly consent to biometric collection.")
    identifier = _safe_id(identifier)
    if identifier not in list_users():
        raise ValueError("Register the identity before saving a pair.")
    if not face_bytes or not voice_bytes:
        raise ValueError("Capture both a fresh face image and a WAV voice recording.")
    return add_session(
        identifier, face_bytes, voice_bytes,
        metadata={"enrollment_type": "local_classroom_demo",
                  "consent_confirmed": True,
                  "face_voice_verification": "NOT_PERFORMED_DEMO_COLLECTION"},
    )


def _rollback_empty_guest(identifier: str, display_name: str) -> bool:
    """Remove only *our newly created* Guest when no session data exists.

    Never delete an established identity or any associated biometric data.
    """
    users = list_users()
    if users.get(identifier) != {"name": display_name.strip(), "role": "Guest"}:
        return False
    person_folder = DATA / "sessions" / identifier
    if person_folder.exists() and any(person_folder.iterdir()):
        return False
    users.pop(identifier)
    path = DATA / "users.json"
    temporary = path.with_name(path.name + ".demo_rollback.tmp")
    temporary.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return True


def register_and_save_demo_pair(identifier: str, display_name: str,
                                face_bytes: bytes | None, voice_bytes: bytes | None,
                                *, consent: bool) -> tuple[str, str]:
    """Atomic from the demo user's perspective: no empty identity on failed sample.

    Only this local-demo registration route is changed. Existing-user samples and
    the normal verified/enrollment routes retain their prior behavior.
    """
    require_local_demo()
    if consent is not True:
        raise ValueError("The person must explicitly consent to biometric collection.")
    if not face_bytes or not voice_bytes:
        raise ValueError("Capture both a fresh face image and a WAV voice recording.")
    identifier = _safe_id(identifier)
    with _REGISTRATION_LOCK:
        register_demo_identity(identifier, display_name, consent=True)
        try:
            sample_id = save_demo_pair(identifier, face_bytes, voice_bytes, consent=True)
        except Exception as exc:
            try:
                undone = _rollback_empty_guest(identifier, display_name)
            except OSError as rollback_error:
                raise RuntimeError(
                    "Sample save failed, and the new Guest could not be rolled back safely. "
                    "Check the local enrollment before trying again."
                ) from rollback_error
            if not undone:
                raise RuntimeError(
                    "Sample save failed, and enrollment has data or changed state; "
                    "the new Guest was preserved for manual review."
                ) from exc
            raise
    return identifier, sample_id


def _session_identity_map() -> dict[str, str]:
    rows = sessions()
    result = {}
    for row in rows:
        sid = str(row["id"])
        identity = str(row["person"])
        if sid in result:
            raise ValueError("Duplicate session identifiers prevent safe holdout partitioning.")
        result[sid] = identity
    return result


def _prior_demo_holdout() -> list[str] | None:
    """Read the pinned split or bootstrap it from a previous staged candidate.

    Never silently replace a broken persisted holdout with a fresh split.
    """
    manifest = ARTIFACTS / _HOLDOUT_MANIFEST_NAME
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if (payload.get("format") != "identityguard-demo-frozen-test-v1"
                or not isinstance(payload.get("test_session_ids"), list)):
            raise ValueError("Saved demo holdout manifest is invalid; do not retrain until reviewed.")
        return list(map(str, payload["test_session_ids"]))
    candidates = ARTIFACTS / "team_candidates"
    if candidates.is_dir():
        for candidate in sorted(candidates.glob("candidate_*"), reverse=True):
            metrics = candidate / "metrics.json"
            if not metrics.is_file():
                continue
            try:
                report = json.loads(metrics.read_text(encoding="utf-8"))
                prior = report.get("partition_session_ids", {}).get("test")
                if isinstance(prior, list) and prior and all(isinstance(x, str) for x in prior):
                    return prior
            except (OSError, ValueError, AttributeError):
                continue
    return None


def _extended_frozen_holdout(previous: list[str] | None) -> list[str] | None:
    """Freeze prior test IDs across added identities, with a new identity test sample.

    New test IDs are selected deterministically from that person's recorded
    sessions, with at least two training/validation samples left over.
    """
    if previous is None:
        return None  # The first training establishes the baseline test cohort.
    current = _session_identity_map()
    if len(previous) != len(set(previous)) or any(sid not in current for sid in previous):
        raise ValueError("Frozen test sessions are missing/duplicated; refusing to shift the evaluation cohort.")
    by_person = defaultdict(list)
    for sid, identity in current.items():
        by_person[identity].append(sid)
    held = list(previous)
    covered = {current[sid] for sid in previous}
    for identity in sorted(by_person):
        if identity in covered:
            continue
        own = by_person[identity]
        if len(own) < 4:
            # The underlying trainer will also refuse training, but this message
            # makes the required next enrollment step more obvious.
            raise ValueError(f"{identity} needs at least four valid paired sessions before retraining.")
        # Stable order independent of file enumeration or other people's data.
        ranked = sorted(own, key=lambda sid: (hashlib.sha256((identity + ':' + sid).encode()).digest(), sid))
        held.extend(ranked[:min(max(1, len(own) // 4), len(own) - 3)])
    return held


def _persist_demo_holdout(session_ids: list[str]):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / _HOLDOUT_MANIFEST_NAME
    payload = {"format": "identityguard-demo-frozen-test-v1", "test_session_ids": session_ids}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def train_demo_candidate() -> tuple[Path, dict]:
    """Train the whole roster without changing active models or prior holdout IDs."""
    require_local_demo()
    holdout = _extended_frozen_holdout(_prior_demo_holdout())
    candidate = new_team_candidate_dir()
    if holdout is None:
        _, report = train_all(artifact_dir=candidate)
    else:
        _, report = train_all(artifact_dir=candidate, test_session_ids=holdout)
    actual = report.get("partition_session_ids", {}).get("test")
    if isinstance(actual, list) and actual:
        _persist_demo_holdout(list(map(str, actual)))
    return candidate, report


def assign_demo_fingerprint_if_available(identity: str) -> str:
    """Assign an unused hypothetical SOCOFing subject, preserving all earlier mappings.

    Fails explicitly if there is no usable saved SOCOFing matcher/dataset.
    A dataset assignment is NEVER a physical biometric verification.
    """
    require_local_demo()
    from .fingerprint_simulation import FingerprintSimulationRegistry
    admins = [key for key, row in list_users().items() if row.get("role") == "Admin"]
    if not admins:
        raise ValueError("No existing Admin identity to attribute the classroom simulation assignment.")
    registry = FingerprintSimulationRegistry(users=list_users())
    assigned = registry.assign_next_registered_identity(
        identity, administrator_id=admins[0], explicit_confirmation=True,
    )
    return str(assigned["source_subject_id"])
