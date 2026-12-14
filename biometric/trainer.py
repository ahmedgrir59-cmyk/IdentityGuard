"""Train/compare classical models with identity-disjoint *sample* partitions.

There is no deep learning. Session IDs never cross train/validation/test.
Verification is evaluated on claimed-identity trials, not only name prediction.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import sqrt, ceil
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import face_features, voice_features, fingerprint_features
from .store import sessions, list_users, ARTIFACTS, FINGERPRINT_LABELS

MIN_TEST_SESSIONS_PER_IDENTITY = 3
MIN_TRAINING_SESSIONS_PER_IDENTITY = 4
OFFICIAL_TEAM_IDENTITIES = ("person_a_01", "person_b_04", "person_c_03")
OFFICIAL_SESSION_APPROVAL_FORMAT = "identityguard-official-session-approval-v1"
RECORDING_EVENT_MANIFEST_FORMAT = "identityguard-recording-event-groups-v1"
VOICE_AUDIT_ROOT = None
VERIFIED_CORRECTION_SESSION_IDS = {
    "634a2863ecd2", "8ad34f0888cc", "2548dfc4e61c",
    "6d57fda35301", "dc211b542a3e",
}


class TrainingReadinessError(ValueError):
    """Training cannot proceed without silently dropping registered identities."""

    def __init__(self, report: dict):
        self.report = report
        blocked = [
            f"{identity}: {row['valid_sessions']} valid / {row['eligible_sessions']} eligible "
            f"(need {MIN_TRAINING_SESSIONS_PER_IDENTITY})"
            for identity, row in report["per_identity"].items()
            if not row["ready"]
        ]
        if len(report["per_identity"]) < 2:
            blocked.append("at least two registered identities are required")
        super().__init__("Training readiness failed: " + "; ".join(blocked))


def _validated_identity_scope(identity_scope, registered_users: dict | None = None
                              ) -> tuple[str, ...] | None:
    """Validate an explicit subset of the account registry without changing it."""
    if identity_scope is None:
        return None
    if not isinstance(identity_scope, (list, tuple)) or not identity_scope:
        raise ValueError("Invalid identity scope: provide a non-empty list or tuple of identity IDs.")
    if any(not isinstance(identity, str) or not identity or identity != identity.strip()
           for identity in identity_scope):
        raise ValueError("Invalid identity scope: every identity ID must be a non-empty string.")
    if len(set(identity_scope)) != len(identity_scope):
        raise ValueError("Invalid identity scope: duplicate identity IDs are not allowed.")
    if registered_users is not None:
        unknown = sorted(set(identity_scope) - set(registered_users))
        if unknown:
            raise ValueError(f"Invalid identity scope: identities are not registered: {unknown}.")
    return tuple(identity_scope)


def _manifest_header_is_reviewed(manifest, expected_format: str) -> bool:
    return bool(
        isinstance(manifest, dict)
        and manifest.get("format") == expected_format
        and manifest.get("owner_reviewed") is True
        and str(manifest.get("reviewer_id", "")).strip()
        and str(manifest.get("review_evidence_reference", "")).strip()
    )


def validate_recording_event_partitions(partitions: dict,
                                        event_groups: dict[str, str]) -> None:
    """Reject sitting/event groups that cross train, validation, or holdout."""
    if not isinstance(partitions, dict) or set(partitions) != {"train", "validation", "holdout"}:
        raise ValueError("Event-disjoint evaluation requires train, validation, and holdout partitions.")
    owner_by_session = {}
    for name in ("train", "validation", "holdout"):
        values = partitions[name]
        if not isinstance(values, (list, tuple)):
            raise ValueError("Recording-event partitions must contain session ID lists.")
        for session_id in values:
            session_id = str(session_id)
            if not session_id or session_id in owner_by_session:
                raise ValueError("Session IDs in recording-event partitions must be non-empty and unique.")
            owner_by_session[session_id] = name
    if not isinstance(event_groups, dict) or set(event_groups) != set(owner_by_session):
        raise ValueError("Every approved session must have exactly one reviewed recording-event assignment.")
    partition_by_event = {}
    for session_id, partition in owner_by_session.items():
        event_id = event_groups.get(session_id)
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError(f"Session {session_id} has no reviewed recording-event ID.")
        previous = partition_by_event.setdefault(event_id, partition)
        if previous != partition:
            raise ValueError("Recording event/sitting overlap across train, validation, and holdout is prohibited.")


def validate_official_training_inputs(*, canonical_records: list[dict], records: list[dict] | None,
                                      approved_session_ids, session_approval_manifest: dict,
                                      recording_event_manifest: dict,
                                      partition_session_ids: dict | None = None,
                                      require_event_disjoint: bool = True
                                      ) -> tuple[list[dict], dict[str, str]]:
    """Validate owner-reviewed official session intake without trusting caller records."""
    if not isinstance(approved_session_ids, (list, tuple)) or not approved_session_ids:
        raise ValueError("Official training requires a non-empty approved_session_ids allowlist.")
    ids = list(approved_session_ids)
    if any(not isinstance(value, str) or not value or value != value.strip() for value in ids):
        raise ValueError("Approved session IDs must be non-empty exact strings.")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate session IDs are not allowed in the official allowlist.")
    if not _manifest_header_is_reviewed(
            session_approval_manifest, OFFICIAL_SESSION_APPROVAL_FORMAT):
        raise ValueError("Official session approval manifest is missing or not owner-reviewed.")
    if not _manifest_header_is_reviewed(
            recording_event_manifest, RECORDING_EVENT_MANIFEST_FORMAT):
        raise ValueError("Recording-event mapping is missing or not owner-reviewed.")

    if not isinstance(canonical_records, (list, tuple)):
        raise ValueError("Canonical storage session inventory is invalid.")
    canonical_by_id = {}
    for row in canonical_records:
        if not isinstance(row, dict):
            raise ValueError("Canonical storage contains an invalid session record.")
        session_id = str(row.get("id", ""))
        if not session_id or session_id in canonical_by_id:
            raise ValueError("Canonical storage session IDs are missing or duplicated.")
        canonical_by_id[session_id] = row
    missing = sorted(set(ids) - set(canonical_by_id))
    if missing:
        raise ValueError(f"Approved session IDs do not exist in corrected storage inventory: {missing}.")

    partition_lists = partition_session_ids
    partition_by_id = None
    if partition_lists is None:
        if require_event_disjoint:
            raise ValueError("Event-disjoint official training requires explicit session partitions.")
    else:
        if not isinstance(partition_lists, dict) or set(partition_lists) != {"train", "validation", "holdout"}:
            raise ValueError("Official training requires explicit train/validation/holdout session partitions.")
        flattened = [str(value) for name in ("train", "validation", "holdout")
                     for value in partition_lists[name]] if all(
                         isinstance(partition_lists[name], (list, tuple))
                         for name in ("train", "validation", "holdout")) else []
        if len(flattened) != len(ids) or len(flattened) != len(set(flattened)) or set(flattened) != set(ids):
            raise ValueError("Explicit partitions must cover the approved session allowlist exactly once.")
        partition_by_id = {str(session_id): name for name in ("train", "validation", "holdout")
                           for session_id in partition_lists[name]}

    approval_rows = session_approval_manifest.get("sessions")
    if not isinstance(approval_rows, list):
        raise ValueError("Official session approval manifest must contain session rows.")
    approvals = {}
    for row in approval_rows:
        if not isinstance(row, dict):
            raise ValueError("Official session approval contains an invalid row.")
        session_id = str(row.get("session_id", ""))
        if not session_id or session_id in approvals:
            raise ValueError("Official session approvals contain missing or duplicate session IDs.")
        approvals[session_id] = row
    if set(approvals) != set(ids):
        raise ValueError("Approval manifest session IDs must match the explicit allowlist exactly.")

    caller_by_id = None
    if records is not None:
        if not isinstance(records, (list, tuple)):
            raise ValueError("Caller-provided training records must be a session list.")
        caller_by_id = {}
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("Caller-provided training records contain an invalid row.")
            session_id = str(row.get("id", ""))
            if not session_id or session_id in caller_by_id:
                raise ValueError("Caller-provided records contain missing or duplicate session IDs.")
            caller_by_id[session_id] = row
        if set(caller_by_id) != set(ids):
            raise ValueError("Caller-provided records must match the approved session allowlist exactly.")

    selected, event_groups = [], {}
    for session_id in ids:
        source = canonical_by_id[session_id]
        identity = str(source.get("person", ""))  # store.sessions() applies saved label corrections first.
        if identity not in OFFICIAL_TEAM_IDENTITIES:
            raise ValueError(f"Corrected session ownership is outside the official identity scope: {session_id}.")
        approval = approvals[session_id]
        if approval.get("identity_id") != identity:
            raise ValueError(f"Approved identity does not match corrected stored ownership for {session_id}.")
        if approval.get("consent_confirmed") is not True:
            raise ValueError(f"Affirmative consent is not confirmed for session {session_id}.")
        if (approval.get("consent_scope") != "training_and_evaluation"
                or not str(approval.get("consent_evidence_reference", "")).strip()
                or approval.get("consent_verification_status") != "APPROVED"
                or not str(approval.get("consent_reviewer_id", "")).strip()
                or str(approval.get("consent_reviewer_id", "")).strip()
                == str(approval.get("collector_id", "")).strip()):
            raise ValueError(f"Verifiable training/evaluation consent evidence is missing for {session_id}.")
        stored_consent = source.get("consent_confirmed")
        if stored_consent is False:
            raise ValueError(f"Stored consent is explicitly negative for session {session_id}.")
        if (source.get("consent_scope") is not None
                and source.get("consent_scope") != approval.get("consent_scope")):
            raise ValueError(f"Stored consent scope conflicts with the reviewed manifest for {session_id}.")
        if (source.get("consent_evidence_reference")
                and source.get("consent_evidence_reference")
                != approval.get("consent_evidence_reference")):
            raise ValueError(f"Stored consent evidence conflicts with the reviewed manifest for {session_id}.")
        if stored_consent is not True and not (
                approval.get("independent_consent_evidence_verified") is True
                and bool(str(approval.get("independent_consent_evidence_reference", "")).strip())):
            raise ValueError(
                f"Undocumented consent requires separately verified independent evidence for {session_id}."
            )
        if approval.get("owner_present_confirmed") is not True:
            raise ValueError(f"Owner-confirmed collection provenance is missing for session {session_id}.")
        required_reviews = (
            approval.get("identity_decision") == "APPROVED"
            and approval.get("identity_review_status") == "APPROVED"
            and approval.get("quality_decision") == "APPROVED"
            and approval.get("quality_review_status") == "APPROVED"
            and bool(str(approval.get("identity_authorization_reference", "")).strip())
            and bool(str(approval.get("identity_evidence_reference", "")).strip())
            and len(str(approval.get("quality_review_notes", "")).strip()) >= 8
        )
        collector = str(approval.get("collector_id", "")).strip()
        consent_reviewer = str(approval.get("consent_reviewer_id", "")).strip()
        identity_reviewer = str(approval.get("identity_reviewer_id", "")).strip()
        quality_reviewer = str(approval.get("quality_reviewer_id", "")).strip()
        if consent_reviewer in {collector, identity_reviewer, quality_reviewer}:
            raise ValueError(f"Consent verification must be independently reviewed for {session_id}.")
        if (not required_reviews or not collector or not identity_reviewer or not quality_reviewer
                or len({collector, identity_reviewer, quality_reviewer}) != 3):
            raise ValueError(f"Independent identity/quality review or provenance is incomplete for {session_id}.")
        if (partition_by_id is not None
                and approval.get("intended_partition") != partition_by_id[session_id]):
            raise ValueError(f"Reviewed intended partition disagrees with assigned partition for {session_id}.")

        if caller_by_id is not None:
            supplied = caller_by_id[session_id]
            for key in ("person", "stored_person", "label_override_applied", "face", "voice",
                        "fingerprint", "fingerprint_label", "consent_confirmed",
                        "consent_scope", "consent_evidence_reference"):
                if supplied.get(key) != source.get(key):
                    raise ValueError(f"Caller record {session_id} differs from canonical storage field {key}.")

        prepared = dict(source)
        if partition_by_id is not None:
            prepared["training_partition"] = partition_by_id[session_id]
        prepared["training_intake"] = dict(approval)
        selected.append(prepared)

    if {row["person"] for row in selected} != set(OFFICIAL_TEAM_IDENTITIES):
        raise ValueError("The official session allowlist must include all three official identities.")

    event_rows = recording_event_manifest.get("events")
    if not isinstance(event_rows, list):
        raise ValueError("Recording-event manifest must contain reviewed event assignments.")
    for row in event_rows:
        if not isinstance(row, dict):
            raise ValueError("Recording-event manifest contains an invalid assignment.")
        session_id = str(row.get("session_id", ""))
        event_id = row.get("event_id")
        if (not session_id or session_id in event_groups or session_id not in set(ids)
                or not isinstance(event_id, str) or not event_id.strip()):
            raise ValueError("Recording-event assignments contain missing, duplicate, or unknown session mappings.")
        event_groups[session_id] = event_id.strip()
    if set(event_groups) != set(ids):
        raise ValueError("Every approved session requires an owner-reviewed recording-event assignment.")
    if require_event_disjoint:
        validate_recording_event_partitions(partition_lists, event_groups)
    return selected, event_groups


def _voice_audit_file(voice_audit_path=None):
    if voice_audit_path is not None:
        return Path(voice_audit_path)
    audit_root = Path(VOICE_AUDIT_ROOT) if VOICE_AUDIT_ROOT is not None else ARTIFACTS / "private_voice_review"
    candidates = sorted(audit_root.glob(
        "remaining_*/remaining_voice_label_audit_decisions.json"
    )) if audit_root.is_dir() else []
    return candidates[-1] if candidates else None


def build_training_eligibility_manifest(records: list[dict], *, registered_users: dict,
                                         voice_audit_path=None,
                                         evaluation_session_ids=()) -> dict:
    """Build a read-only quality/label gate; source recordings and reviews stay untouched."""
    audit_path = _voice_audit_file(voice_audit_path)
    decisions = {}
    if audit_path is not None and audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Human voice review is unreadable: {exc}") from exc
        if (audit.get("format") != "identityguard-remaining-voice-label-review-v1"
                or not isinstance(audit.get("decisions"), list)):
            raise ValueError("Human voice review has an unsupported or invalid format.")
        for decision in audit["decisions"]:
            if not isinstance(decision, dict):
                raise ValueError("Human voice review contains an invalid decision row.")
            session_id = str(decision.get("session_id", ""))
            if not session_id or session_id in decisions:
                raise ValueError("Human voice review contains missing or duplicate session IDs.")
            decisions[session_id] = decision

    rows = []
    seen = set()
    evaluation_session_ids = set(map(str, evaluation_session_ids))
    for record in records:
        session_id = str(record.get("id", ""))
        identity = str(record.get("person", ""))
        if not session_id or session_id in seen:
            raise ValueError("Training records contain missing or duplicate session IDs.")
        seen.add(session_id)
        decision = decisions.get(session_id)
        flags = sorted(set(map(str, decision.get("quality_flags", [])))) if decision else []
        reasons = []
        eligible = True
        intake = record.get("training_intake")
        intake_identity_reviewer = intake_quality_reviewer = collector = None
        intake_voice_status = None
        if identity not in registered_users:
            eligible = False
            reasons.append("identity_not_registered")
        if isinstance(intake, dict):
            collector = str(intake.get("collector_id", "")).strip()
            intake_identity_reviewer = str(intake.get("identity_reviewer_id", "")).strip()
            intake_quality_reviewer = str(intake.get("quality_reviewer_id", "")).strip()
            remote_authorized = (
                intake.get("remote_registration") is True
                and bool(str(intake.get("remote_invitation_id", "")).strip())
                and intake.get("remote_identity_authorization_status") == "APPROVED"
                and intake.get("identity_authorization_method") == "documented_institution_authorization"
                and bool(str(intake.get("remote_consent_timestamp_utc", "")).strip())
            )
            intake_voice_status = (
                "HUMAN_CONFIRMED"
                if intake.get("identity_decision") == "APPROVED"
                and intake.get("identity_review_status") == "APPROVED"
                else "NOT_REVIEWED"
            )
            required_ok = (
                intake.get("consent_confirmed") is True
                and intake.get("consent_scope") == "training_and_evaluation"
                and bool(str(intake.get("consent_evidence_reference", "")).strip())
                and (intake.get("owner_present_confirmed") is True or remote_authorized)
                and bool(str(intake.get("identity_authorization_reference", "")).strip())
                and intake.get("identity_decision") == "APPROVED"
                and intake.get("identity_review_status") == "APPROVED"
                and intake.get("quality_decision") == "APPROVED"
                and intake.get("quality_review_status") == "APPROVED"
                and bool(collector and intake_identity_reviewer and intake_quality_reviewer)
                and collector not in {intake_identity_reviewer, intake_quality_reviewer}
                and intake_identity_reviewer != intake_quality_reviewer
                and bool(str(intake.get("identity_evidence_reference", "")).strip())
                and len(str(intake.get("quality_review_notes", "")).strip()) >= 8
                and record.get("training_partition") == intake.get("intended_partition")
            )
            if not required_ok:
                eligible = False
                reasons.append("training_intake_missing_consent_authorization_or_independent_reviews")
        elif decision:
            if decision.get("registered_identity_id") != identity:
                eligible = False
                reasons.append("human_review_identity_conflict")
            if (decision.get("voice_review_status") != "identified"
                    or decision.get("reviewed_voice_speaker") != identity):
                eligible = False
                reasons.append("human_voice_identity_unconfirmed_or_mismatch")
            if "unsuitable" in flags:
                eligible = False
                reasons.append("human_quality_flag_unsuitable")
            if "noisy" in flags:
                eligible = False
                reasons.append("human_quality_flag_noisy")
        rows.append({
            "session_id": session_id,
            "identity_id": identity,
            "stored_identity_id": str(record.get("stored_person", identity)),
            "label_override_applied": bool(record.get("label_override_applied")),
            "quality_review_status": str(
                intake.get("quality_review_status") if isinstance(intake, dict)
                else record.get("quality_review_status", "NOT_REVIEWED")
            ),
            "identity_review_status": str(
                intake.get("identity_review_status", "NOT_REVIEWED")
                if isinstance(intake, dict) else "NOT_REVIEWED"
            ),
            "voice_review_status": (
                intake_voice_status if isinstance(intake, dict) else
                "HUMAN_CONFIRMED" if decision else
                "CORRECTED_MAPPING_CROSSCHECKED" if record.get("label_override_applied") else
                "NOT_IN_COMPLETED_VOICE_AUDIT"
            ),
            "collector_id": collector,
            "identity_reviewer_id": intake_identity_reviewer,
            "quality_reviewer_id": intake_quality_reviewer,
            "consent_confirmed": intake.get("consent_confirmed") if isinstance(intake, dict) else None,
            "consent_scope": intake.get("consent_scope") if isinstance(intake, dict) else None,
            "consent_evidence_reference": intake.get("consent_evidence_reference") if isinstance(intake, dict) else None,
            "consent_verification_status": intake.get("consent_verification_status") if isinstance(intake, dict) else None,
            "consent_reviewer_id": intake.get("consent_reviewer_id") if isinstance(intake, dict) else None,
            "independent_consent_evidence_verified": (
                intake.get("independent_consent_evidence_verified") if isinstance(intake, dict) else None
            ),
            "independent_consent_evidence_reference": (
                intake.get("independent_consent_evidence_reference") if isinstance(intake, dict) else None
            ),
            "owner_present_confirmed": intake.get("owner_present_confirmed") if isinstance(intake, dict) else None,
            "identity_authorization_method": intake.get("identity_authorization_method") if isinstance(intake, dict) else None,
            "identity_authorization_reference": intake.get("identity_authorization_reference") if isinstance(intake, dict) else None,
            "identity_evidence_reference": intake.get("identity_evidence_reference") if isinstance(intake, dict) else None,
            "quality_review_notes": intake.get("quality_review_notes") if isinstance(intake, dict) else None,
            "face_sha256": intake.get("face_sha256") if isinstance(intake, dict) else None,
            "voice_sha256": intake.get("voice_sha256") if isinstance(intake, dict) else None,
            "source_provenance": ({
                key: intake.get(key) for key in (
                    "source_kind", "legacy_source_session_id",
                    "legacy_source_candidate_id", "legacy_source_partition",
                    "legacy_source_metadata_sha256", "legacy_source_overlay_sha256",
                    "legacy_source_review_evidence_sha256",
                    "legacy_source_provenance_reference",
                    "remote_registration", "remote_invitation_id",
                    "remote_consent_timestamp_utc",
                    "remote_identity_authorization_status",
                ) if intake.get(key) is not None
            } if isinstance(intake, dict) else None),
            "partition": record.get("training_partition"),
            "quality_flags": flags,
            "eligible": eligible,
            "training_eligible": eligible,
            "evaluation_only": bool(not eligible and session_id in evaluation_session_ids),
            "eligibility_reasons": reasons,
            "feature_validation": "NOT_RUN",
        })
    return {
        "format": "identityguard-training-eligibility-v1",
        "voice_audit_path": str(audit_path) if audit_path else None,
        "registered_identities": sorted(registered_users),
        "sessions": rows,
    }


def inspect_training_readiness(*, records=None, registered_users=None,
                               voice_audit_path=None, evaluation_session_ids=(),
                               identity_scope=None) -> dict:
    """Extract features read-only and report readiness for every registered identity."""
    identity_scope = _validated_identity_scope(identity_scope)
    records = list(sessions() if records is None else records)
    registered_users = list_users() if registered_users is None else registered_users
    identity_scope = _validated_identity_scope(identity_scope, registered_users)
    if identity_scope is not None:
        registered_users = {identity: registered_users[identity]
                            for identity in identity_scope}
        records = [record for record in records
                   if str(record.get("person", "")) in registered_users]
    manifest = build_training_eligibility_manifest(
        records, registered_users=registered_users, voice_audit_path=voice_audit_path,
        evaluation_session_ids=evaluation_session_ids,
    )
    manifest_rows = {row["session_id"]: row for row in manifest["sessions"]}
    extracted, feature_failures = [], []
    for record in records:
        manifest_row = manifest_rows[str(record["id"])]
        if not manifest_row["eligible"] and not manifest_row["evaluation_only"]:
            continue
        try:
            entry = dict(record)
            entry["face_feature"] = face_features(record["face"])
            entry["voice_feature"] = voice_features(record["voice"])
        except (ValueError, OSError, RuntimeError) as exc:
            manifest_row["feature_validation"] = "INVALID"
            manifest_row["eligible"] = False
            manifest_row["eligibility_reasons"].append(f"feature_extraction_failed: {exc}")
            feature_failures.append({"session_id": record["id"], "reason": str(exc)})
            continue
        manifest_row["feature_validation"] = (
            "VALID" if manifest_row["eligible"] else "VALID_EVALUATION_ONLY"
        )
        entry["training_eligible"] = bool(manifest_row["eligible"])
        entry["evaluation_only"] = bool(manifest_row["evaluation_only"])
        extracted.append(entry)

    per_identity = {}
    for identity in sorted(registered_users):
        own_records = [row for row in manifest["sessions"] if row["identity_id"] == identity]
        valid_count = sum(row["feature_validation"] == "VALID" for row in own_records)
        eligible_count = sum(row["eligible"] for row in own_records)
        per_identity[identity] = {
            "registered_sessions": len(own_records),
            "eligible_sessions": eligible_count,
            "valid_sessions": valid_count,
            "excluded_sessions": len(own_records) - valid_count,
            "ready": valid_count >= MIN_TRAINING_SESSIONS_PER_IDENTITY,
        }
    ready = len(per_identity) >= 2 and all(row["ready"] for row in per_identity.values())
    return {
        "ready": ready,
        "minimum_sessions_per_identity": MIN_TRAINING_SESSIONS_PER_IDENTITY,
        "per_identity": per_identity,
        "feature_failures": feature_failures,
        "eligibility_manifest": manifest,
        "_extracted_records": extracted,
        "_source_records": records,
    }


def is_dynamic_candidate_comparable(metrics: dict, bundle: dict,
                                    active_bundle: dict, *, minimum_identities: int = 4) -> bool:
    """Accept a staged corrected candidate that extends (rather than replaces) active classes."""
    candidate_classes = set(bundle.get("classes", []))
    active_classes = set(active_bundle.get("classes", []))
    session_counts = metrics.get("per_person_sessions", {})
    overrides = set(metrics.get("label_overrides_applied", []))
    return bool(
        len(candidate_classes) >= minimum_identities
        and active_classes
        and active_classes.issubset(candidate_classes)
        and set(session_counts) == candidate_classes
        and all(int(session_counts.get(identity, 0)) >= MIN_TRAINING_SESSIONS_PER_IDENTITY
                for identity in candidate_classes)
        and VERIFIED_CORRECTION_SESSION_IDS.issubset(overrides)
    )


class FusionEncoder:
    """Training-only fitted transforms, then equal-block-scaled early concatenation."""

    def __init__(self):
        self.face_scaler = StandardScaler()
        self.face_pca = None
        self.face_low_scaler = StandardScaler()
        self.voice_scaler = StandardScaler()
        self.fitted = False

    def fit(self, faces: np.ndarray, voices: np.ndarray):
        standardized = self.face_scaler.fit_transform(faces)
        n_components = min(16, len(faces) - 1, faces.shape[1])
        self.face_pca = PCA(n_components=n_components, random_state=42)
        reduced = self.face_pca.fit_transform(standardized)
        self.face_low_scaler.fit(reduced)
        self.voice_scaler.fit(voices)
        self.fitted = True
        return self

    def transform(self, faces: np.ndarray, voices: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Fusion encoder has not been fitted")
        face = self.face_low_scaler.transform(
            self.face_pca.transform(self.face_scaler.transform(faces))
        )
        voice = self.voice_scaler.transform(voices)
        return np.hstack([face / sqrt(face.shape[1]),
                          voice / sqrt(voice.shape[1])]).astype(np.float32)


def build_classifier(algorithm: str, modality: str, n_train: int, n_features: int):
    # High-dimensional visual descriptors are reduced *inside* training only.
    steps = [StandardScaler()]
    if modality in ("face", "fingerprint"):
        steps.append(PCA(n_components=min(16, n_train - 1, n_features), random_state=42))
    if algorithm == "SVM":
        steps.append(SVC(kernel="rbf", C=3.0, gamma="scale",
                         probability=True, class_weight="balanced", random_state=42))
    elif algorithm == "Random Forest":
        steps.append(RandomForestClassifier(n_estimators=160, max_depth=None,
                                            class_weight="balanced", random_state=42,
                                            n_jobs=1))
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return make_pipeline(*steps)


def identity_trials(probabilities: np.ndarray, actual: np.ndarray, classes: list[str]):
    """Each held-out sample is tested against every claim, including impostor claims."""
    truths = []
    scores = []
    for i, actual_identity in enumerate(actual):
        for c, claim in enumerate(classes):
            truths.append(int(actual_identity == claim))
            scores.append(float(probabilities[i, c]))
    return np.array(truths, dtype=np.int32), np.array(scores, dtype=np.float64)


def verification_acceptance_matrix(probabilities: np.ndarray, classes: list[str],
                                   threshold: float) -> np.ndarray:
    """Mirror runtime verification: a claim must be top prediction and clear threshold."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Probability matrix and identity classes do not align.")
    if not np.isfinite(probabilities).all() or not np.isfinite(float(threshold)) or float(threshold) < 0.0:
        raise ValueError("Probabilities or verification threshold are invalid.")
    winners = np.argmax(probabilities, axis=1)
    claim_indices = np.arange(len(classes))[None, :]
    return (probabilities >= float(threshold)) & (winners[:, None] == claim_indices)


def metric_dict(y_true, y_pred) -> dict[str, float | int | list]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "far": round(float(fp / max(fp + tn, 1)), 4),
        "frr": round(float(fn / max(fn + tp, 1)), 4),
        "tar": round(float(tp / max(tp + fn, 1)), 4),
        "tnr": round(float(tn / max(tn + fp, 1)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "genuine_trials": int(tp + fn),
        "impostor_trials": int(tn + fp),
    }


def choose_threshold(probabilities: np.ndarray, actual: np.ndarray,
                     classes: list[str]) -> tuple[float, float]:
    truths, scores = identity_trials(probabilities, actual, classes)
    sorted_scores = np.unique(np.r_[0.0, scores, 1.0])
    midpoints = (sorted_scores[:-1] + sorted_scores[1:]) / 2
    candidates = np.r_[0.0, midpoints, 1.00001]
    best_threshold, best_objective = 0.5, -1.0
    for threshold in candidates:
        decision = verification_acceptance_matrix(
            probabilities, classes, float(threshold)
        ).ravel().astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(truths, decision, labels=[0, 1]).ravel()
        tar = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        far = fp / max(fp + tn, 1)
        # Optimize balanced verification, with a small penalty for false accepts.
        objective = 0.5 * (tar + tnr) - 0.03 * far
        if objective > best_objective + 1e-10 or (
            abs(objective - best_objective) <= 1e-10 and threshold > best_threshold
        ):
            best_threshold, best_objective = float(threshold), float(objective)
    return round(best_threshold, 6), best_objective


def probabilities_in_order(model, x, classes: list[str]) -> np.ndarray:
    raw = model.predict_proba(x)
    result = np.zeros((len(x), len(classes)), dtype=np.float64)
    for j, c in enumerate(model.classes_):
        result[:, classes.index(str(c))] = raw[:, j]
    return result


def new_team_run_dir() -> Path:
    """Reserve an empty Team run directory without replacing prior artifacts."""
    parent = ARTIFACTS / "team_runs"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = parent / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = parent / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def new_team_candidate_dir() -> Path:
    """Reserve a versioned candidate directory excluded from active model discovery."""
    parent = ARTIFACTS / "team_candidates"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("candidate_%Y%m%dT%H%M%S%fZ")
    candidate = parent / stamp
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def team_candidate_dirs() -> list[Path]:
    parent = ARTIFACTS / "team_candidates"
    if not parent.is_dir():
        return []
    return sorted(
        (path for path in parent.glob("candidate_*")
         if (path / "models.joblib").is_file() and (path / "metrics.json").is_file()),
        key=lambda path: path.name, reverse=True,
    )


def _path_within_artifacts(relative_path: str | None) -> Path | None:
    if not relative_path:
        return None
    root = ARTIFACTS.resolve()
    candidate = (root / relative_path).resolve()
    if candidate == root or root not in candidate.parents:
        return None
    if not (candidate / "models.joblib").is_file() or not (candidate / "metrics.json").is_file():
        return None
    return candidate


def validate_team_candidate_activation_evidence(
        candidate_dir: str | Path, *, evaluation_report_path: str | Path | None = None,
        training_eligibility_path: str | Path | None = None) -> bool:
    """Validate candidate, holdout, and review evidence without changing activation state."""
    _validated_candidate_evidence(
        candidate_dir, evaluation_report_path=evaluation_report_path,
        training_eligibility_path=training_eligibility_path,
    )
    return True


def _validated_candidate_evidence(candidate_dir: str | Path, *,
                                  evaluation_report_path: str | Path | None,
                                  training_eligibility_path: str | Path | None):
    candidate = Path(candidate_dir).resolve()
    candidate_root = (ARTIFACTS / "team_candidates").resolve()
    if candidate_root not in candidate.parents:
        raise ValueError("Only versioned Team candidates can be activated.")
    if not (candidate / "models.joblib").is_file() or not (candidate / "metrics.json").is_file():
        raise ValueError("Candidate model and metrics files are both required.")
    report = load_metrics(candidate)
    bundle = load_models(candidate)
    if not report or not bundle:
        raise ValueError("Candidate model bundle or evaluation report could not be loaded.")

    external_evaluation = None
    if evaluation_report_path is not None:
        external_evaluation = _validate_external_evaluation_report(
            candidate, report, bundle, Path(evaluation_report_path),
        )
    else:
        if report.get("evaluation_status") == "INSUFFICIENT_EVALUATION":
            raise ValueError(
                "INSUFFICIENT_EVALUATION: a separately generated reviewed holdout report is required."
            )
        if report.get("evaluation_status") != "PRELIMINARY_EVALUATION":
            raise ValueError("Candidate evaluation is not complete enough for activation.")

    review_path = Path(training_eligibility_path) if training_eligibility_path else None
    _require_approved_candidate_reviews(candidate, report, manifest_path=review_path)
    return report, bundle, external_evaluation


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_external_evaluation_report(candidate: Path, metrics: dict, bundle: dict,
                                          report_path: Path) -> dict:
    artifacts = ARTIFACTS.resolve()
    report_root = (artifacts / "evaluations" / candidate.name).resolve()
    report_path = report_path.resolve()
    if report_root not in report_path.parents or not report_path.is_file():
        raise ValueError("External evaluation report must be under artifacts/evaluations/<candidate>.")
    try:
        evidence = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"External evaluation report is unreadable: {exc}") from exc
    checksum_path = report_path.with_suffix(report_path.suffix + ".sha256")
    try:
        recorded_report_hash = checksum_path.read_text(encoding="ascii").strip().split()[0]
    except (OSError, IndexError) as exc:
        raise ValueError("External evaluation report integrity checksum is missing.") from exc
    if recorded_report_hash != _sha256_file(report_path):
        raise ValueError("External evaluation report integrity hash mismatch.")
    if (not isinstance(evidence, dict)
            or evidence.get("format") != "identityguard-staged-holdout-evaluation-v1"):
        raise ValueError("External evaluation report format is unsupported.")

    model_path, metrics_path = candidate / "models.joblib", candidate / "metrics.json"
    expected_candidate_path = candidate.relative_to(artifacts).as_posix()
    if (evidence.get("candidate_name") != candidate.name
            or evidence.get("candidate_path") != expected_candidate_path):
        raise ValueError("External evaluation report does not identify this exact candidate.")
    if (evidence.get("candidate_model_sha256") != _sha256_file(model_path)
            or evidence.get("candidate_metrics_sha256") != _sha256_file(metrics_path)):
        raise ValueError("External evaluation report candidate artifact hash mismatch.")
    if (evidence.get("partition") != "holdout"
            or not isinstance(evidence.get("dataset_id"), str)
            or not evidence.get("dataset_id", "").strip()
            or evidence.get("thresholds_modified") is not False
            or evidence.get("candidate_status_unchanged") is not True
            or evidence.get("authenticated_sessions_created") is not False
            or evidence.get("protected_commands_enabled") is not False):
        raise ValueError("External report provenance or diagnostic-only safeguards are invalid.")

    manifest_value = evidence.get("evaluation_manifest_path")
    manifest_digest = evidence.get("evaluation_manifest_sha256")
    if not isinstance(manifest_value, str) or not isinstance(manifest_digest, str):
        raise ValueError("External report is missing evaluation manifest provenance.")
    manifest_path = Path(manifest_value).resolve()
    if not manifest_path.is_file() or _sha256_file(manifest_path) != manifest_digest:
        raise ValueError("Evaluation manifest hash mismatch or manifest is unavailable.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Evaluation manifest is unreadable: {exc}") from exc
    if (not isinstance(manifest, dict)
            or manifest.get("format") != "identityguard-reviewed-evaluation-v1"
            or manifest.get("partition") != "holdout"
            or manifest.get("dataset_id") != evidence.get("dataset_id")):
        raise ValueError("Evaluation manifest identity, partition, or provenance is invalid.")

    classes = list(bundle.get("classes", []))
    if (not classes or len(set(classes)) != len(classes)
            or set(classes) != set(metrics.get("per_person_sessions", {}))):
        raise ValueError("Candidate identity labels do not match its source training records.")
    if set(classes) != set(list_users()):
        raise ValueError("Candidate identities do not match the current registered identities.")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Evaluation manifest has no holdout samples.")
    counts = Counter()
    sample_ids = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Evaluation manifest contains an invalid sample record.")
        sample_id = sample.get("sample_id")
        identity = sample.get("identity_id")
        collector, reviewer = sample.get("collector_id"), sample.get("reviewer_id")
        if (not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids
                or identity not in classes
                or sample.get("consent_confirmed") is not True
                or sample.get("consent_scope") != "evaluation_only"
                or sample.get("identity_review_status") != "APPROVED"
                or sample.get("quality_review_status") != "APPROVED"
                or not isinstance(collector, str) or not collector.strip()
                or not isinstance(reviewer, str) or not reviewer.strip()
                or collector == reviewer):
            raise ValueError("Evaluation manifest is missing consent or independent identity/quality review.")
        sample_ids.add(sample_id)
        counts[identity] += 1
    raw_counts = evidence.get("sample_counts")
    if (set(counts) != set(classes) or not isinstance(raw_counts, dict)
            or {key: int(value) for key, value in raw_counts.items()} != dict(counts)
            or evidence.get("sample_gate_status") != "MEETS_REPORTING_MINIMUM"
            or int(evidence.get("minimum_samples_per_identity", 0)) < MIN_TEST_SESSIONS_PER_IDENTITY
            or min(counts.values()) < MIN_TEST_SESSIONS_PER_IDENTITY):
        raise ValueError("Holdout sample counts are insufficient or do not match the manifest.")

    mismatch_trials = manifest.get("mismatched_trials")
    try:
        mismatch_count = int(evidence.get("mismatched_trial_count", 0))
        mismatch_accepts = int(evidence.get("mismatched_trial_accepts", -1))
    except (TypeError, ValueError) as exc:
        raise ValueError("Mismatched-trial metrics are invalid.") from exc
    if (not isinstance(mismatch_trials, list) or not mismatch_trials
            or mismatch_count != len(mismatch_trials) or mismatch_accepts != 0):
        raise ValueError("Holdout mismatch evidence is missing or includes an accepted mismatch.")

    hierarchy = evidence.get("hierarchical")
    per_identity = evidence.get("per_identity")
    if (not isinstance(hierarchy, dict) or hierarchy.get("selected_models") != bundle.get("selected")
            or not isinstance(per_identity, dict) or set(per_identity) != set(classes)):
        raise ValueError("External report is missing compatible per-identity Hierarchical results.")
    thresholds = hierarchy.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("External report is missing candidate threshold provenance.")
    for mode in ("face", "voice", "fusion"):
        model_name = bundle.get("selected", {}).get(mode)
        if (mode not in thresholds or mode not in bundle
                or model_name not in bundle[mode]
                or float(thresholds[mode]) != float(bundle[mode][model_name]["threshold"])):
            raise ValueError("External report thresholds do not match the candidate artifacts.")
    for identity in classes:
        row = per_identity[identity]
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(mode), dict)
                       or int(row[mode].get("genuine_samples", -1)) != counts[identity]
                       for mode in ("face", "voice", "hierarchical"))):
            raise ValueError("External report has incomplete identity-level holdout results.")
        if int(row["hierarchical"].get("false_accepts", -1)) != 0:
            raise ValueError("External holdout reports a Hierarchical false accept.")
        # Never activate a model which simply rejects nearly everyone. A
        # zero-impostor-acceptance number alone is NOT evidence that genuine
        # registered people can actually use the verification system.
        try:
            genuine_accepts = int(row["hierarchical"]["genuine_accepts"])
            false_rejects = int(row["hierarchical"]["false_rejects"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("External holdout is missing genuine acceptance evidence.") from exc
        count = counts[identity]
        if (genuine_accepts < 0 or false_rejects < 0
                or genuine_accepts + false_rejects != count):
            raise ValueError("External holdout genuine accept/reject totals are inconsistent.")
        if genuine_accepts < ceil(2 * count / 3):
            raise ValueError(
                f"External holdout has insufficient genuine acceptance for {identity}: "
                f"{genuine_accepts}/{count}; at least two-thirds is required "
                "for preliminary candidate activation."
            )
    return evidence


def activate_team_candidate(candidate_dir: str | Path, *, explicit_approval: bool,
                            evaluation_report_path: str | Path | None = None,
                            training_eligibility_path: str | Path | None = None,
                            authorization_pipeline=None, admin_token: str | None = None,
                            admin_model_revision: str | None = None) -> Path:
    """Promote a reviewed candidate by atomically updating a pointer, never model files."""
    if not explicit_approval:
        raise PermissionError("Explicit approval is required before activating a Team candidate.")

    candidate = Path(candidate_dir).resolve()
    report, bundle, external_evaluation = _validated_candidate_evidence(
        candidate, evaluation_report_path=evaluation_report_path,
        training_eligibility_path=training_eligibility_path,
    )

    classes = bundle.get("classes", [])
    session_counts = report.get("per_person_sessions", {})
    test_counts = report.get("test_sessions_per_identity", {})
    if (not classes or len(set(classes)) != len(classes)
            or set(classes) != set(session_counts)
            or set(classes) != set(test_counts)):
        raise ValueError("Candidate identity labels do not match its training and test records.")
    registered_classes = set(list_users())
    if registered_classes != set(classes):
        missing = sorted(registered_classes - set(classes))
        stale = sorted(set(classes) - registered_classes)
        raise ValueError(
            "Candidate identities do not match the current registry; retrain before activation. "
            f"Missing from candidate: {missing}; no longer registered: {stale}."
        )
    if any(int(session_counts[identity]) < 4 for identity in classes):
        raise ValueError("Every candidate identity needs at least four valid paired sessions.")
    if external_evaluation is None and any(
            int(test_counts[identity]) < MIN_TEST_SESSIONS_PER_IDENTITY for identity in classes):
        raise ValueError("Held-out evaluation is insufficient for at least one candidate identity.")
    if external_evaluation is not None and any(
            int(external_evaluation["sample_counts"][identity]) < MIN_TEST_SESSIONS_PER_IDENTITY
            for identity in classes):
        raise ValueError("External held-out evaluation is insufficient for at least one candidate identity.")

    required_algorithms = {"SVM", "Random Forest"}
    required_modes = ("face", "voice", "fusion")
    for mode in required_modes:
        if (mode not in bundle or not required_algorithms.issubset(bundle[mode])
                or bundle.get("selected", {}).get(mode) not in required_algorithms):
            raise ValueError(f"Candidate is missing a required {mode} SVM/Random Forest branch.")

    metric_rows = report.get("metrics", [])
    for mode in required_modes:
        for algorithm in required_algorithms:
            row = next((item for item in metric_rows
                        if item.get("mode") == mode and item.get("algorithm") == algorithm), None)
            matrix = row.get("identity_confusion_matrix") if row else None
            if (not row or set(row.get("identity_labels", [])) != set(classes)
                    or not isinstance(matrix, list) or len(matrix) != len(classes)
                    or any(not isinstance(line, list) or len(line) != len(classes)
                           for line in matrix)):
                raise ValueError(f"Candidate is missing a valid identity evaluation for {mode}/{algorithm}.")

    if authorization_pipeline is None or not admin_model_revision:
        raise PermissionError("A validated Admin management session is required for candidate activation.")
    try:
        admin_session = authorization_pipeline._active_admin_session(
            admin_token, dataset_source="Team Custom Dataset",
            model_revision=admin_model_revision,
        )
    except (ValueError, PermissionError) as exc:
        raise PermissionError("A validated Admin management session is required for candidate activation.") from exc

    root = ARTIFACTS.resolve()
    old_active = latest_team_artifacts().resolve()
    previous_relative = (
        old_active.relative_to(root).as_posix() if root in old_active.parents else None
    )
    active_relative = candidate.relative_to(root).as_posix()
    pointer = ARTIFACTS / "active_team_model.json"
    payload = {
        "active_candidate": active_relative,
        "previous_active": previous_relative,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    temp_pointer = pointer.with_name(f"{pointer.name}.{uuid4().hex}.tmp")
    try:
        temp_pointer.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_pointer, pointer)
    finally:
        if temp_pointer.exists():
            temp_pointer.unlink()
    authorization_pipeline._log(
        event="team_candidate_activation", identity=admin_session["person"],
        candidate=candidate.name, decision="ACTIVATED",
        reason="explicit Admin approval and candidate evidence gate passed",
        session_ref=admin_session["session_ref"],
    )
    return candidate


def _require_approved_candidate_reviews(candidate: Path, report: dict, *, manifest_path=None) -> None:
    """Fail closed unless every candidate source session has approved reviews."""
    number_sessions = report.get("number_sessions")
    if not isinstance(number_sessions, int) or number_sessions <= 0:
        raise ValueError("Candidate review metadata is missing or invalid.")

    manifest_name = report.get("training_eligibility_manifest", "training_eligibility.json")
    if (not isinstance(manifest_name, str) or not manifest_name
            or Path(manifest_name).name != manifest_name):
        raise ValueError("Candidate review manifest path is invalid.")
    candidate_manifest = candidate / manifest_name
    external_manifest = (ARTIFACTS / "candidate_reviews" / candidate.name / manifest_name).resolve()
    manifest_path = Path(manifest_path).resolve() if manifest_path is not None else None
    if manifest_path is not None and manifest_path not in {
            candidate_manifest.resolve(), external_manifest}:
        raise ValueError("Candidate source review manifest must be in its candidate review location.")
    if manifest_path is None:
        manifest_path = candidate_manifest if candidate_manifest.is_file() else external_manifest
    if not manifest_path.is_file():
        raise ValueError(
            "Candidate review manifest is unavailable; pending reviews cannot be inferred as approved."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Candidate identity review manifest is unavailable: {exc}") from exc
    rows = manifest.get("sessions") if manifest.get("format") == "identityguard-training-eligibility-v1" else None
    if not isinstance(rows, list) or len(rows) != number_sessions or not rows:
        raise ValueError("Candidate identity review manifest is incomplete.")
    partition_ids = report.get("partition_session_ids")
    expected_ids = set()
    if isinstance(partition_ids, dict):
        for partition in ("train", "validation", "test"):
            values = partition_ids.get(partition)
            if not isinstance(values, list):
                raise ValueError("Candidate source session provenance is incomplete.")
            expected_ids.update(map(str, values))
    if len(expected_ids) != number_sessions:
        raise ValueError("Candidate source session provenance does not match its session count.")
    actual_ids = {str(row.get("session_id", "")) for row in rows if isinstance(row, dict)}
    if len(actual_ids) != len(rows) or actual_ids != expected_ids:
        raise ValueError("Candidate review manifest does not cover the exact source sessions.")
    identity_counts = Counter()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Candidate identity review manifest contains an invalid row.")
        identity = row.get("identity_id")
        if identity not in report.get("per_person_sessions", {}):
            raise ValueError("Candidate source review manifest has an invalid identity mapping.")
        identity_counts[identity] += 1
        collector = row.get("collector_id")
        identity_reviewer = row.get("identity_reviewer_id")
        quality_reviewer = row.get("quality_reviewer_id")
        if (row.get("voice_review_status") not in {"HUMAN_CONFIRMED", "CORRECTED_MAPPING_CROSSCHECKED"}
                or row.get("quality_review_status") != "APPROVED"
                or not isinstance(collector, str) or not collector.strip()
                or not isinstance(identity_reviewer, str) or not identity_reviewer.strip()
                or not isinstance(quality_reviewer, str) or not quality_reviewer.strip()
                or collector in {identity_reviewer, quality_reviewer}
                or row.get("eligible") is not True
                or row.get("eligibility_reasons")
                or row.get("feature_validation") not in {"VALID", "VALID_EVALUATION_ONLY"}):
            raise ValueError("Candidate has pending or rejected identity/quality reviews.")
    if dict(identity_counts) != {
            str(identity): int(count) for identity, count in report["per_person_sessions"].items()}:
        raise ValueError("Candidate source review identity counts do not match training records.")


def latest_team_artifacts() -> Path:
    """Read the newest complete Team run, falling back to legacy root artifacts."""
    pointer = ARTIFACTS / "active_team_model.json"
    if pointer.is_file():
        try:
            saved = json.loads(pointer.read_text(encoding="utf-8"))
            active = _path_within_artifacts(saved.get("active_candidate"))
            if active:
                return active
            previous = _path_within_artifacts(saved.get("previous_active"))
            if previous:
                return previous
        except (OSError, json.JSONDecodeError):
            pass
    run_parent = ARTIFACTS / "team_runs"
    runs = sorted(
        (path for path in run_parent.glob("run_*")
         if (path / "models.joblib").is_file() and (path / "metrics.json").is_file()),
        key=lambda path: path.name,
    ) if run_parent.is_dir() else []
    if runs:
        return runs[-1]
    return ARTIFACTS


def _train_branch(train_x, val_x, test_x, train_y, val_y, test_y,
                  modality: str, classes: list[str]):
    out = {}
    reports = []
    for algorithm in ("SVM", "Random Forest"):
        model = build_classifier(algorithm, modality, len(train_x), train_x.shape[1])
        model.fit(train_x, train_y)
        valid_proba = probabilities_in_order(model, val_x, classes)
        threshold, objective = choose_threshold(valid_proba, val_y, classes)
        test_proba = probabilities_in_order(model, test_x, classes)
        truth, test_scores = identity_trials(test_proba, test_y, classes)
        metrics = metric_dict(
            truth, verification_acceptance_matrix(test_proba, classes, threshold).ravel().astype(int)
        )
        identity_predictions = model.predict(test_x)
        identity_matrix = confusion_matrix(test_y, identity_predictions, labels=classes)
        per_identity_metrics = []
        for index, identity in enumerate(classes):
            true_positive = int(identity_matrix[index, index])
            support = int(identity_matrix[index, :].sum())
            predicted = int(identity_matrix[:, index].sum())
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall else 0.0)
            per_identity_metrics.append({
                "identity_id": identity,
                "test_sessions": support,
                "correct": true_positive,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            })
        out[algorithm] = {"model": model, "threshold": threshold,
                          "valid_score": objective}
        reports.append({"mode": modality, "algorithm": algorithm,
                        "threshold": threshold,
                        "identity_labels": list(classes),
                        "identity_accuracy": round(
                            float(accuracy_score(test_y, identity_predictions)), 4
                        ),
                        "identity_confusion_matrix": identity_matrix.astype(int).tolist(),
                        "per_identity_metrics": per_identity_metrics,
                        "test_sessions_per_identity": dict(Counter(map(str, test_y))),
                        **metrics})
    best = max(out, key=lambda k: (out[k]["valid_score"],
                                   -out[k]["threshold"]))
    return out, reports, best


def _valid_split(labels: np.ndarray):
    ids = np.arange(len(labels))
    # With 4 teammates × 4 sessions, a plain 25% of trainval is only 3 samples,
    # which is fewer than the 4 classes and breaks stratified validation.
    n_classes = len(np.unique(labels))
    test_count = max(n_classes, ceil(0.25 * len(labels)))
    trainval, test = train_test_split(
        ids, test_size=test_count, stratify=labels, random_state=42
    )
    validation_count = max(n_classes, ceil(0.25 * len(trainval)))
    train, val = train_test_split(
        trainval, test_size=validation_count, stratify=labels[trainval], random_state=43
    )
    return train, val, test


def _split_with_fixed_test(labels: np.ndarray, session_ids: list[str],
                           held_out_session_ids: list[str] | tuple[str, ...]):
    """Keep a pre-existing test partition out of both candidate fit and validation."""
    if len(session_ids) != len(labels) or len(set(session_ids)) != len(session_ids):
        raise ValueError("Session IDs must uniquely correspond to the training labels.")
    held_out_session_ids = list(held_out_session_ids)
    if not held_out_session_ids or len(set(held_out_session_ids)) != len(held_out_session_ids):
        raise ValueError("Fixed held-out session IDs must be non-empty and unique.")
    positions = {session_id: index for index, session_id in enumerate(session_ids)}
    missing = set(held_out_session_ids) - set(positions)
    if missing:
        raise ValueError(f"Fixed held-out session IDs are missing from the dataset: {sorted(missing)}")
    test = np.asarray([positions[session_id] for session_id in held_out_session_ids], dtype=int)
    test_positions = set(map(int, test))
    trainval = np.asarray([index for index in range(len(labels)) if index not in test_positions], dtype=int)
    classes = set(np.unique(labels))
    test_classes = set(labels[test])
    trainval_counts = Counter(labels[trainval])
    if test_classes != classes:
        raise ValueError("Fixed held-out set must contain at least one session for every identity.")
    if set(trainval_counts) != classes or min(trainval_counts.values()) < 2:
        raise ValueError("Insufficient training/validation sessions after reserving the fixed test set.")
    validation_count = max(len(classes), ceil(0.25 * len(trainval)))
    if validation_count >= len(trainval):
        raise ValueError("Insufficient sessions to keep train, validation, and test separate.")
    relative_train, relative_val = train_test_split(
        np.arange(len(trainval)), test_size=validation_count,
        stratify=labels[trainval], random_state=43,
    )
    return trainval[relative_train], trainval[relative_val], test


def _explicit_partition_indices(labels: np.ndarray, session_ids: list[str],
                                partitions: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate immutable intake assignments and return train, validation, holdout indices."""
    if not isinstance(partitions, dict) or set(partitions) != {"train", "validation", "holdout"}:
        raise ValueError("Explicit partitions must contain train, validation, and holdout ID lists.")
    if len(session_ids) != len(labels) or len(set(session_ids)) != len(session_ids):
        raise ValueError("Explicit partition source IDs must be present and unique.")
    lists = {key: partitions[key] for key in ("train", "validation", "holdout")}
    if any(not isinstance(values, (list, tuple)) for values in lists.values()):
        raise ValueError("Every explicit partition must be an ID list.")
    flat = [str(value) for values in lists.values() for value in values]
    if (len(flat) != len(set(flat)) or set(flat) != set(session_ids)
            or any(not value for value in flat)):
        raise ValueError("Train, validation, and holdout partitions must be disjoint and cover every source ID exactly once.")
    positions = {session_id: index for index, session_id in enumerate(session_ids)}
    result = tuple(np.asarray([positions[str(value)] for value in lists[key]], dtype=int)
                   for key in ("train", "validation", "holdout"))
    classes = set(np.unique(labels))
    minimums = (MIN_TRAINING_SESSIONS_PER_IDENTITY, 3, MIN_TEST_SESSIONS_PER_IDENTITY)
    for name, indices, minimum in zip(("train", "validation", "holdout"), result, minimums):
        counts = Counter(map(str, labels[indices]))
        if set(counts) != classes or any(counts.get(identity, 0) < minimum for identity in classes):
            raise ValueError(
                f"Each identity needs at least {minimum} samples in the {name} partition."
            )
    return result


def _evaluate_hierarchy(bundle, vectors, labels, test_ids, require_fingerprint=False):
    classes = bundle["classes"]
    all_trial_results = []
    for mode in ("face", "voice", "fusion") + (("fingerprint",) if require_fingerprint else ()):
        branch = bundle[mode][bundle["selected"][mode]]
        probs = probabilities_in_order(branch["model"], vectors[mode][test_ids], classes)
        # Match verify._evaluate_stage exactly: both the winning identity and
        # validation-calibrated score threshold must agree with the claim.
        # Comparing score >= threshold alone inflated hierarchy evaluation
        # for wrong-identity claims with a high non-winning probability.
        truth, _ = identity_trials(probs, labels[test_ids], classes)
        decisions = verification_acceptance_matrix(probs, classes, branch["threshold"])
        all_trial_results.append((truth, decisions.ravel()))
    truth = all_trial_results[0][0]
    decision = np.logical_and.reduce([pred for _, pred in all_trial_results]).astype(int)
    return metric_dict(truth, decision)


def train_all(*, artifact_dir: str | Path | None = None,
              test_session_ids: list[str] | tuple[str, ...] | None = None,
              records: list[dict] | None = None,
              partition_session_ids: dict | None = None,
              identity_scope: list[str] | tuple[str, ...] | None = None,
              approved_session_ids: list[str] | tuple[str, ...] | None = None,
              session_approval_manifest: dict | None = None,
              recording_event_manifest: dict | None = None) -> tuple[dict, dict]:
    identity_scope = _validated_identity_scope(identity_scope)
    official_scope_requested = (
        identity_scope is not None
        and len(identity_scope) == len(OFFICIAL_TEAM_IDENTITIES)
        and set(identity_scope) == set(OFFICIAL_TEAM_IDENTITIES)
    )
    if official_scope_requested and (
            approved_session_ids is None or session_approval_manifest is None
            or recording_event_manifest is None or partition_session_ids is None):
        raise ValueError(
            "Official training requires an explicit session allowlist, owner-reviewed consent "
            "and event manifests, and explicit partitions."
        )
    registered_users = list_users() if identity_scope is not None else None
    identity_scope = _validated_identity_scope(identity_scope, registered_users)
    official_scope_requested = (
        identity_scope is not None
        and len(identity_scope) == len(OFFICIAL_TEAM_IDENTITIES)
        and set(identity_scope) == set(OFFICIAL_TEAM_IDENTITIES)
    )
    scoped_users = (
        {identity: registered_users[identity] for identity in identity_scope}
        if identity_scope is not None else None
    )
    if official_scope_requested:
        canonical_records = list(sessions())
        source_records, event_groups = validate_official_training_inputs(
            canonical_records=canonical_records,
            records=records,
            approved_session_ids=approved_session_ids,
            session_approval_manifest=session_approval_manifest,
            recording_event_manifest=recording_event_manifest,
            partition_session_ids=partition_session_ids,
        )
        # Preserve the historical 4/3/3 validator in addition to event grouping.
        source_labels = np.asarray([str(row["person"]) for row in source_records])
        _explicit_partition_indices(
            source_labels, [str(row["id"]) for row in source_records], partition_session_ids,
        )
        validate_recording_event_partitions(partition_session_ids, event_groups)
        records = source_records
    target = (Path(artifact_dir) if artifact_dir is not None else
              new_team_candidate_dir() if identity_scope is not None else ARTIFACTS)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing model artifacts: {target}")
    explicit_partitions = partition_session_ids is not None or records is not None
    if explicit_partitions:
        if records is None or partition_session_ids is None or test_session_ids is not None:
            raise ValueError("Explicit reviewed records require train/validation/holdout IDs and cannot use a second test override.")
        source_records = list(records)
        if identity_scope is not None:
            source_records = [row for row in source_records
                              if str(row.get("person", "")) in scoped_users]
            if not official_scope_requested:
                scoped_session_ids = {str(row.get("id", "")) for row in source_records}
                if (isinstance(partition_session_ids, dict)
                    and set(partition_session_ids) == {"train", "validation", "holdout"}
                    and all(isinstance(partition_session_ids[name], (list, tuple))
                            for name in ("train", "validation", "holdout"))):
                    partition_session_ids = {
                        name: [session_id for session_id in partition_session_ids[name]
                               if str(session_id) in scoped_session_ids]
                        for name in ("train", "validation", "holdout")
                    }
        source_ids = [str(row.get("id", "")) for row in source_records]
        source_labels = np.asarray([str(row.get("person", "")) for row in source_records])
        if not source_records or any(not value for value in source_labels):
            raise ValueError("Explicit reviewed source records are empty or missing identity labels.")
        _explicit_partition_indices(source_labels, source_ids, partition_session_ids)
        if identity_scope is None:
            readiness = inspect_training_readiness(records=source_records)
        else:
            readiness = inspect_training_readiness(
                records=source_records, registered_users=scoped_users,
                identity_scope=identity_scope,
            )
    else:
        if identity_scope is None:
            readiness = inspect_training_readiness(
                evaluation_session_ids=test_session_ids or ()
            )
        else:
            readiness = inspect_training_readiness(
                registered_users=scoped_users, identity_scope=identity_scope,
                evaluation_session_ids=test_session_ids or (),
            )
    extracted = readiness.pop("_extracted_records")
    readiness.pop("_source_records")
    if not extracted:
        raise TrainingReadinessError(readiness)
    if not readiness["ready"]:
        raise TrainingReadinessError(readiness)
    if explicit_partitions:
        expected = {str(row["id"]) for row in source_records}
        actual = {str(row["id"]) for row in extracted}
        if actual != expected or readiness["feature_failures"]:
            raise TrainingReadinessError({**readiness, "ready": False})
    skipped = list(readiness["feature_failures"])
    fingerprint_rejected = []
    for entry in extracted:
        record = entry
        entry["fingerprint_feature"] = None
        entry["fingerprint_label"] = record.get("fingerprint_label")
        if record.get("fingerprint"):
            try:
                entry["fingerprint_feature"] = fingerprint_features(record["fingerprint"])
            except (ValueError, OSError, RuntimeError) as e:
                fingerprint_rejected.append({"session": record["id"], "reason": str(e)})
    counts = Counter(row["person"] for row in extracted)
    registered = set(readiness["per_identity"])
    if set(counts) != registered:
        missing = sorted(registered - set(counts))
        raise TrainingReadinessError({
            **readiness,
            "ready": False,
            "per_identity": {
                identity: {**row, "ready": False} if identity in missing else row
                for identity, row in readiness["per_identity"].items()
            },
        })

    labels = np.array([s["person"] for s in extracted])
    classes = sorted(counts)
    X_face = np.stack([s["face_feature"] for s in extracted])
    X_voice = np.stack([s["voice_feature"] for s in extracted])
    if explicit_partitions:
        train, val, test = _explicit_partition_indices(
            labels, [str(row["id"]) for row in extracted], partition_session_ids,
        )
        split_method = "explicit reviewed train/validation/holdout partitions"
    elif test_session_ids is None:
        train, val, test = _valid_split(labels)
        split_method = "stratified deterministic session split"
    else:
        train, val, test = _split_with_fixed_test(
            labels, [str(row["id"]) for row in extracted], test_session_ids
        )
        split_method = "fixed prior production holdout; deterministic stratified train/validation"
    test_counts = Counter(str(labels[index]) for index in test)
    minimum_test_count = min(test_counts.get(person, 0) for person in classes)
    evaluation_status = (
        "INSUFFICIENT_EVALUATION"
        if minimum_test_count < MIN_TEST_SESSIONS_PER_IDENTITY
        else "PRELIMINARY_EVALUATION"
    )
    vectors: dict[str, np.ndarray] = {"face": X_face, "voice": X_voice}
    fusion_encoder = FusionEncoder().fit(X_face[train], X_voice[train])
    vectors["fusion"] = fusion_encoder.transform(X_face, X_voice)
    raw_fingerprint_records = [s for s in extracted
                               if s["fingerprint_feature"] is not None]
    labels_by_person: dict[str, set[str]] = {}
    for row in raw_fingerprint_records:
        finger_label = row.get("fingerprint_label")
        if finger_label in FINGERPRINT_LABELS:
            labels_by_person.setdefault(row["person"], set()).add(finger_label)
    inconsistent_fingerprint_people = {
        person for person, finger_labels in labels_by_person.items()
        if len(finger_labels) != 1
    }
    fingerprint_label_issues = [
        {"session": row["id"], "person": row["person"],
         "fingerprint_label": row.get("fingerprint_label"),
         "reason": ("finger label missing or invalid"
                    if row.get("fingerprint_label") not in FINGERPRINT_LABELS
                    else "identity has inconsistent declared finger labels")}
        for row in raw_fingerprint_records
        if (row.get("fingerprint_label") not in FINGERPRINT_LABELS
            or row["person"] in inconsistent_fingerprint_people)
    ]
    fingerprint_records = [
        row for row in raw_fingerprint_records
        if (row.get("fingerprint_label") in FINGERPRINT_LABELS
            and row["person"] not in inconsistent_fingerprint_people)
    ]
    fingerprint_counts = Counter(s["person"] for s in fingerprint_records)
    has_fingerprint_model = (
        all(fingerprint_counts.get(person, 0) >= 4 for person in classes)
        and all(len(labels_by_person.get(person, set())) == 1 for person in classes)
    )
    has_complete_fingerprints = (
        len(fingerprint_records) == len(extracted)
        and all(len(labels_by_person.get(person, set())) == 1 for person in classes)
    )
    bundle: dict[str, Any] = {"classes": classes, "fusion_encoder": fusion_encoder,
                              "selected": {}, "has_fingerprints": has_fingerprint_model}
    reports = []
    for mode in vectors:
        x = vectors[mode]
        models, model_reports, selected = _train_branch(
            x[train], x[val], x[test], labels[train], labels[val], labels[test], mode, classes
        )
        bundle[mode] = models
        bundle["selected"][mode] = selected
        reports.extend(model_reports)
    hierarchy = _evaluate_hierarchy(bundle, vectors, labels, test)
    reports.append({"mode": "hierarchical", "algorithm": "sequential AND",
                    "threshold": None, **hierarchy})
    fingerprint_split_ids = None
    if has_fingerprint_model:
        fingerprint_labels = np.asarray([s["person"] for s in fingerprint_records])
        fingerprint_vectors = np.stack([s["fingerprint_feature"] for s in fingerprint_records])
        if has_complete_fingerprints:
            fingerprint_train, fingerprint_val, fingerprint_test = train, val, test
            # In the complete case the records keep the same order as extracted.
        else:
            fingerprint_train, fingerprint_val, fingerprint_test = _valid_split(fingerprint_labels)
        models, fingerprint_reports, selected = _train_branch(
            fingerprint_vectors[fingerprint_train], fingerprint_vectors[fingerprint_val],
            fingerprint_vectors[fingerprint_test], fingerprint_labels[fingerprint_train],
            fingerprint_labels[fingerprint_val], fingerprint_labels[fingerprint_test],
            "fingerprint", classes,
        )
        bundle["fingerprint"] = models
        bundle["selected"]["fingerprint"] = selected
        reports.extend(fingerprint_reports)
        fingerprint_split_ids = {
            name: [fingerprint_records[i]["id"] for i in indices]
            for name, indices in (("train", fingerprint_train),
                                  ("validation", fingerprint_val),
                                  ("test", fingerprint_test))
        }
    if has_complete_fingerprints and has_fingerprint_model:
        vectors["fingerprint"] = np.stack([s["fingerprint_feature"] for s in extracted])
        extended = _evaluate_hierarchy(bundle, vectors, labels, test, require_fingerprint=True)
        reports.append({"mode": "hierarchy + fingerprint", "algorithm": "sequential AND",
                        "threshold": None, **extended})
    summary = {
        "dataset_source": "Team Custom Dataset",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "number_identities": len(classes), "number_sessions": len(extracted),
        "per_person_sessions": dict(counts),
        "stored_per_person_sessions": dict(Counter(
            str(row.get("stored_person", row["person"])) for row in extracted
        )),
        "label_overrides_applied": [
            row["id"] for row in extracted if row.get("label_override_applied")
        ],
        "quality_review_status_counts": dict(Counter(
            str(row.get("quality_review_status", "NOT_REVIEWED")) for row in extracted
        )),
        "quality_review_pending_sessions": [
            row["id"] for row in extracted
            if row.get("quality_review_status", "NOT_REVIEWED") != "APPROVED"
        ],
        "training_eligibility_manifest": "training_eligibility.json",
        "eligible_training_sessions": sum(
            row["valid_sessions"] for row in readiness["per_identity"].values()
        ),
        "evaluation_only_sessions": [
            row["session_id"] for row in readiness["eligibility_manifest"]["sessions"]
            if row.get("evaluation_only") and row.get("feature_validation") == "VALID_EVALUATION_ONLY"
        ],
        "training_eligibility_counts": {
            identity: {
                "registered_sessions": row["registered_sessions"],
                "eligible_sessions": row["eligible_sessions"],
                "valid_sessions": row["valid_sessions"],
                "excluded_sessions": row["excluded_sessions"],
            }
            for identity, row in readiness["per_identity"].items()
        },
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "split_method": split_method,
        "recording_event_disjoint": bool(official_scope_requested),
        "fixed_test_session_ids": (
            list(partition_session_ids["holdout"]) if explicit_partitions
            else list(test_session_ids) if test_session_ids is not None else None
        ),
        "test_sessions_per_identity": dict(test_counts),
        "minimum_test_sessions_per_identity": MIN_TEST_SESSIONS_PER_IDENTITY,
        "evaluation_status": evaluation_status,
        "evaluation_status_note": (
            "PRELIMINARY_EVALUATION is a minimum reporting gate, not evidence of security-grade accuracy."
            if evaluation_status == "PRELIMINARY_EVALUATION"
            else "At least one identity has fewer than the minimum held-out sessions; do not treat metrics as sufficient for model approval."
        ),
        "partition_session_ids": {
            "train": [extracted[i]["id"] for i in train],
            "validation": [extracted[i]["id"] for i in val],
            "test": [extracted[i]["id"] for i in test],
        },
        "models": bundle["selected"], "fingerprint_enabled": has_fingerprint_model,
        "fingerprint_samples": len(fingerprint_records),
        "fingerprint_per_person": dict(fingerprint_counts),
        "fingerprint_labels_per_person": {
            person: sorted(labels_by_person.get(person, set())) for person in classes
        },
        "fingerprint_label_issues": fingerprint_label_issues,
        "fingerprint_complete_sessions": has_complete_fingerprints,
        "fingerprint_split": ({name: len(ids) for name, ids in fingerprint_split_ids.items()}
                               if fingerprint_split_ids else None),
        "fingerprint_partition_session_ids": fingerprint_split_ids,
        "fingerprint_rejected_sessions": fingerprint_rejected,
        "skipped_sessions": skipped,
        "metrics": reports,
        "trial_method": "Each test session is checked against every claimed identity; "
                        "one genuine claim and (N-1) impostor claims per session.",
        "threshold_method": "Chosen on validation trials only (balanced TAR/TNR minus 0.03*FAR).",
        "caution": "Small, cooperative, possibly overlapping-condition dataset. "
                   "Not suitable for production security, anti-spoofing, or real-world FAR claims.",
    }
    if identity_scope is not None:
        summary["identity_scope"] = list(identity_scope)
    if official_scope_requested:
        summary["recording_event_groups"] = dict(event_groups)
        summary["recording_event_review_evidence_reference"] = str(
            recording_event_manifest["review_evidence_reference"]
        )
    target.mkdir(parents=True, exist_ok=True)
    (target / "training_eligibility.json").write_text(
        json.dumps(readiness["eligibility_manifest"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump(bundle, target / "models.joblib")
    (target / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return bundle, summary


def train_official_team_candidate(*, artifact_dir: str | Path | None = None,
                                  test_session_ids: list[str] | tuple[str, ...] | None = None,
                                  records: list[dict] | None = None,
                                  partition_session_ids: dict | None = None,
                                  approved_session_ids: list[str] | tuple[str, ...] | None = None,
                                  session_approval_manifest: dict | None = None,
                                  recording_event_manifest: dict | None = None
                                  ) -> tuple[dict, dict]:
    """Prepare an inactive candidate from an explicit reviewed, event-grouped allowlist."""
    return train_all(
        artifact_dir=artifact_dir,
        test_session_ids=test_session_ids,
        records=records,
        partition_session_ids=partition_session_ids,
        identity_scope=OFFICIAL_TEAM_IDENTITIES,
        approved_session_ids=approved_session_ids,
        session_approval_manifest=session_approval_manifest,
        recording_event_manifest=recording_event_manifest,
    )


def load_models(artifact_dir: str | Path | None = None) -> dict | None:
    root = Path(artifact_dir) if artifact_dir is not None else ARTIFACTS
    file = root / "models.joblib"
    return joblib.load(file) if file.exists() else None


def load_metrics(artifact_dir: str | Path | None = None) -> dict | None:
    root = Path(artifact_dir) if artifact_dir is not None else ARTIFACTS
    file = root / "metrics.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
