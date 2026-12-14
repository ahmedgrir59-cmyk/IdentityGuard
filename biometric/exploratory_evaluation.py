"""Opt-in nested evaluation for the official three-identity small dataset.

This module reports exploratory metrics only. It never saves or activates models
and does not alter the historical production trainer.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import re
from statistics import mean, pstdev
from typing import Callable
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from . import trainer
from .store import sessions

STUDY_MANIFEST_FORMAT = "identityguard-official-team-exploratory-study-v1"
OFFICIAL_IDENTITIES = trainer.OFFICIAL_TEAM_IDENTITIES
ALGORITHMS = ("SVM", "Random Forest")
MODALITIES = ("face", "voice", "fusion")
TEAM_PEER_REVIEW_ACADEMIC = "TEAM_PEER_REVIEW_ACADEMIC"
OFFICIAL_TEAM_SESSION_IDS = {
    "person_a_01": (
        "0ba90cfcf180", "35a9d75c019d", "a0bf30782859", "ee8431c96479",
        "70ca3438e452", "75dcdf06d639", "a181e7988bdc", "197121905334",
    ),
    "person_b_04": (
        "2f5332f7a20b", "24019a9654fa", "57e581c8f3a9", "b35f94eeb36b",
        "d8bd317515fc", "c64ddb9f3045", "f5d5155604f2", "5187ca54a838",
        "c3ff3d948b3a",
    ),
    "person_c_03": (
        "6ed7fd3808f3", "09ee0a18a6f3", "569b60aebd7c", "371f2724f80b",
        "bcbe175b5317", "2a6a32068061", "2c4da1d59021", "fb15f40277ae",
    ),
}
OFFICIAL_TEAM_SESSION_ALLOWLIST = tuple(
    session_id
    for identity in OFFICIAL_IDENTITIES
    for session_id in OFFICIAL_TEAM_SESSION_IDS[identity]
)
_REPORTED_TEAM_REVIEWERS = {
    "person_a_01": ("person_a_01", "person_b_04", "person_c_03"),
    "person_b_04": ("person_b_04", "person_a_01"),
    "person_c_03": ("person_c_03", "person_a_01"),
}
_PHASE36_LISTENING_STATUS = {
    "35a9d75c019d": "DIRECT_PASS",
    "75dcdf06d639": "DIRECT_PASS",
    "24019a9654fa": "DIRECT_PASS",
    "57e581c8f3a9": "INFERRED_PASS_NEEDS_OWNER_CONFIRMATION",
    "6ed7fd3808f3": "NOT_RE_LISTENED_IN_CURRENT_REVIEW",
    "569b60aebd7c": "NOT_RE_LISTENED_IN_CURRENT_REVIEW",
    "bcbe175b5317": "NOT_RE_LISTENED_IN_CURRENT_REVIEW",
    "2c4da1d59021": "NOT_RE_LISTENED_IN_CURRENT_REVIEW",
    "fb15f40277ae": "NOT_RE_LISTENED_IN_CURRENT_REVIEW",
}
_NO_INDIVIDUAL_LISTENING_DECISION = "NO_INDIVIDUAL_PLAYBACK_DECISION_ON_RECORD"


def create_draft_study_manifest_template(session_ids: list[str] | None = None) -> dict:
    """Return an in-memory template; unresolved and human-review fields stay PENDING."""
    rows = []
    for session_id in session_ids or ["PENDING"]:
        rows.append({
            "session_id": str(session_id) or "PENDING",
            "identity_id": "PENDING",
            "face_session_id": "PENDING",
            "voice_session_id": "PENDING",
            "face_sha256": "PENDING",
            "voice_sha256": "PENDING",
            "consent": {
                "confirmed": "PENDING", "scope": "PENDING",
                "evidence_reference": "PENDING", "verification_status": "PENDING",
                "reviewer_id": "PENDING",
            },
            "collection": {
                "owner_present_confirmed": "PENDING", "collector_id": "PENDING",
            },
            "identity_review": {
                "decision": "PENDING", "status": "PENDING",
                "reviewer_id": "PENDING", "authorization_method": "PENDING",
                "authorization_reference": "PENDING", "evidence_reference": "PENDING",
            },
            "quality_review": {
                "decision": "PENDING", "status": "PENDING",
                "reviewer_id": "PENDING", "notes": "PENDING",
            },
            "recording_event": {
                "event_id": "PENDING", "review_status": "PENDING",
                "provenance_kind": "PENDING", "provenance_reference": "PENDING",
            },
        })
    return {
        "format": STUDY_MANIFEST_FORMAT,
        "study_id": "PENDING",
        "status": "DRAFT",
        "identity_scope": list(OFFICIAL_IDENTITIES),
        "approved_session_ids": ["PENDING"],
        "evaluation": {
            "mode": "PENDING", "outer_splits": "PENDING",
            "inner_splits": "PENDING", "repeats": "PENDING",
            "random_state": "PENDING",
            "partition_policy": {
                "outer_folds": "PENDING", "inner_validation_folds": "PENDING",
                "event_disjoint": "PENDING", "duplicate_grouping": "PENDING",
            },
        },
        "owner_review": {
            "status": "PENDING", "reviewer_id": "PENDING",
            "evidence_reference": "PENDING",
        },
        "sessions": rows,
    }


def _required_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip() == "PENDING":
        raise ValueError(f"Study manifest requires reviewed {label}.")
    return value.strip()


def _exact_scope(values, expected, label: str) -> None:
    if (not isinstance(values, list)
            or any(not isinstance(value, str) or not value for value in values)
            or len(values) != len(expected)
            or len(set(values)) != len(values) or set(values) != set(expected)):
        raise ValueError(f"Academic {label} must match the exact Phase 3.6 session scope.")


def _validate_academic_review_policy(manifest: dict, approved_ids: list[str],
                                     by_id: dict[str, dict]) -> dict:
    policy = manifest.get("review_policy")
    if not isinstance(policy, dict) or policy.get("policy") != TEAM_PEER_REVIEW_ACADEMIC:
        raise ValueError("Academic exploratory review policy is missing or unsupported.")
    _exact_scope(approved_ids, OFFICIAL_TEAM_SESSION_ALLOWLIST, "allowlist")
    _exact_scope(policy.get("scope_session_ids"), approved_ids, "attestation scope")
    source_reference = _required_text(policy.get("source_reference"), "owner-attestation source")
    if policy.get("independently_verified") is not False:
        raise ValueError("Owner-reported academic attestations must not be marked independently verified.")

    consent = policy.get("consent_attestation")
    if (not isinstance(consent, dict)
            or consent.get("status") != "OWNER_ATTESTED"
            or consent.get("scope") != "training_and_evaluation"
            or consent.get("independently_verified") is not False):
        raise ValueError("Academic consent must remain explicitly owner-attested, not independently verified.")
    _exact_scope(consent.get("session_ids"), approved_ids, "consent-attestation scope")
    _required_text(consent.get("source_reference"), "consent-attestation source")

    collection = policy.get("collection_attestation")
    if (not isinstance(collection, dict)
            or collection.get("status") != "OWNER_ATTESTED"
            or collection.get("owner_present_confirmed") is not True
            or collection.get("independently_verified") is not False):
        raise ValueError("Academic collection provenance must be owner-attested and clearly labeled.")
    _exact_scope(collection.get("session_ids"), approved_ids, "collection-attestation scope")
    _required_text(collection.get("source_reference"), "collection-attestation source")
    collectors = collection.get("collectors_by_identity")
    if collectors != {identity: identity for identity in OFFICIAL_IDENTITIES}:
        raise ValueError("Owner-reported self-collection mapping must cover exactly the official identities.")

    quality = policy.get("quality_attestation")
    if (not isinstance(quality, dict)
            or quality.get("status") != "OWNER_CURRENT_ACCEPTANCE"
            or quality.get("independently_verified") is not False):
        raise ValueError("Current owner quality acceptance must remain owner-attested, not independently verified.")
    _exact_scope(quality.get("session_ids"), approved_ids, "quality-attestation scope")
    _required_text(quality.get("source_reference"), "quality-attestation source")

    review_rows = policy.get("team_peer_review_attestations")
    if not isinstance(review_rows, list) or len(review_rows) != len(OFFICIAL_IDENTITIES):
        raise ValueError("Academic peer-review attestations must cover each official identity exactly once.")
    review_by_identity = {}
    for review in review_rows:
        if not isinstance(review, dict):
            raise ValueError("Academic peer-review attestation row is invalid.")
        identity = review.get("identity_id")
        if identity not in OFFICIAL_IDENTITIES or identity in review_by_identity:
            raise ValueError("Academic peer-review identity rows are unknown or duplicated.")
        _exact_scope(review.get("session_ids"), list(OFFICIAL_TEAM_SESSION_IDS[identity]),
                     f"{identity} peer-review scope")
        reviewers = review.get("reviewer_identity_ids")
        expected_reviewers = _REPORTED_TEAM_REVIEWERS[identity]
        if (not isinstance(reviewers, list) or len(reviewers) != len(set(reviewers))
                or tuple(reviewers) != expected_reviewers
                or identity not in reviewers
                or not any(reviewer != identity for reviewer in reviewers)):
            raise ValueError(f"Academic peer-review mapping for {identity} does not match the owner-reported team review.")
        if (review.get("status") != "OWNER_REPORTED_PRIOR_TEAM_REVIEW"
                or review.get("independently_verified") is not False):
            raise ValueError("Prior team-review history must be recorded as owner-reported, not independently verified.")
        _required_text(review.get("source_reference"), f"{identity} peer-review source")
        review_by_identity[identity] = review
    if set(review_by_identity) != set(OFFICIAL_IDENTITIES):
        raise ValueError("Academic peer-review attestations do not cover all official identities.")

    sittings = policy.get("sitting_attestation")
    if (not isinstance(sittings, dict) or sittings.get("status") != "OWNER_REPORTED"
            or sittings.get("independently_verified") is not False):
        raise ValueError("Recording sittings must remain explicitly owner-reported.")
    _required_text(sittings.get("source_reference"), "sitting-attestation source")
    event_by_session = sittings.get("session_event_ids")
    if (not isinstance(event_by_session, dict)
            or set(event_by_session) != set(approved_ids)
            or any(not isinstance(value, str) or not value.strip() for value in event_by_session.values())):
        raise ValueError("Owner-reported sitting groups must map every approved session exactly once.")

    for session_id in approved_ids:
        row = by_id[session_id]
        identity = row.get("identity_id")
        if identity not in OFFICIAL_IDENTITIES:
            raise ValueError(f"Academic manifest identity is outside the official scope for {session_id}.")
        consent_row = row.get("consent")
        if (not isinstance(consent_row, dict)
                or consent_row.get("confirmed") is not True
                or consent_row.get("scope") != "training_and_evaluation"
                or consent_row.get("verification_status") != "OWNER_ATTESTED_NOT_INDEPENDENTLY_VERIFIED"
                or consent_row.get("independent_evidence_verified") is not False):
            raise ValueError(f"Session {session_id} lacks the explicitly owner-attested consent scope.")
        _required_text(consent_row.get("evidence_reference"), f"owner-reported consent source for {session_id}")
        collection_row = row.get("collection")
        if (not isinstance(collection_row, dict)
                or collection_row.get("owner_present_confirmed") is not True
                or collection_row.get("collector_id") != identity
                or collection_row.get("attestation_status") != "OWNER_ATTESTED_NOT_INDEPENDENTLY_VERIFIED"):
            raise ValueError(f"Session {session_id} lacks the owner-reported self-collection mapping.")
        expected_reviewers = list(_REPORTED_TEAM_REVIEWERS[identity])
        identity_review = row.get("identity_review")
        if (not isinstance(identity_review, dict)
                or identity_review.get("status") != "OWNER_REPORTED_PRIOR_TEAM_REVIEW"
                or identity_review.get("reviewer_identity_ids") != expected_reviewers
                or identity_review.get("independently_verified") is not False):
            raise ValueError(f"Session {session_id} does not preserve its owner-reported team-review policy.")
        quality_row = row.get("quality_review")
        if (not isinstance(quality_row, dict)
                or quality_row.get("status") != "OWNER_ATTESTED_CURRENT_ACCEPTANCE"
                or quality_row.get("independently_verified") is not False):
            raise ValueError(f"Session {session_id} lacks the scoped current owner quality attestation.")
        expected_listening = _PHASE36_LISTENING_STATUS.get(
            session_id, _NO_INDIVIDUAL_LISTENING_DECISION,
        )
        if quality_row.get("audio_listening_status") != expected_listening:
            raise ValueError(
                f"Session {session_id} changes the preserved Phase 3.6 individual listening history."
            )
        event = row.get("recording_event")
        if (not isinstance(event, dict)
                or event.get("event_id") != event_by_session[session_id]
                or event.get("review_status") != "OWNER_REPORTED"
                or event.get("owner_reviewed") is not True
                or event.get("provenance_kind") != "owner_reported"
                or event.get("independently_verified") is not False):
            raise ValueError(f"Session {session_id} has an incomplete owner-reported sitting assignment.")
        _required_text(event.get("provenance_reference"), f"sitting provenance for {session_id}")

    return {
        "policy": TEAM_PEER_REVIEW_ACADEMIC,
        "independently_verified": False,
        "source_reference": source_reference,
        "scope_session_ids": list(approved_ids),
        "team_peer_review_attestations": review_rows,
        "consent_attestation": consent,
        "collection_attestation": collection,
        "quality_attestation": quality,
        "sitting_attestation": sittings,
    }


def _parse_study_manifest(manifest: dict):
    if not isinstance(manifest, dict) or manifest.get("format") != STUDY_MANIFEST_FORMAT:
        raise ValueError("Unsupported exploratory study-manifest format.")
    if manifest.get("status") != "APPROVED":
        raise ValueError("Exploratory study manifest must be explicitly APPROVED.")
    study_id = _required_text(manifest.get("study_id"), "study ID")
    if tuple(manifest.get("identity_scope", ())) != OFFICIAL_IDENTITIES:
        raise ValueError("Exploratory identity scope must be exactly the official three identities in canonical order.")
    review_policy = manifest.get("review_policy")
    academic_policy = (
        isinstance(review_policy, dict)
        and review_policy.get("policy") == TEAM_PEER_REVIEW_ACADEMIC
    )
    owner_review = manifest.get("owner_review")
    if academic_policy:
        if not isinstance(owner_review, dict) or owner_review.get("status") != "OWNER_ATTESTED":
            raise ValueError("Academic manifest requires an explicit owner attestation.")
        if owner_review.get("reviewer_role") != "project_owner":
            raise ValueError("Academic manifest owner-attestor role is missing or invalid.")
        owner_id = "project_owner"
        owner_reference = _required_text(owner_review.get("evidence_reference"), "owner-attestation source")
    else:
        if not isinstance(owner_review, dict) or owner_review.get("status") != "APPROVED":
            raise ValueError("Owner review of the study manifest is pending or missing.")
        owner_id = _required_text(owner_review.get("reviewer_id"), "owner reviewer ID")
        owner_reference = _required_text(owner_review.get("evidence_reference"), "owner review evidence reference")
    approved_ids = manifest.get("approved_session_ids")
    if not isinstance(approved_ids, list) or not approved_ids:
        raise ValueError("An explicit approved_session_ids allowlist is required; storage fallback is disabled.")
    if any(not isinstance(value, str) or not value.strip() or value != value.strip()
           for value in approved_ids):
        raise ValueError("Approved session IDs must be exact non-empty strings.")
    if len(approved_ids) != len(set(approved_ids)):
        raise ValueError("Approved session IDs must be unique.")
    rows = manifest.get("sessions")
    if not isinstance(rows, list):
        raise ValueError("Study manifest must contain session review rows.")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Study manifest has an invalid session row.")
        session_id = _required_text(row.get("session_id"), "session ID")
        if session_id in by_id:
            raise ValueError("Study manifest contains duplicate session IDs.")
        by_id[session_id] = row
    if set(by_id) != set(approved_ids):
        raise ValueError("Study session rows must match the approved allowlist exactly.")

    evaluation = manifest.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("Exploratory evaluation protocol is missing.")
    mode = evaluation.get("mode")
    if mode not in {"SAME_SITTING_EXPLORATORY", "EVENT_DISJOINT"}:
        raise ValueError("Evaluation mode must be SAME_SITTING_EXPLORATORY or EVENT_DISJOINT.")
    if academic_policy and (mode != "SAME_SITTING_EXPLORATORY"
                            or evaluation.get("partition_policy", {}).get("event_disjoint") is not False):
        raise ValueError("TEAM_PEER_REVIEW_ACADEMIC requires SAME_SITTING_EXPLORATORY with event_disjoint=false.")
    outer_splits = _positive_int(evaluation.get("outer_splits"), "outer_splits", minimum=2)
    inner_splits = _positive_int(evaluation.get("inner_splits"), "inner_splits", minimum=2)
    repeats = _positive_int(evaluation.get("repeats"), "repeats", minimum=1)
    random_state = _positive_int(evaluation.get("random_state"), "random_state", minimum=0)
    if repeats > 10 or outer_splits > 10 or inner_splits > 10:
        raise ValueError("Exploratory split and repeat counts are limited to 10 for this workflow.")

    approval_rows, event_rows, normalized_rows = [], [], []
    for session_id in approved_ids:
        row = by_id[session_id]
        identity = _required_text(row.get("identity_id"), f"identity for {session_id}")
        if identity not in OFFICIAL_IDENTITIES:
            raise ValueError(f"Session {session_id} is outside the official identity scope.")
        if row.get("face_session_id") != session_id or row.get("voice_session_id") != session_id:
            raise ValueError(f"Face/voice pairing must point to the same approved session: {session_id}.")
        face_digest = _required_text(row.get("face_sha256"), f"face integrity hash for {session_id}")
        voice_digest = _required_text(row.get("voice_sha256"), f"voice integrity hash for {session_id}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", face_digest) or not re.fullmatch(r"[0-9a-fA-F]{64}", voice_digest):
            raise ValueError(f"Session {session_id} requires SHA-256 hashes for both paired modalities.")

        consent = row.get("consent")
        collection = row.get("collection")
        identity_review = row.get("identity_review")
        quality_review = row.get("quality_review")
        event = row.get("recording_event")
        if not all(isinstance(value, dict) for value in
                   (consent, collection, identity_review, quality_review, event)):
            raise ValueError(f"Session {session_id} has incomplete consent, collection, review, or event records.")
        event_id = _required_text(event.get("event_id"), f"recording-event ID for {session_id}")
        if academic_policy:
            if (event.get("review_status") != "OWNER_REPORTED"
                    or event.get("owner_reviewed") is not True
                    or event.get("provenance_kind") != "owner_reported"
                    or event.get("independently_verified") is not False):
                raise ValueError(f"Recording-event assignment for {session_id} is not owner-reported as required by academic policy.")
        elif (event.get("review_status") != "APPROVED"
              or event.get("owner_reviewed") is not True):
            raise ValueError(f"Recording-event assignment for {session_id} is not owner-reviewed.")
        event_reference = _required_text(
            event.get("provenance_reference"), f"recording-event provenance for {session_id}"
        )
        provenance_kind = _required_text(event.get("provenance_kind"), f"event provenance kind for {session_id}")
        if provenance_kind not in {"owner_reported", "metadata_verified"}:
            raise ValueError(f"Recording-event provenance kind is ambiguous for {session_id}.")

        approval_rows.append({
            "session_id": session_id,
            "identity_id": identity,
            "consent_confirmed": consent.get("confirmed"),
            "consent_scope": consent.get("scope"),
            "consent_evidence_reference": consent.get("evidence_reference"),
            "consent_verification_status": consent.get("verification_status"),
            "consent_reviewer_id": consent.get("reviewer_id"),
            "independent_consent_evidence_verified": consent.get("independent_evidence_verified"),
            "independent_consent_evidence_reference": consent.get("independent_evidence_reference"),
            "owner_present_confirmed": collection.get("owner_present_confirmed"),
            "collector_id": collection.get("collector_id"),
            "identity_authorization_method": identity_review.get("authorization_method"),
            "identity_authorization_reference": identity_review.get("authorization_reference"),
            "identity_evidence_reference": identity_review.get("evidence_reference"),
            "identity_decision": identity_review.get("decision"),
            "identity_review_status": identity_review.get("status"),
            "identity_reviewer_id": identity_review.get("reviewer_id"),
            "quality_decision": quality_review.get("decision"),
            "quality_review_status": quality_review.get("status"),
            "quality_reviewer_id": quality_review.get("reviewer_id"),
            "quality_review_notes": quality_review.get("notes"),
            "face_sha256": face_digest.lower(), "voice_sha256": voice_digest.lower(),
        })
        event_rows.append({
            "session_id": session_id, "event_id": event_id,
            "owner_reviewed": True, "provenance_reference": event_reference,
        })
        normalized_rows.append({
            "session_id": session_id, "identity_id": identity,
            "face_session_id": session_id, "voice_session_id": session_id,
            "face_sha256": face_digest.lower(), "voice_sha256": voice_digest.lower(),
            "consent_confirmed": consent.get("confirmed"),
            "consent_scope": consent.get("scope"),
            "consent_review_reference": consent.get("evidence_reference"),
            "consent_reviewer_id": consent.get("reviewer_id"),
            "consent_verification_status": consent.get("verification_status"),
            "collection_owner_present_confirmed": collection.get("owner_present_confirmed"),
            "collector_id": collection.get("collector_id"),
            "identity_review_status": identity_review.get("status"),
            "identity_reviewer_identity_ids": identity_review.get("reviewer_identity_ids"),
            "identity_reviewer_id": identity_review.get("reviewer_id"),
            "quality_review_status": quality_review.get("status"),
            "quality_reviewer_id": quality_review.get("reviewer_id"),
            "audio_listening_status": quality_review.get("audio_listening_status"),
            "audio_listening_source": quality_review.get("audio_listening_source"),
            "event_id": event_id, "event_provenance_kind": provenance_kind,
            "event_provenance_reference": event_reference,
            "event_review_status": event.get("review_status"),
            "event_owner_reviewed": event.get("owner_reviewed"),
        })

    approval_manifest = {
        "format": trainer.OFFICIAL_SESSION_APPROVAL_FORMAT,
        "owner_reviewed": True, "reviewer_id": owner_id,
        "review_evidence_reference": owner_reference,
        "sessions": approval_rows,
    }
    event_manifest = {
        "format": trainer.RECORDING_EVENT_MANIFEST_FORMAT,
        "owner_reviewed": True, "reviewer_id": owner_id,
        "review_evidence_reference": owner_reference,
        "events": event_rows,
    }
    parsed_policy = (
        _validate_academic_review_policy(manifest, approved_ids, by_id)
        if academic_policy else None
    )
    return {
        "study_id": study_id, "mode": mode, "approved_ids": approved_ids,
        "owner_review": owner_review, "rows": normalized_rows,
        "approval_manifest": approval_manifest, "event_manifest": event_manifest,
        "outer_splits": outer_splits, "inner_splits": inner_splits,
        "repeats": repeats, "random_state": random_state,
        "review_policy": parsed_policy,
    }


def _positive_int(value, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}.")
    return value


def _validate_academic_exploratory_inputs(*, canonical_records, records,
                                          parsed: dict) -> tuple[list[dict], dict[str, str]]:
    """Apply the separate academic attestation policy to corrected canonical records."""
    approved_ids = parsed["approved_ids"]
    if not isinstance(canonical_records, (list, tuple)):
        raise ValueError("Canonical academic session inventory is invalid.")
    canonical_by_id = {}
    for row in canonical_records:
        if not isinstance(row, dict):
            raise ValueError("Canonical academic session inventory contains an invalid row.")
        session_id = row.get("id")
        if not isinstance(session_id, str) or not session_id or session_id in canonical_by_id:
            raise ValueError("Canonical academic session IDs are missing or duplicated.")
        canonical_by_id[session_id] = row
    missing = sorted(set(approved_ids) - set(canonical_by_id))
    if missing:
        raise ValueError(f"Academic allowlist sessions are absent from corrected canonical storage: {missing}.")

    caller_by_id = None
    if records is not None:
        if not isinstance(records, (list, tuple)):
            raise ValueError("Caller-provided academic records must be a session list.")
        caller_by_id = {}
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("Caller-provided academic records contain an invalid row.")
            session_id = row.get("id")
            if not isinstance(session_id, str) or not session_id or session_id in caller_by_id:
                raise ValueError("Caller-provided academic session IDs are missing or duplicated.")
            caller_by_id[session_id] = row
        if set(caller_by_id) != set(approved_ids):
            raise ValueError("Caller-provided academic records must match the exact approved allowlist.")

    manifest_rows = {row["session_id"]: row for row in parsed["rows"]}
    selected, event_groups = [], {}
    for session_id in approved_ids:
        source = canonical_by_id[session_id]
        reviewed = manifest_rows[session_id]
        identity = reviewed["identity_id"]
        if source.get("person") != identity:
            raise ValueError(f"Corrected canonical identity does not match the academic manifest for {session_id}.")
        if source.get("label_override_applied") is True:
            raise ValueError(f"Corrected identity override requires separate review for academic session {session_id}.")
        if source.get("consent_confirmed") is not True or reviewed.get("consent_confirmed") is not True:
            raise ValueError(f"Canonical consent flag is not affirmative for academic session {session_id}.")
        if (reviewed.get("consent_scope") != "training_and_evaluation"
                or not str(reviewed.get("consent_review_reference", "")).strip()):
            raise ValueError(f"Owner-attested academic consent scope/source is missing for {session_id}.")
        if (reviewed.get("face_session_id") != session_id
                or reviewed.get("voice_session_id") != session_id):
            raise ValueError(f"Academic face/voice pairing is inconsistent for {session_id}.")
        if source.get("stored_person", source.get("person")) != identity:
            raise ValueError(f"Canonical stored/corrected identity mapping conflicts for {session_id}.")

        if caller_by_id is not None:
            supplied = caller_by_id[session_id]
            for key in ("person", "stored_person", "label_override_applied", "consent_confirmed",
                        "consent_scope", "consent_evidence_reference", "face", "voice",
                        "fingerprint", "fingerprint_label"):
                if supplied.get(key) != source.get(key):
                    raise ValueError(f"Caller academic record {session_id} differs from canonical field {key}.")

        prepared = dict(source)
        prepared["academic_review_policy"] = TEAM_PEER_REVIEW_ACADEMIC
        selected.append(prepared)
        event_groups[session_id] = reviewed["event_id"]

    if {row["person"] for row in selected} != set(OFFICIAL_IDENTITIES):
        raise ValueError("Academic allowlist must include all and only the three official identities.")
    return selected, event_groups


def _file_pair_hashes(record: dict) -> tuple[str, str]:
    face = record.get("face")
    voice = record.get("voice")
    if face is None or voice is None:
        raise ValueError(f"Session {record.get('id')} has no face/voice files to verify.")
    face_bytes = face.read_bytes() if hasattr(face, "read_bytes") else Path(face).read_bytes()
    voice_bytes = voice.read_bytes() if hasattr(voice, "read_bytes") else Path(voice).read_bytes()
    return hashlib.sha256(face_bytes).hexdigest(), hashlib.sha256(voice_bytes).hexdigest()


def _duplicate_groups(rows: list[dict]) -> dict[str, str]:
    parent = {row["session_id"]: row["session_id"] for row in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for row in rows:
        session_id = row["session_id"]
        for modality in ("face_sha256", "voice_sha256"):
            key = modality + ":" + row[modality]
            if key in seen:
                union(session_id, seen[key])
            else:
                seen[key] = session_id
    return {session_id: "duplicate-group:" + find(session_id) for session_id in parent}


def _event_duplicate_groups(rows: list[dict], duplicate_groups: dict[str, str]) -> dict[str, str]:
    parent = {row["session_id"]: row["session_id"] for row in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen_event, seen_dup = {}, {}
    for row in rows:
        session_id = row["session_id"]
        event_id = row["event_id"]
        duplicate_id = duplicate_groups[session_id]
        if event_id in seen_event:
            union(session_id, seen_event[event_id])
        else:
            seen_event[event_id] = session_id
        if duplicate_id in seen_dup:
            union(session_id, seen_dup[duplicate_id])
        else:
            seen_dup[duplicate_id] = session_id
    return {session_id: "event-group:" + find(session_id) for session_id in parent}


def _make_splits(labels: np.ndarray, groups: np.ndarray, *, n_splits: int,
                 random_state: int, classes: list[str], label: str):
    if min(Counter(map(str, labels)).values()) < n_splits:
        raise ValueError(f"Not enough samples per identity for {label} ({n_splits} folds).")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state,
    )
    try:
        splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    except ValueError as exc:
        raise ValueError(f"Cannot construct {label} folds without group leakage: {exc}") from exc
    for train_indices, validation_indices in splits:
        if (set(map(str, labels[train_indices])) != set(classes)
                or set(map(str, labels[validation_indices])) != set(classes)):
            raise ValueError(f"A {label} fold does not contain all three official identities.")
        train_groups = set(groups[train_indices])
        validation_groups = set(groups[validation_indices])
        if train_groups & validation_groups:
            raise ValueError(f"A {label} fold splits duplicate/event groups across partitions.")
    return splits


def _classification_metrics(actual: np.ndarray, predicted: np.ndarray,
                            classes: list[str], *, confusion_labels=None) -> dict:
    confusion_labels = list(confusion_labels or classes)
    matrix = confusion_matrix(actual, predicted, labels=confusion_labels)
    identity_matrix = matrix[:, :len(classes)]
    per_identity = []
    for index, identity in enumerate(classes):
        support = int(matrix[index].sum())
        predicted_count = int(identity_matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        per_identity.append({
            "identity_id": identity, "support": support,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    return {
        "accuracy": round(float(np.mean(actual == predicted)), 4),
        "precision": round(mean(row["precision"] for row in per_identity), 4),
        "recall": round(mean(row["recall"] for row in per_identity), 4),
        "f1": round(mean(row["f1"] for row in per_identity), 4),
        "identity_labels": list(classes),
        "identity_confusion_labels": confusion_labels,
        "identity_confusion_matrix": matrix.astype(int).tolist(),
        "per_identity_metrics": per_identity,
    }


def _branch_metrics(probabilities: np.ndarray, actual: np.ndarray, classes: list[str],
                    threshold: float) -> dict:
    prediction = np.asarray(classes, dtype=object)[np.argmax(probabilities, axis=1)]
    classification = _classification_metrics(actual, prediction, classes)
    trial_truth, _ = trainer.identity_trials(probabilities, actual, classes)
    decisions = trainer.verification_acceptance_matrix(probabilities, classes, threshold)
    verification = trainer.metric_dict(trial_truth, decisions.ravel().astype(np.int32))
    return {
        **classification,
        "threshold": round(float(threshold), 6),
        "far": verification["far"], "frr": verification["frr"],
        "genuine_trials": verification["genuine_trials"],
        "impostor_trials": verification["impostor_trials"],
        "verification_confusion_matrix": verification["confusion_matrix"],
    }


def _aggregate_metric_rows(rows: list[dict], classes: list[str]) -> dict:
    numeric = ("accuracy", "precision", "recall", "f1", "far", "frr")
    result = {
        key: {"mean": round(mean(float(row[key]) for row in rows), 4),
              "std": round(pstdev(float(row[key]) for row in rows), 4)}
        for key in numeric
    }
    first = rows[0]
    matrix_key = "identity_confusion_matrix"
    summed = np.sum([np.asarray(row[matrix_key], dtype=np.int64) for row in rows], axis=0)
    result[matrix_key] = summed.tolist()
    result["identity_confusion_labels"] = first["identity_confusion_labels"]
    result["genuine_trials"] = sum(int(row["genuine_trials"]) for row in rows)
    result["impostor_trials"] = sum(int(row["impostor_trials"]) for row in rows)
    identity_matrix = summed[:, :len(classes)]
    result["per_identity_metrics"] = []
    for index, identity in enumerate(classes):
        support = int(summed[index].sum())
        predicted_count = int(identity_matrix[:, index].sum())
        correct = int(summed[index, index])
        precision = correct / predicted_count if predicted_count else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result["per_identity_metrics"].append({
            "identity_id": identity, "support": support,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    return result


def _default_feature_provider(record: dict):
    from .features import face_features, voice_features
    return face_features(record["face"]), voice_features(record["voice"])


def _default_hash_provider(record: dict):
    return _file_pair_hashes(record)


def evaluate_official_team_exploratory(*, study_manifest: dict,
                                       records: list[dict] | None = None,
                                       canonical_records: list[dict] | None = None,
                                       feature_provider: Callable | None = None,
                                       hash_provider: Callable | None = None) -> dict:
    """Run nested evaluation; never writes, loads, or activates a model.

    Supplying canonical_records lets isolated callers provide a read-only inventory
    without invoking store.sessions(), which initializes storage directories.
    """
    parsed = _parse_study_manifest(study_manifest)
    canonical_records = list(sessions()) if canonical_records is None else list(canonical_records)
    if parsed["review_policy"] is not None:
        selected, event_groups = _validate_academic_exploratory_inputs(
            canonical_records=canonical_records, records=records, parsed=parsed,
        )
    else:
        # Legacy exploratory manifests continue to use the strict Phase 3.1 intake.
        selected, event_groups = trainer.validate_official_training_inputs(
            canonical_records=canonical_records, records=records,
            approved_session_ids=parsed["approved_ids"],
            session_approval_manifest=parsed["approval_manifest"],
            recording_event_manifest=parsed["event_manifest"],
            partition_session_ids=None, require_event_disjoint=False,
        )
    by_id = {row["session_id"]: row for row in parsed["rows"]}
    classes = list(OFFICIAL_IDENTITIES)
    labels = np.asarray([row["person"] for row in selected], dtype=object)
    session_ids = [str(row["id"]) for row in selected]
    if set(map(str, labels)) != set(classes):
        raise ValueError("Exploratory allowlist must include all and only the three official identities.")
    if any(session_id not in by_id for session_id in session_ids):
        raise ValueError("A selected canonical session is missing its study-manifest row.")

    event_ids = {session_id: event_groups[session_id] for session_id in session_ids}
    if parsed["mode"] == "EVENT_DISJOINT":
        event_counts = {
            identity: len({event_ids[session_id] for index, session_id in enumerate(session_ids)
                           if str(labels[index]) == identity})
            for identity in classes
        }
        insufficient = {identity: count for identity, count in event_counts.items()
                        if count < parsed["outer_splits"]}
        if insufficient:
            raise ValueError(
                "Event-disjoint evaluation is impossible: insufficient independently reviewed "
                f"recording-event/sitting groups for {parsed['outer_splits']} outer folds: {insufficient}."
            )

    digest_provider = hash_provider or _default_hash_provider
    observed_digests = {}
    for row in selected:
        session_id = str(row["id"])
        try:
            face_digest, voice_digest = digest_provider(row)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot verify paired sample hashes for session {session_id}.") from exc
        expected = by_id[session_id]
        if (str(face_digest).lower() != expected["face_sha256"]
                or str(voice_digest).lower() != expected["voice_sha256"]):
            raise ValueError(f"Study-manifest sample hashes do not match session {session_id}.")
        observed_digests[session_id] = (str(face_digest).lower(), str(voice_digest).lower())
    hash_rows = [dict(session_id=session_id,
                      face_sha256=observed_digests[session_id][0],
                      voice_sha256=observed_digests[session_id][1])
                 for session_id in session_ids]
    duplicate_groups = _duplicate_groups(hash_rows)
    if parsed["mode"] == "EVENT_DISJOINT":
        split_groups = _event_duplicate_groups(
            [dict(session_id=session_id, event_id=event_ids[session_id])
             for session_id in session_ids], duplicate_groups,
        )
    else:
        split_groups = duplicate_groups

    outer_folds = []
    labels_array = np.asarray(labels, dtype=str)
    group_array = np.asarray([split_groups[session_id] for session_id in session_ids], dtype=object)
    for repeat in range(parsed["repeats"]):
        splits = _make_splits(
            labels_array, group_array, n_splits=parsed["outer_splits"],
            random_state=parsed["random_state"] + repeat,
            classes=classes, label="outer evaluation",
        )
        for fold_index, (train_indices, test_indices) in enumerate(splits):
            inner_groups = group_array[train_indices]
            inner_splits = _make_splits(
                labels_array[train_indices], inner_groups,
                n_splits=parsed["inner_splits"],
                random_state=parsed["random_state"] + repeat * 101 + fold_index,
                classes=classes, label="inner validation",
            )
            train_ids = [session_ids[index] for index in train_indices]
            test_ids = [session_ids[index] for index in test_indices]
            if parsed["mode"] == "EVENT_DISJOINT":
                if {event_ids[item] for item in train_ids} & {event_ids[item] for item in test_ids}:
                    raise ValueError("Event-disjoint outer fold contains a sitting overlap.")
            outer_folds.append({
                "repeat": repeat, "fold": fold_index,
                "outer_train_indices": train_indices,
                "outer_test_indices": test_indices,
                "outer_train_session_ids": train_ids,
                "outer_test_session_ids": test_ids,
                "inner_splits": inner_splits,
            })

    provider = feature_provider or _default_feature_provider
    face_features, voice_features = [], []
    for row in selected:
        try:
            face, voice = provider(row)
        except Exception as exc:
            raise ValueError(f"Synthetic/approved feature provider failed for session {row['id']}.") from exc
        face = np.asarray(face, dtype=np.float32).reshape(-1)
        voice = np.asarray(voice, dtype=np.float32).reshape(-1)
        if not face.size or not voice.size or not np.isfinite(face).all() or not np.isfinite(voice).all():
            raise ValueError(f"Session {row['id']} returned empty or non-finite paired features.")
        face_features.append(face)
        voice_features.append(voice)
    try:
        face_x = np.stack(face_features)
        voice_x = np.stack(voice_features)
    except ValueError as exc:
        raise ValueError("Feature dimensions differ across approved paired sessions.") from exc

    branch_fold_rows = {mode: {algorithm: [] for algorithm in ALGORITHMS} for mode in MODALITIES}
    hierarchy_fold_rows = []
    fold_audits = []
    for outer in outer_folds:
        train_indices = outer["outer_train_indices"]
        test_indices = outer["outer_test_indices"]
        train_labels = labels_array[train_indices]
        test_labels = labels_array[test_indices]
        inner_thresholds = {mode: {algorithm: [] for algorithm in ALGORITHMS} for mode in MODALITIES}
        inner_scores = {mode: {algorithm: [] for algorithm in ALGORITHMS} for mode in MODALITIES}
        inner_audits = []

        for inner_train_rel, inner_val_rel in outer["inner_splits"]:
            inner_train = train_indices[inner_train_rel]
            inner_val = train_indices[inner_val_rel]
            encoder = trainer.FusionEncoder().fit(face_x[inner_train], voice_x[inner_train])
            fusion_x = encoder.transform(face_x, voice_x)
            mode_x = {"face": face_x, "voice": voice_x, "fusion": fusion_x}
            inner_train_ids = [session_ids[index] for index in inner_train]
            inner_val_ids = [session_ids[index] for index in inner_val]
            for mode in MODALITIES:
                for algorithm in ALGORITHMS:
                    model = trainer.build_classifier(
                        algorithm, mode, len(inner_train), mode_x[mode].shape[1],
                    )
                    model.fit(mode_x[mode][inner_train], labels_array[inner_train])
                    probabilities = trainer.probabilities_in_order(
                        model, mode_x[mode][inner_val], classes,
                    )
                    threshold, score = trainer.choose_threshold(
                        probabilities, labels_array[inner_val], classes,
                    )
                    inner_thresholds[mode][algorithm].append(float(threshold))
                    inner_scores[mode][algorithm].append(float(score))
            inner_audits.append({
                "train_session_ids": inner_train_ids,
                "validation_session_ids": inner_val_ids,
                "preprocessing_fit_session_ids": inner_train_ids,
                "threshold_calibration_session_ids": inner_val_ids,
                "model_selection_validation_session_ids": inner_val_ids,
            })

        selected_algorithms = {}
        calibrated_thresholds = {}
        mean_scores = {}
        for mode in MODALITIES:
            mode_scores = {
                algorithm: mean(inner_scores[mode][algorithm]) for algorithm in ALGORITHMS
            }
            selected_algorithms[mode] = max(
                ALGORITHMS, key=lambda algorithm: (mode_scores[algorithm], -ALGORITHMS.index(algorithm)),
            )
            mean_scores[mode] = mode_scores
            calibrated_thresholds[mode] = {
                algorithm: mean(inner_thresholds[mode][algorithm]) for algorithm in ALGORITHMS
            }

        outer_encoder = trainer.FusionEncoder().fit(face_x[train_indices], voice_x[train_indices])
        outer_fusion_x = outer_encoder.transform(face_x, voice_x)
        outer_mode_x = {"face": face_x, "voice": voice_x, "fusion": outer_fusion_x}
        outer_probabilities = {mode: {} for mode in MODALITIES}
        branch_audit = {mode: {} for mode in MODALITIES}
        for mode in MODALITIES:
            for algorithm in ALGORITHMS:
                model = trainer.build_classifier(
                    algorithm, mode, len(train_indices), outer_mode_x[mode].shape[1],
                )
                model.fit(outer_mode_x[mode][train_indices], labels_array[train_indices])
                probabilities = trainer.probabilities_in_order(
                    model, outer_mode_x[mode][test_indices], classes,
                )
                threshold = calibrated_thresholds[mode][algorithm]
                metrics = _branch_metrics(probabilities, test_labels, classes, threshold)
                branch_fold_rows[mode][algorithm].append(metrics)
                outer_probabilities[mode][algorithm] = probabilities
                branch_audit[mode][algorithm] = {
                    "metrics": metrics,
                    "threshold": round(float(threshold), 6),
                    "inner_validation_scores": inner_scores[mode][algorithm],
                    "model_selection_validation_session_ids": sorted({
                        session_id for row in inner_audits
                        for session_id in row["model_selection_validation_session_ids"]
                    }),
                    "threshold_calibration_session_ids": sorted({
                        session_id for row in inner_audits
                        for session_id in row["threshold_calibration_session_ids"]
                    }),
                }

        selected_probabilities = {
            mode: outer_probabilities[mode][selected_algorithms[mode]] for mode in MODALITIES
        }
        selected_thresholds = {
            mode: calibrated_thresholds[mode][selected_algorithms[mode]] for mode in MODALITIES
        }
        decisions = {
            mode: trainer.verification_acceptance_matrix(
                selected_probabilities[mode], classes, selected_thresholds[mode],
            ) for mode in MODALITIES
        }
        fused_decision = np.logical_and.reduce([decisions[mode] for mode in MODALITIES])
        predicted_hierarchy = []
        for row in fused_decision:
            accepted = np.flatnonzero(row)
            predicted_hierarchy.append(classes[int(accepted[0])] if len(accepted) == 1 else "REJECT")
        truth, _ = trainer.identity_trials(selected_probabilities["fusion"], test_labels, classes)
        hierarchy_verify = trainer.metric_dict(truth, fused_decision.ravel().astype(np.int32))
        hierarchy_metrics = _classification_metrics(
            test_labels, np.asarray(predicted_hierarchy, dtype=object), classes,
            confusion_labels=[*classes, "REJECT"],
        )
        hierarchy_metrics.update({
            "far": hierarchy_verify["far"], "frr": hierarchy_verify["frr"],
            "genuine_trials": hierarchy_verify["genuine_trials"],
            "impostor_trials": hierarchy_verify["impostor_trials"],
            "verification_confusion_matrix": hierarchy_verify["confusion_matrix"],
        })
        hierarchy_fold_rows.append(hierarchy_metrics)

        test_pairs = [{
            "session_id": session_ids[index],
            "face_session_id": by_id[session_ids[index]]["face_session_id"],
            "voice_session_id": by_id[session_ids[index]]["voice_session_id"],
        } for index in test_indices]
        fold_audits.append({
            "repeat": outer["repeat"], "fold": outer["fold"],
            "outer_train_session_ids": outer["outer_train_session_ids"],
            "outer_test_session_ids": outer["outer_test_session_ids"],
            "outer_test_pairs": test_pairs,
            "outer_preprocessing_fit_session_ids": outer["outer_train_session_ids"],
            "inner_folds": inner_audits,
            "branches": branch_audit,
            "selected_algorithms": selected_algorithms,
            "inner_selection_mean_scores": mean_scores,
            "hierarchical": {
                "selected_algorithms": selected_algorithms,
                "selected_thresholds": selected_thresholds,
                "metrics": hierarchy_metrics,
            },
        })

    aggregate = {
        mode: {
            algorithm: _aggregate_metric_rows(branch_fold_rows[mode][algorithm], classes)
            for algorithm in ALGORITHMS
        } for mode in MODALITIES
    }
    aggregate["hierarchical"] = {
        "selected_algorithm_counts": {
            mode: dict(Counter(fold["selected_algorithms"][mode] for fold in fold_audits))
            for mode in MODALITIES
        },
        "metrics": _aggregate_metric_rows(hierarchy_fold_rows, classes),
    }
    sitting_counts = {
        identity: len({event_ids[session_id] for index, session_id in enumerate(session_ids)
                       if str(labels[index]) == identity})
        for identity in classes
    }
    return {
        "format": STUDY_MANIFEST_FORMAT,
        "study_id": parsed["study_id"],
        "evaluation_status": parsed["mode"],
        "identity_scope": list(classes),
        "approved_session_ids": list(session_ids),
        "session_counts": dict(Counter(map(str, labels))),
        "owner_reported_sitting_groups_per_identity": sitting_counts,
        "review_policy": parsed["review_policy"],
        "duplicate_group_count": len(set(duplicate_groups.values())),
        "protocol": {
            "outer_splits": parsed["outer_splits"],
            "inner_splits": parsed["inner_splits"],
            "repeats": parsed["repeats"],
            "random_state": parsed["random_state"],
            "grouping": "duplicate-content groups; recording-event groups additionally grouped only for EVENT_DISJOINT",
            "model_selection": "mean inner-validation threshold objective; deterministic tie preference SVM",
            "threshold_calibration": "inner-validation folds only; mean of fold thresholds",
            "outer_test_role": "final fold scoring only; never used to fit, select, or calibrate",
        },
        "study_manifest": {
            "status": "APPROVED", "owner_review": parsed["owner_review"],
            "review_policy": parsed["review_policy"],
            "identity_scope": list(classes), "approved_session_ids": list(session_ids),
            "evaluation": {
                "mode": parsed["mode"],
                "outer_splits": parsed["outer_splits"],
                "inner_splits": parsed["inner_splits"],
                "repeats": parsed["repeats"],
                "random_state": parsed["random_state"],
                "partition_policy": (
                    "recording-event-disjoint outer and inner folds"
                    if parsed["mode"] == "EVENT_DISJOINT"
                    else "stratified duplicate-group folds; recording sittings may cross folds; SAME_SITTING_EXPLORATORY"
                ),
            },
            "sessions": parsed["rows"],
        },
        "folds": fold_audits,
        "aggregate": aggregate,
        "limitations": [
            "Same-sitting exploratory metrics estimate separation among these recorded takes only.",
            "Sessions from one sitting may occur in both train and outer-test folds; this does not establish new-sitting independence.",
            "Small, cooperative sample counts make FAR/FRR unstable; denominators and fold variability must be reported.",
            "These results are not production-grade security, population-level, anti-spoofing, or real-world FAR evidence.",
        ] if parsed["mode"] == "SAME_SITTING_EXPLORATORY" else [
            "Event-disjoint results generalize only to the represented identities and recorded conditions.",
            "Small counts still make FAR/FRR uncertain and not production-grade security evidence.",
        ],
        "candidate_saved": False,
        "candidate_activated": False,
    }
