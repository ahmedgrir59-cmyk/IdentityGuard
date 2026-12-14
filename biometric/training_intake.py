"""Quarantined, consented training intake with explicit independent review."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4

from .features import MAX_BYTES
from .store import ARTIFACTS, DATA, _safe_id, list_users, sessions


INTAKE_ROOT = "training_quarantine"
INTAKE_FORMAT = "identityguard-training-intake-v1"
REVIEW_FORMAT = "identityguard-training-intake-review-v1"
PARTITIONS = ("train", "validation", "holdout")
AUTHORIZATION_METHODS = (
    "in_person_institution_id_checked",
    "documented_institution_authorization",
)
LEGACY_REVIEW_SHA256 = {
    "face_review_decisions.json": "6f108da73bbe7a1be56607cd703ea1b2f80dd1c51565236d2eea9bd0ce65624c",
    "voice_review_decisions.json": "e61418e4e4e5522942c1ba748f3ac21f0e44e9619b3e7aefd3c5683ffbf91fd3",
    "remaining_voice_label_audit_decisions.json": "06a07e232d7298ea1668d0ce86251e3e36d5f8b17200433b212986de04832b36",
}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _required_reference(value, label: str) -> str:
    reference = str(value or "").strip()
    if len(reference) < 3 or len(reference) > 160:
        raise ValueError(f"Provide a valid {label} reference (3-160 characters).")
    return reference


def _legacy_review_sources() -> tuple[Path, dict[str, str]]:
    root = (ARTIFACTS / "private_review_evidence").resolve()
    matches = [directory for directory in root.glob("recovered_*")
               if all((directory / name).is_file() for name in LEGACY_REVIEW_SHA256)]
    if len(matches) != 1:
        raise ValueError("Recovered legacy review evidence is missing or ambiguous.")
    hashes = {}
    for name, expected in LEGACY_REVIEW_SHA256.items():
        actual = hashlib.sha256((matches[0] / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Legacy review evidence hash mismatch: {name}.")
        hashes[name] = actual
    return matches[0], hashes


def import_legacy_training_session(session_id: str, *, candidate_id: str,
                                   consent_confirmed: bool,
                                   consent_evidence_reference: str,
                                   owner_present_confirmed: bool,
                                   identity_authorization_method: str,
                                   identity_authorization_reference: str,
                                   collector_id: str,
                                   source_provenance_reference: str) -> str:
    """Copy one consented legacy train/validation pair into quarantine, still pending review.

    The original session, corrected-label overlay, and recovered reviews are read-only.
    Existing holdout/test sessions and any session with a quality flag are never imported.
    """
    if not isinstance(session_id, str) or not re.fullmatch(r"[a-f0-9]{12}", session_id):
        raise ValueError("Provide the exact 12-character legacy source-session ID.")
    if consent_confirmed is not True:
        raise ValueError("Explicit consent for biometric model training and evaluation is required.")
    if owner_present_confirmed is not True:
        raise ValueError("Documented identity-owner authorization is required for legacy reuse.")
    if identity_authorization_method not in AUTHORIZATION_METHODS:
        raise ValueError("Use an accepted documented identity-authorization method.")
    consent_reference = _required_reference(consent_evidence_reference, "consent evidence")
    authorization_reference = _required_reference(
        identity_authorization_reference, "identity authorization evidence",
    )
    provenance_reference = _required_reference(
        source_provenance_reference, "original collection provenance",
    )
    collector = str(collector_id or "").strip()
    if len(collector) < 2 or len(collector) > 120:
        raise ValueError("Provide the genuine original collector's name or institutional ID.")

    candidate_root = (ARTIFACTS / "team_candidates").resolve()
    if not re.fullmatch(r"candidate_[A-Za-z0-9_-]{3,80}", str(candidate_id or "")):
        raise ValueError("Provide the staged candidate directory name.")
    candidate = (candidate_root / candidate_id).resolve()
    if not candidate.is_relative_to(candidate_root) or not (candidate / "metrics.json").is_file():
        raise ValueError("The staged candidate metrics are missing or outside the candidate root.")
    pointer_path = ARTIFACTS / "active_team_model.json"
    if pointer_path.is_file():
        try:
            active = json.loads(pointer_path.read_text(encoding="utf-8"))
            if not isinstance(active, dict) or not str(active.get("active_candidate", "")).strip():
                raise ValueError("The active candidate pointer is invalid; legacy import is blocked.")
            active_path = Path(str(active["active_candidate"]))
            active_path = active_path.resolve() if active_path.is_absolute() else (ARTIFACTS / active_path).resolve()
            if active_path == candidate:
                raise ValueError("Legacy sessions may only be sourced from a non-active staged candidate.")
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("The active candidate pointer is unreadable; legacy import is blocked.") from exc
    try:
        metrics = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Staged candidate metrics are unreadable: {exc}") from exc
    partitions = metrics.get("partition_session_ids")
    if not isinstance(partitions, dict):
        raise ValueError("Staged candidate has no fixed source-session partitions.")
    partition_rows = {part: partitions.get(part) for part in ("train", "validation", "test")}
    if any(not isinstance(ids, list) for ids in partition_rows.values()):
        raise ValueError("Staged candidate source-session partitions are malformed.")
    all_ids = [str(source_id) for ids in partition_rows.values() for source_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Staged candidate source-session partitions overlap or contain duplicates.")
    source_partition = next(
        (part for part in ("train", "validation", "test")
         if session_id in partition_rows[part]), None,
    )
    if source_partition not in {"train", "validation"}:
        raise ValueError("Only legacy train or validation sessions can be reused; test/holdout is excluded.")

    records = [row for row in sessions() if row.get("id") == session_id]
    if len(records) != 1:
        raise ValueError("Legacy source session is missing or ambiguous in the registered dataset.")
    source = records[0]
    identity = source.get("person")
    if identity not in list_users():
        raise ValueError("Legacy source identity is not currently registered.")

    evidence_dir, evidence_hashes = _legacy_review_sources()
    overlay_path = DATA / "session_identity_overrides.json"
    try:
        overlay_bytes = overlay_path.read_bytes()
        overlay = json.loads(overlay_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrected identity overlay is unreadable: {exc}") from exc
    if overlay.get("format") != "identityguard-session-label-overrides-v1":
        raise ValueError("Corrected identity overlay has an unsupported format.")
    sources = overlay.get("source_reviews", {})
    if (sources.get("face", {}).get("sha256") != evidence_hashes["face_review_decisions.json"]
            or sources.get("voice", {}).get("sha256") != evidence_hashes["voice_review_decisions.json"]):
        raise ValueError("Recovered face/voice evidence does not match the corrected overlay hashes.")
    evidence_rows = {}
    for filename in LEGACY_REVIEW_SHA256:
        payload = json.loads((evidence_dir / filename).read_text(encoding="utf-8"))
        for row in payload.get("decisions", []):
            evidence_rows.setdefault(row.get("session_id"), {})[filename] = row
    decisions = evidence_rows.get(session_id, {})
    face_decision = decisions.get("face_review_decisions.json")
    voice_decision = decisions.get("voice_review_decisions.json")
    audit_decision = decisions.get("remaining_voice_label_audit_decisions.json")
    if not face_decision:
        raise ValueError("Legacy source has no recovered face-review decision.")
    if face_decision.get("decision") not in {"Wrong identity label", "Needs further review"}:
        raise ValueError("Legacy source has a rejected or unsupported face identity decision.")
    voice_speaker = None
    if voice_decision:
        if (voice_decision.get("voice_review_status") == "identified"
                and voice_decision.get("reviewer_confirmed_face_identity_id") == identity):
            voice_speaker = voice_decision.get("reviewed_voice_speaker")
    elif audit_decision and audit_decision.get("voice_review_status") == "identified":
        if audit_decision.get("registered_identity_id") == identity:
            voice_speaker = audit_decision.get("reviewed_voice_speaker")
    if voice_speaker != identity:
        raise ValueError("Completed voice review does not match the corrected session identity.")
    if face_decision.get("decision") == "Wrong identity label":
        matching_override = next((row for row in overlay.get("overrides", [])
                                  if row.get("session_id") == session_id), None)
        if (not matching_override
                or matching_override.get("corrected_identity_id") != identity
                or matching_override.get("face_corrected_identity_id") != identity
                or matching_override.get("voice_review_speaker") != identity
                or matching_override.get("identity_decision") != "confirmed_face_voice_agree"):
            raise ValueError("Corrected legacy face/voice labels do not match the preserved overlay.")
    elif face_decision.get("identity_id") != source.get("stored_person"):
        raise ValueError("Pending legacy face decision does not match the stored source identity.")
    flags = (audit_decision or {}).get("quality_flags", [])
    if flags:
        raise ValueError("Quality-flagged legacy sessions are excluded until independently resolved.")

    session_path = Path(source["face"]).parent.resolve()
    session_root = (DATA / "sessions").resolve()
    if not session_path.is_relative_to(session_root):
        raise ValueError("Legacy source paths escaped the registered sessions directory.")
    source_metadata = session_path / "session.json"
    if not source_metadata.is_file():
        raise ValueError("Legacy session lacks original collection metadata and provenance.")
    metadata_bytes = source_metadata.read_bytes()
    try:
        metadata = json.loads(metadata_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError("Legacy session metadata is unreadable; provenance cannot be checked.") from exc
    if (metadata.get("id") not in {None, session_id}
            or not (metadata.get("created_at") or metadata.get("created_at_utc")
                    or metadata.get("created_utc"))):
        raise ValueError("Legacy session metadata does not establish its ID and collection time.")
    metadata_collector = metadata.get("collector_id", metadata.get("collector"))
    if metadata_collector and str(metadata_collector).strip() != collector:
        raise ValueError("Provided collector identity conflicts with original session metadata.")
    metadata_hash = hashlib.sha256(metadata_bytes).hexdigest()
    face_bytes, voice_bytes = Path(source["face"]).read_bytes(), Path(source["voice"]).read_bytes()
    if (not face_bytes or len(face_bytes) > MAX_BYTES
            or not (face_bytes.startswith(b"\x89PNG\r\n\x1a\n")
                    or face_bytes.startswith(b"\xff\xd8\xff"))):
        raise ValueError("Legacy face image is missing, unsupported, or outside the local size limit.")
    if (not voice_bytes or len(voice_bytes) > MAX_BYTES or len(voice_bytes) < 12
            or voice_bytes[:4] != b"RIFF" or voice_bytes[8:12] != b"WAVE"):
        raise ValueError("Legacy voice recording is missing, unsupported, or outside the local size limit.")

    root = (DATA / INTAKE_ROOT / identity).resolve()
    intake_base = (DATA / INTAKE_ROOT).resolve()
    if not root.is_relative_to(intake_base):
        raise ValueError("Training intake path is invalid.")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / session_id
    if destination.exists():
        raise ValueError("This legacy source session has already been imported.")
    temporary = root / f".{session_id}.{uuid4().hex}.tmp"
    temporary.mkdir(exist_ok=False)
    intake = {
        "format": INTAKE_FORMAT,
        "sample_id": session_id,
        "identity_id": identity,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "intended_partition": source_partition,
        "consent_confirmed": True,
        "consent_scope": "training_and_evaluation",
        "consent_evidence_reference": consent_reference,
        "identity_authorization_method": identity_authorization_method,
        "identity_authorization_reference": authorization_reference,
        "owner_present_confirmed": True,
        "collector_id": collector,
        "collector_attribution": "documented_legacy_provenance",
        "face_sha256": _sha256(face_bytes),
        "voice_sha256": _sha256(voice_bytes),
        "identity_review_status": "PENDING_REVIEW",
        "quality_review_status": "PENDING_HUMAN_REVIEW",
        "training_eligible": False,
        "authenticated_session_created": False,
        "permissions_granted": False,
        "commands_authorized": False,
        "source_kind": "legacy_session",
        "legacy_source_session_id": session_id,
        "legacy_source_candidate_id": candidate_id,
        "legacy_source_partition": source_partition,
        "legacy_source_metadata_sha256": metadata_hash,
        "legacy_source_overlay_sha256": hashlib.sha256(overlay_bytes).hexdigest(),
        "legacy_source_review_evidence_sha256": evidence_hashes,
        "legacy_source_provenance_reference": provenance_reference,
    }
    try:
        (temporary / "face.png").write_bytes(face_bytes)
        (temporary / "voice.wav").write_bytes(voice_bytes)
        _write_json_atomic(temporary / "intake.json", intake)
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return session_id


def collect_training_intake_sample(identity_id: str, *, face_bytes: bytes,
                                   voice_bytes: bytes, partition: str,
                                   consent_confirmed: bool,
                                   consent_evidence_reference: str,
                                   owner_present_confirmed: bool,
                                   identity_authorization_method: str,
                                   identity_authorization_reference: str,
                                   collector_id: str,
                                   remote_invitation_id: str | None = None,
                                   remote_consent_timestamp_utc: str | None = None) -> str:
    """Save a new sample pair to quarantine; no features, session, or access are created."""
    identity_id = _safe_id(identity_id)
    if identity_id not in list_users():
        raise ValueError("Training intake can only be collected for an existing registered identity.")
    if consent_confirmed is not True:
        raise ValueError("Explicit consent for biometric model training and evaluation is required.")
    remote_collection = bool(str(remote_invitation_id or "").strip())
    if owner_present_confirmed is not True and not remote_collection:
        raise ValueError("The identity owner must be present unless this is an approved remote invitation.")
    if remote_collection:
        if (owner_present_confirmed is not False
                or identity_authorization_method != "documented_institution_authorization"):
            raise ValueError("Remote samples require documented institutional authorization and remote provenance.")
        if not str(remote_consent_timestamp_utc or "").strip():
            raise ValueError("Remote sample consent timestamp is required.")
        try:
            datetime.fromisoformat(str(remote_consent_timestamp_utc))
        except ValueError as exc:
            raise ValueError("Remote consent timestamp must be an ISO-8601 value.") from exc
    if partition not in PARTITIONS:
        raise ValueError("Choose a fixed train, validation, or holdout partition.")
    if identity_authorization_method not in AUTHORIZATION_METHODS:
        raise ValueError("Use an accepted in-person or documented institutional authorization method.")
    consent_reference = _required_reference(consent_evidence_reference, "consent evidence")
    identity_reference = _required_reference(
        identity_authorization_reference, "identity authorization evidence",
    )
    collector = str(collector_id or "").strip()
    if len(collector) < 2 or len(collector) > 120:
        raise ValueError("Enter the collector's genuine name or institutional ID.")
    if not isinstance(face_bytes, bytes) or not face_bytes or len(face_bytes) > MAX_BYTES:
        raise ValueError("Provide a face image within the local size limit.")
    if not (face_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            or face_bytes.startswith(b"\xff\xd8\xff")):
        raise ValueError("Face input must be a JPG or PNG image.")
    if not isinstance(voice_bytes, bytes) or not voice_bytes or len(voice_bytes) > MAX_BYTES:
        raise ValueError("Provide a WAV recording within the local size limit.")
    if (len(voice_bytes) < 12 or voice_bytes[:4] != b"RIFF"
            or voice_bytes[8:12] != b"WAVE"):
        raise ValueError("Voice input must be a WAV recording.")

    root = (DATA / INTAKE_ROOT / identity_id).resolve()
    intake_base = (DATA / INTAKE_ROOT).resolve()
    if not root.is_relative_to(intake_base):
        raise ValueError("Training intake path is invalid.")
    root.mkdir(parents=True, exist_ok=True)
    face_digest, voice_digest = _sha256(face_bytes), _sha256(voice_bytes)
    for metadata_path in intake_base.glob("*/*/intake.json"):
        try:
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (existing.get("face_sha256") == face_digest
                or existing.get("voice_sha256") == voice_digest):
            raise ValueError("This exact face or voice file is already in training quarantine.")

    sample_id = uuid4().hex[:12]
    temporary = root / f".{sample_id}.tmp"
    destination = root / sample_id
    temporary.mkdir(exist_ok=False)
    intake = {
        "format": INTAKE_FORMAT,
        "sample_id": sample_id,
        "identity_id": identity_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "intended_partition": partition,
        "consent_confirmed": True,
        "consent_scope": "training_and_evaluation",
        "consent_evidence_reference": consent_reference,
        "identity_authorization_method": identity_authorization_method,
        "identity_authorization_reference": identity_reference,
        "owner_present_confirmed": True,
        "collector_id": collector,
        "collector_attribution": "local_operator_attestation",
        "face_sha256": face_digest,
        "voice_sha256": voice_digest,
        "identity_review_status": "PENDING_REVIEW",
        "quality_review_status": "PENDING_HUMAN_REVIEW",
        "training_eligible": False,
        "authenticated_session_created": False,
        "permissions_granted": False,
        "commands_authorized": False,
        "remote_registration": remote_collection,
        "remote_invitation_id": str(remote_invitation_id).strip() if remote_collection else None,
        "remote_consent_timestamp_utc": str(remote_consent_timestamp_utc).strip() if remote_collection else None,
        "remote_identity_authorization_status": "PENDING_REVIEW" if remote_collection else None,
    }
    try:
        (temporary / "face.png").write_bytes(face_bytes)
        (temporary / "voice.wav").write_bytes(voice_bytes)
        _write_json_atomic(temporary / "intake.json", intake)
        temporary.replace(destination)
    except Exception:
        for path in temporary.iterdir():
            path.unlink()
        temporary.rmdir()
        raise
    return sample_id


def _find_sample(sample_id: str) -> tuple[Path, dict]:
    if not isinstance(sample_id, str) or not re.fullmatch(r"[a-f0-9]{12}", sample_id):
        raise ValueError("Provide the 12-character quarantine sample ID.")
    root = (DATA / INTAKE_ROOT).resolve()
    matches = list(root.glob(f"*/{sample_id}/intake.json"))
    if len(matches) != 1:
        raise ValueError("Training quarantine sample ID is missing or ambiguous.")
    sample_dir = matches[0].parent.resolve()
    if not sample_dir.is_relative_to(root):
        raise ValueError("Training quarantine sample path is invalid.")
    try:
        intake = json.loads(matches[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Training quarantine metadata is unreadable: {exc}") from exc
    if intake.get("format") != INTAKE_FORMAT or intake.get("sample_id") != sample_id:
        raise ValueError("Training quarantine metadata has an unsupported format or ID.")
    return sample_dir, intake


def record_training_intake_review(sample_id: str, *, identity_decision: str,
                                  quality_decision: str,
                                  identity_reviewer_id: str,
                                  quality_reviewer_id: str,
                                  identity_evidence_reference: str,
                                  quality_review_notes: str) -> None:
    """Record one immutable identity and quality review; no media features are read."""
    sample_dir, intake = _find_sample(sample_id)
    review_path = sample_dir / "review.json"
    if review_path.exists():
        raise ValueError("This sample already has a recorded review; collect a new sample for reconsideration.")
    if identity_decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("Identity review decision must be APPROVED or REJECTED.")
    if quality_decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("Quality review decision must be APPROVED or REJECTED.")
    collector = str(intake.get("collector_id", "")).strip()
    identity_reviewer = str(identity_reviewer_id or "").strip()
    quality_reviewer = str(quality_reviewer_id or "").strip()
    if (not identity_reviewer or not quality_reviewer
            or collector in {identity_reviewer, quality_reviewer}):
        raise ValueError("Both reviewers must be named and independent from the collector.")
    if identity_reviewer == quality_reviewer:
        raise ValueError("Identity and quality decisions require distinct reviewers.")
    identity_evidence = _required_reference(
        identity_evidence_reference, "independent identity review evidence",
    )
    quality_notes = str(quality_review_notes or "").strip()
    if len(quality_notes) < 8 or len(quality_notes) > 1000:
        raise ValueError("Record a concrete quality review note (8-1000 characters).")
    review = {
        "format": REVIEW_FORMAT,
        "sample_id": sample_id,
        "intake_sha256": _sha256((sample_dir / "intake.json").read_bytes()),
        "reviewed_utc": datetime.now(timezone.utc).isoformat(),
        "identity_decision": identity_decision,
        "identity_review_status": identity_decision,
        "identity_reviewer_id": identity_reviewer,
        "identity_evidence_reference": identity_evidence,
        "quality_decision": quality_decision,
        "quality_review_status": quality_decision,
        "quality_reviewer_id": quality_reviewer,
        "quality_review_notes": quality_notes,
        "remote_identity_authorization_status": (
            identity_decision if intake.get("remote_registration") is True else None
        ),
    }
    _write_json_atomic(review_path, review)


def list_training_intake_samples() -> list[dict]:
    """List intake provenance and review status without opening biometric media."""
    root = (DATA / INTAKE_ROOT).resolve()
    if not root.is_dir():
        return []
    rows = []
    for metadata_path in sorted(root.glob("*/*/intake.json")):
        # This intentionally excludes unusual nested folder names from the supported layout.
        sample_dir = metadata_path.parent.resolve()
        if not sample_dir.is_relative_to(root):
            raise ValueError("Training intake sample escaped its storage root.")
        try:
            intake = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Training intake metadata is unreadable.") from exc
        if (intake.get("format") != INTAKE_FORMAT
                or intake.get("sample_id") != sample_dir.name):
            raise ValueError("Training intake metadata has an invalid format or sample ID.")
        review_path = sample_dir / "review.json"
        review_status = "PENDING_REVIEW"
        if review_path.is_file():
            try:
                review = json.loads(review_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("Training intake review is unreadable.") from exc
            if (review.get("format") != REVIEW_FORMAT
                    or review.get("sample_id") != intake["sample_id"]
                    or review.get("intake_sha256") != _sha256(metadata_path.read_bytes())):
                raise ValueError("Training intake review is not bound to the current metadata hash.")
            review_status = "REVIEWED"
        rows.append({
            "sample_id": intake["sample_id"],
            "identity_id": intake["identity_id"],
            "partition": intake["intended_partition"],
            "created_utc": intake["created_utc"],
            "collector_id": intake["collector_id"],
            "consent_scope": intake["consent_scope"],
            "identity_review_status": intake["identity_review_status"],
            "quality_review_status": intake["quality_review_status"],
            "review_status": review_status,
            "media_path": str(sample_dir),
        })
    return rows


def load_pending_training_intake_media(sample_id: str) -> tuple[bytes, bytes]:
    """Load a pending pair for an authorized human reviewer after metadata/hash checks."""
    sample_dir, intake = _find_sample(sample_id)
    if (sample_dir / "review.json").exists():
        raise ValueError("This sample already has an immutable review decision.")
    face_path, voice_path = sample_dir / "face.png", sample_dir / "voice.wav"
    try:
        face_bytes, voice_bytes = face_path.read_bytes(), voice_path.read_bytes()
    except OSError as exc:
        raise ValueError("Pending training media is missing or unreadable.") from exc
    if (_sha256(face_bytes) != intake.get("face_sha256")
            or _sha256(voice_bytes) != intake.get("voice_sha256")):
        raise ValueError("Pending training media hash mismatch; review is blocked.")
    return face_bytes, voice_bytes


def load_approved_training_intake(partitions: set[str] | None = None) -> list[dict]:
    """Load approved pairs, optionally limiting media reads to named partitions."""
    if partitions is not None:
        partitions = set(map(str, partitions))
        if not partitions or not partitions.issubset(PARTITIONS):
            raise ValueError("Approved intake partition filter is empty or contains an unknown partition.")
    root = (DATA / INTAKE_ROOT).resolve()
    if not root.is_dir():
        return []
    registered = set(list_users())
    output, seen = [], set()
    for metadata_path in sorted(root.glob("*/*/intake.json")):
        sample_dir = metadata_path.parent.resolve()
        if not sample_dir.is_relative_to(root):
            raise ValueError("Training quarantine sample escaped its storage root.")
        try:
            intake = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Training intake metadata is unreadable: {exc}") from exc
        if (intake.get("format") != INTAKE_FORMAT
                or intake.get("sample_id") != sample_dir.name):
            raise ValueError("Training intake metadata format or sample ID is invalid.")
        if intake.get("identity_review_status") != "PENDING_REVIEW":
            raise ValueError("Identity review status in immutable intake metadata was changed.")
        if intake.get("quality_review_status") != "PENDING_HUMAN_REVIEW":
            raise ValueError("Quality review status in immutable intake metadata was changed.")
        review_path = sample_dir / "review.json"
        if not review_path.is_file():
            continue
        try:
            review = json.loads(review_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Training intake review is unreadable: {exc}") from exc
        if (review.get("format") != REVIEW_FORMAT
                or review.get("sample_id") != intake.get("sample_id")
                or review.get("intake_sha256") != _sha256(metadata_path.read_bytes())):
            raise ValueError("Training intake review is not bound to the current metadata hash.")
        if (review.get("identity_decision") != "APPROVED"
                or review.get("quality_decision") != "APPROVED"):
            continue

        identity = intake.get("identity_id")
        sample_id = intake.get("sample_id")
        partition = intake.get("intended_partition")
        if partitions is not None and partition not in partitions:
            continue
        collector = str(intake.get("collector_id", "")).strip()
        identity_reviewer = str(review.get("identity_reviewer_id", "")).strip()
        quality_reviewer = str(review.get("quality_reviewer_id", "")).strip()
        remote_authorized = (
            intake.get("remote_registration") is True
            and bool(str(intake.get("remote_invitation_id", "")).strip())
            and review.get("remote_identity_authorization_status") == "APPROVED"
            and intake.get("identity_authorization_method") == "documented_institution_authorization"
            and bool(str(intake.get("remote_consent_timestamp_utc", "")).strip())
        )
        if (identity not in registered or partition not in PARTITIONS
                or intake.get("consent_confirmed") is not True
                or intake.get("consent_scope") != "training_and_evaluation"
                or not str(intake.get("consent_evidence_reference", "")).strip()
                or not (intake.get("owner_present_confirmed") is True or remote_authorized)
                or not str(intake.get("identity_authorization_reference", "")).strip()
                or not collector or collector in {identity_reviewer, quality_reviewer}
                or not identity_reviewer or not quality_reviewer
                or identity_reviewer == quality_reviewer
                or not str(review.get("identity_evidence_reference", "")).strip()
                or len(str(review.get("quality_review_notes", "")).strip()) < 8):
            raise ValueError("Approved training intake is missing consent, authorization, or independent review evidence.")
        if intake.get("source_kind") == "legacy_session":
            source_hashes = intake.get("legacy_source_review_evidence_sha256")
            if (intake.get("legacy_source_session_id") != sample_id
                    or intake.get("legacy_source_partition") != partition
                    or partition not in {"train", "validation"}
                    or not str(intake.get("legacy_source_candidate_id", "")).startswith("candidate_")
                    or not str(intake.get("legacy_source_provenance_reference", "")).strip()
                    or not re.fullmatch(r"[a-f0-9]{64}", str(intake.get("legacy_source_metadata_sha256", "")))
                    or not re.fullmatch(r"[a-f0-9]{64}", str(intake.get("legacy_source_overlay_sha256", "")))
                    or not isinstance(source_hashes, dict)
                    or source_hashes != LEGACY_REVIEW_SHA256):
                raise ValueError("Approved legacy intake is missing verified source provenance.")
        if sample_id in seen:
            raise ValueError("Duplicate training intake sample ID.")
        seen.add(sample_id)

        face_path, voice_path = sample_dir / "face.png", sample_dir / "voice.wav"
        if not face_path.is_file() or not voice_path.is_file():
            raise ValueError(f"Approved training sample {sample_id} is missing a media file.")
        face_bytes, voice_bytes = face_path.read_bytes(), voice_path.read_bytes()
        if (_sha256(face_bytes) != intake.get("face_sha256")
                or _sha256(voice_bytes) != intake.get("voice_sha256")):
            raise ValueError(f"Approved training sample {sample_id} media hash mismatch.")
        output.append({
            "id": sample_id,
            "person": identity,
            "stored_person": identity,
            "label_override_applied": False,
            "quality_review_status": "APPROVED",
            "face": face_path,
            "voice": voice_path,
            "fingerprint": None,
            "fingerprint_label": None,
            "training_partition": partition,
            "training_intake": {
                **intake,
                **review,
                "training_eligible": True,
            },
        })
    return output


def create_fresh_holdout_manifest() -> Path:
    """Create one immutable evaluator manifest and prevent reusing its holdout IDs later."""
    from .trainer import MIN_TEST_SESSIONS_PER_IDENTITY

    records = load_approved_training_intake()
    holdout = [row for row in records if row.get("training_partition") == "holdout"]
    counts = {identity: sum(row.get("person") == identity for row in holdout)
              for identity in sorted(list_users())}
    if (set(counts) != set(list_users())
            or any(count < MIN_TEST_SESSIONS_PER_IDENTITY for count in counts.values())):
        raise ValueError(
            "Fresh holdout needs at least three approved samples for every registered identity."
        )
    sample_ids = [str(row.get("id", "")) for row in holdout]
    if not all(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Holdout source sample IDs must be present and unique.")

    root = (DATA / INTAKE_ROOT).resolve()
    already_evaluated: set[str] = set()
    for previous_manifest in root.glob("holdout_manifest_*.json"):
        try:
            previous = json.loads(previous_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Existing holdout manifest is unreadable: {exc}") from exc
        already_evaluated.update(
            str(row.get("sample_id", "")) for row in previous.get("samples", [])
            if isinstance(row, dict)
        )
    if already_evaluated.intersection(sample_ids):
        raise ValueError("A holdout sample was already assigned to an evaluation manifest; collect fresh holdout data.")

    samples = []
    for row in holdout:
        intake = row["training_intake"]
        samples.append({
            "sample_id": row["id"],
            "identity_id": row["person"],
            "face_path": f"{row['person']}/{row['id']}/face.png",
            "voice_path": f"{row['person']}/{row['id']}/voice.wav",
            "consent_confirmed": True,
            "consent_scope": "evaluation_only",
            "consent_evidence_reference": intake["consent_evidence_reference"],
            "identity_review_status": "APPROVED",
            "quality_review_status": "APPROVED",
            "collector_id": intake["collector_id"],
            "reviewer_id": intake["quality_reviewer_id"],
            "identity_authorization_reference": intake["identity_authorization_reference"],
        })
    mismatch_trials = []
    for face_row in holdout:
        for voice_row in holdout:
            if face_row["person"] == voice_row["person"]:
                continue
            mismatch_trials.append({
                "trial_id": f"mismatch-{len(mismatch_trials) + 1:03d}",
                "face_sample_id": face_row["id"],
                "voice_sample_id": voice_row["id"],
                "claimed_identity": face_row["person"],
            })
    manifest_id = uuid4().hex
    manifest = {
        "format": "identityguard-reviewed-evaluation-v1",
        "dataset_id": f"authorized-holdout-{manifest_id}",
        "partition": "holdout",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_counts": counts,
        "samples": samples,
        "mismatched_trials": mismatch_trials,
    }
    manifest_path = root / f"holdout_manifest_{manifest_id}.json"
    _write_json_atomic(manifest_path, manifest)
    return manifest_path
