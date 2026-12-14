"""Local, consent-based biometric dataset stored as synchronized sessions."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
from uuid import uuid4
from .features import MAX_BYTES, face_features, voice_features, fingerprint_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ROLES = ("Admin", "Staff", "Guest")
COMMAND_WORDS = {
    "OPEN_DASHBOARD": "open dashboard",
    "VIEW_REPORT": "view report",
    "LOCK_SESSION": "lock session",
}
ISOLATED_COMMAND_WORDS = {
    "OPEN_DASHBOARD": "dashboard",
    "VIEW_REPORT": "report",
    "LOCK_SESSION": "lock",
}
FINGERPRINT_LABELS = (
    "left_thumb", "left_index", "left_middle", "left_ring", "left_little",
    "right_thumb", "right_index", "right_middle", "right_ring", "right_little",
)
_SESSION_WRITE_LOCK = threading.RLock()


def init_storage():
    (DATA / "sessions").mkdir(parents=True, exist_ok=True)
    (DATA / "commands").mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if not (DATA / "users.json").exists():
        (DATA / "users.json").write_text("{}", encoding="utf-8")


def _safe_id(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,31}", value):
        raise ValueError("ID must be 2-32 characters: lowercase English letters, digits, _ or -.")
    return value


def list_users() -> dict:
    init_storage()
    return json.loads((DATA / "users.json").read_text(encoding="utf-8"))


def save_user(identifier: str, display_name: str, role: str) -> None:
    identifier = _safe_id(identifier)
    if role not in ROLES:
        raise ValueError("Unknown role")
    if not display_name.strip():
        raise ValueError("Provide a display name")
    users = list_users()
    if identifier in users and users[identifier]["name"] != display_name.strip():
        raise ValueError("This ID is already assigned to a different name")
    users[identifier] = {"name": display_name.strip(), "role": role}
    (DATA / "users.json").write_text(
        json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_session(identifier: str, face_bytes: bytes, voice_bytes: bytes,
                fingerprint_bytes: bytes | None = None,
                fingerprint_label: str | None = None,
                metadata: dict | None = None) -> str:
    users = list_users()
    identifier = _safe_id(identifier)
    if identifier not in users:
        raise ValueError("Add the person first")
    if fingerprint_bytes and fingerprint_label not in FINGERPRINT_LABELS:
        raise ValueError("Choose an explicit fingerprint finger label before enrollment.")
    if not fingerprint_bytes and fingerprint_label is not None:
        raise ValueError("A finger label cannot be saved without a fingerprint image.")
    if fingerprint_bytes:
        previous_labels = {
            row.get("fingerprint_label") for row in sessions()
            if row["person"] == identifier and row.get("fingerprint")
        }
        previous_labels.discard(None)
        if previous_labels and fingerprint_label not in previous_labels:
            raise ValueError(
                "Use the same enrolled finger label for this identity's fingerprint samples."
            )
    # Validate before saving raw sensitive data.
    face_features(face_bytes)
    voice_features(voice_bytes)
    if fingerprint_bytes:
        fingerprint_features(fingerprint_bytes)
    face_digest = hashlib.sha256(face_bytes).digest()
    voice_digest = hashlib.sha256(voice_bytes).digest()
    with _SESSION_WRITE_LOCK:
        for existing in sessions():
            try:
                if hashlib.sha256(existing["face"].read_bytes()).digest() == face_digest:
                    raise ValueError("This face sample has already been enrolled; capture a fresh sample.")
                if hashlib.sha256(existing["voice"].read_bytes()).digest() == voice_digest:
                    raise ValueError("This voice sample has already been enrolled; record a fresh sample.")
            except OSError:
                continue

        session_id = uuid4().hex[:12]
        folder = DATA / "sessions" / identifier / session_id
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "face.png").write_bytes(face_bytes)
        (folder / "voice.wav").write_bytes(voice_bytes)
        if fingerprint_bytes:
            (folder / "fingerprint.png").write_bytes(fingerprint_bytes)
        session_metadata = {
            "id": session_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if fingerprint_bytes:
            session_metadata["fingerprint_label"] = fingerprint_label
        for key in ("enrollment_type", "authorized_by", "consent_confirmed",
                    "face_voice_verification"):
            if metadata and key in metadata:
                session_metadata[key] = metadata[key]
        (folder / "session.json").write_text(
            json.dumps(session_metadata, ensure_ascii=False),
            encoding="utf-8"
        )
    return session_id


def add_evaluation_quarantine_sample(identifier: str, face_bytes: bytes,
                                     voice_bytes: bytes, *, metadata: dict) -> str:
    """Store a consented, unverified pair outside sessions and training artifacts."""
    users = list_users()
    identifier = _safe_id(identifier)
    if identifier not in users:
        raise ValueError("Choose an already registered identity for the review claim.")
    if (metadata.get("consent_confirmed") is not True
            or metadata.get("consent_scope") != "evaluation_only"):
        raise ValueError("Explicit evaluation-only consent is required.")
    if metadata.get("owner_present_confirmed") is not True:
        raise ValueError("The sample owner must be present for local collection.")
    if not str(metadata.get("collector_id", "")).strip():
        raise ValueError("Enter the local collector identity for provenance.")
    if (not face_bytes or len(face_bytes) > MAX_BYTES
            or not (bytes(face_bytes).startswith(b"\x89PNG\r\n\x1a\n")
                    or bytes(face_bytes).startswith(b"\xff\xd8\xff"))):
        raise ValueError("Provide a JPG or PNG face image within the size limit.")
    if (not voice_bytes or len(voice_bytes) > MAX_BYTES
            or len(voice_bytes) < 12
            or bytes(voice_bytes[:4]) != b"RIFF"
            or bytes(voice_bytes[8:12]) != b"WAVE"):
        raise ValueError("Provide a WAV recording within the size limit.")

    quarantine_root = DATA / "evaluation_quarantine" / identifier
    quarantine_root.mkdir(parents=True, exist_ok=True)
    sample_id = uuid4().hex[:12]
    temporary = quarantine_root / f".{sample_id}.tmp"
    destination = quarantine_root / sample_id
    temporary.mkdir(exist_ok=False)
    payload = {
        "sample_id": sample_id,
        "claimed_identity_id": identifier,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "enrollment_type": "evaluation_only_quarantine",
        "consent_confirmed": True,
        "consent_scope": "evaluation_only",
        "consent_confirmation_method": "in_app_explicit_checkbox",
        "owner_present_confirmed": True,
        "collector_id": str(metadata["collector_id"]).strip(),
        "collector_id_source": "local_operator_attestation",
        "identity_review_status": "PENDING_REVIEW",
        "quality_review_status": "PENDING_HUMAN_REVIEW",
        "eligible_for_training": False,
        "authenticated_session_created": False,
        "permissions_granted": False,
        "commands_authorized": False,
    }
    try:
        (temporary / "face.png").write_bytes(face_bytes)
        (temporary / "voice.wav").write_bytes(voice_bytes)
        (temporary / "evaluation.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        temporary.replace(destination)
    except Exception:
        for child in temporary.iterdir():
            child.unlink()
        temporary.rmdir()
        raise
    return sample_id


def sessions() -> list[dict]:
    init_storage()
    users = list_users()
    known = set(users)
    items = []
    for person_dir in sorted((DATA / "sessions").iterdir()):
        if not person_dir.is_dir() or person_dir.name not in known:
            continue
        for folder in sorted(person_dir.iterdir()):
            face, voice, fingerprint = folder / "face.png", folder / "voice.wav", folder / "fingerprint.png"
            if folder.is_dir() and face.exists() and voice.exists():
                metadata = {}
                metadata_path = folder / "session.json"
                if metadata_path.is_file():
                    try:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        metadata = {}
                items.append({"id": folder.name, "person": person_dir.name,
                              "stored_person": person_dir.name,
                              "label_override_applied": False,
                              "quality_review_status": "NOT_REVIEWED",
                              "enrollment_type": metadata.get("enrollment_type"),
                              "consent_confirmed": metadata.get("consent_confirmed"),
                              "consent_scope": metadata.get("consent_scope"),
                              "consent_evidence_reference": metadata.get("consent_evidence_reference"),
                              "face": face, "voice": voice,
                              "fingerprint": fingerprint if fingerprint.exists() else None,
                              "fingerprint_label": metadata.get("fingerprint_label")})

    override_path = DATA / "session_identity_overrides.json"
    if not override_path.is_file():
        return items
    try:
        manifest = json.loads(override_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Session identity override manifest is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != "identityguard-session-label-overrides-v1":
        raise ValueError("Session identity override manifest has an unsupported format.")
    overrides = manifest.get("overrides")
    quality_rows = manifest.get("quality_review", [])
    if not isinstance(overrides, list) or not isinstance(quality_rows, list):
        raise ValueError("Session identity override manifest has invalid rows.")

    by_session: dict[str, dict] = {}
    for row in items:
        if row["id"] in by_session:
            raise ValueError(f"Duplicate session ID prevents safe label mapping: {row['id']}")
        by_session[row["id"]] = row

    seen_overrides: set[str] = set()
    for override in overrides:
        if not isinstance(override, dict):
            raise ValueError("Session identity override row must be an object.")
        session_id = str(override.get("session_id", ""))
        if not session_id or session_id in seen_overrides:
            raise ValueError("Session identity overrides contain a missing or duplicate session ID.")
        seen_overrides.add(session_id)
        row = by_session.get(session_id)
        original = override.get("stored_identity_id")
        corrected = override.get("corrected_identity_id")
        if row is None or row["stored_person"] != original:
            raise ValueError(f"Session identity override does not match stored session {session_id}.")
        if not isinstance(corrected, str) or corrected not in known:
            raise ValueError(f"Corrected identity is not registered for session {session_id}.")
        if (override.get("face_review_status") != "Wrong identity label"
                or override.get("face_corrected_identity_id") != corrected
                or override.get("voice_review_status") != "identified"
                or override.get("voice_review_speaker") != corrected
                or override.get("identity_decision") != "confirmed_face_voice_agree"):
            raise ValueError(f"Face and voice review decisions disagree for session {session_id}.")
        row["person"] = corrected
        row["label_override_applied"] = True
        row["quality_review_status"] = str(
            override.get("quality_review_status", "PENDING_HUMAN_REVIEW")
        )

    seen_quality: set[str] = set()
    for quality in quality_rows:
        if not isinstance(quality, dict):
            raise ValueError("Quality review row must be an object.")
        session_id = str(quality.get("session_id", ""))
        if not session_id or session_id in seen_quality or session_id not in by_session:
            raise ValueError("Quality review rows contain a missing, duplicate, or unknown session ID.")
        seen_quality.add(session_id)
        by_session[session_id]["quality_review_status"] = str(
            quality.get("quality_status", "PENDING_HUMAN_REVIEW")
        )
    return items


def session_counts():
    return Counter(s["person"] for s in sessions())


def add_command_audio(person: str, command: str, audio_bytes: bytes) -> str:
    if person not in list_users():
        raise ValueError("Add the person before recording commands")
    if command not in COMMAND_WORDS:
        raise ValueError("Unknown command")
    voice_features(audio_bytes)
    folder = DATA / "commands" / command / person
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex[:12]}.wav"
    path.write_bytes(audio_bytes)
    return str(path)


def command_samples() -> list[tuple[str, Path]]:
    output = []
    for cmd in COMMAND_WORDS:
        folder = DATA / "commands" / cmd
        if folder.exists():
            output.extend((cmd, path) for path in sorted(folder.glob("*/*.wav")))
    return output


def add_isolated_command_audio(person: str, command: str, audio_bytes: bytes,
                              metadata: dict | None = None) -> str:
    """Save a single-word command under its biometrically verified Team identity."""
    if person not in list_users():
        raise ValueError("The command speaker must be a registered Team identity.")
    if command not in ISOLATED_COMMAND_WORDS:
        raise ValueError("Unknown isolated command action.")
    supplied = metadata or {}
    if supplied.get("consent_confirmed") is not True:
        raise ValueError("Explicit recording consent is required before saving a command sample.")
    from .command_enrollment import validate_isolated_word_audio
    quality = validate_isolated_word_audio(audio_bytes)
    voice_features(audio_bytes)
    import hashlib
    audio_digest = hashlib.sha256(audio_bytes).hexdigest()
    for existing_command, existing_path in isolated_command_samples():
        if existing_path.parent.name != person:
            continue
        previous = isolated_command_metadata(existing_path)
        previous_digest = previous.get("audio_sha256")
        if not previous_digest:
            try:
                previous_digest = hashlib.sha256(existing_path.read_bytes()).hexdigest()
            except OSError:
                continue
        if previous_digest == audio_digest:
            raise ValueError("Duplicate recording: this exact audio is already enrolled for this identity.")
    folder = DATA / "commands_isolated" / command / person
    folder.mkdir(parents=True, exist_ok=True)
    sample_id = uuid4().hex[:12]
    path = folder / f"{sample_id}.wav"
    path.write_bytes(audio_bytes)
    metadata = {
        "sample_id": sample_id,
        "identity_id": person,
        "command": command,
        "collection_session_id": supplied.get("collection_session_id") or uuid4().hex,
        "provenance": supplied.get("provenance", "verified_local_voice_capture"),
        "speaker_verification": supplied.get(
            "speaker_verification", "passed by active biometric session"
        ),
        "admin_identity": supplied.get("admin_identity"),
        "word_reviewed_by_admin": bool(supplied.get("word_reviewed_by_admin")),
        "word_reviewed_by_verified_speaker": bool(
            supplied.get("word_reviewed_by_verified_speaker")
        ),
        "consent_confirmed": True,
        "invitation_id": supplied.get("invitation_id"),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "audio_sha256": audio_digest,
        "audio_quality": supplied.get("audio_quality", quality),
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return str(path)


def isolated_command_metadata(audio_path: str | Path) -> dict:
    """Read non-sensitive collection provenance stored beside one command WAV."""
    path = Path(audio_path).with_suffix(".json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def isolated_command_sample_approved(command: str, audio_path: str | Path) -> bool:
    """Only reviewed, voice-matched, identity/label-bound WAVs enter training."""
    path = Path(audio_path)
    metadata = isolated_command_metadata(path)
    expected_owner = path.parent.name
    if (metadata.get("identity_id") != expected_owner
            or metadata.get("command") != command
            or metadata.get("consent_confirmed") is not True
            or not (metadata.get("word_reviewed_by_admin")
                    or metadata.get("word_reviewed_by_verified_speaker"))
            or metadata.get("speaker_verification") != "passed against target Team voice model"):
        return False
    digest = metadata.get("audio_sha256")
    if digest:
        try:
            import hashlib
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                return False
        except OSError:
            return False
    return bool(metadata.get("collection_session_id"))


def isolated_command_samples() -> list[tuple[str, Path]]:
    """Return only new single-word recordings, never the legacy phrase dataset."""
    output = []
    for command in ISOLATED_COMMAND_WORDS:
        folder = DATA / "commands_isolated" / command
        if folder.exists():
            output.extend((command, path) for path in sorted(folder.glob("*/*.wav")))
    return output
