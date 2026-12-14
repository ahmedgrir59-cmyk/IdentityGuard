"""Offline, one-time remote identity collection invitations and quarantine."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import zipfile
from io import BytesIO
from uuid import uuid4

from .features import MAX_BYTES
from .store import DATA, _safe_id


INVITE_FORMAT = "identityguard-remote-registration-invites-v1"
SUBMISSION_FORMAT = "identityguard-remote-registration-submission-v1"
QUARANTINE_FORMAT = "identityguard-remote-registration-quarantine-v1"
REGISTRY_PATH = DATA / "remote_identity_invites.json"
PARTITIONS = ("train", "validation", "holdout")
REMOTE_ROLES = ("Guest", "Staff")
MAX_INVITE_SECONDS = 30 * 24 * 60 * 60
REMOTE_SAMPLE_RETENTION_DAYS = 30


def _utc_now(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return datetime.fromtimestamp(float(value), tz=timezone.utc)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_registry(path=None):
    target = Path(path) if path is not None else REGISTRY_PATH
    if not target.is_file():
        return {"format": INVITE_FORMAT, "invitations": []}
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Remote registration invitation registry is unreadable.") from exc
    if value.get("format") != INVITE_FORMAT or not isinstance(value.get("invitations"), list):
        raise ValueError("Remote registration invitation registry has an unsupported format.")
    return value


def _registration_html(invitation: dict, token: str) -> str:
    data = json.dumps({
        "invitation_id": invitation["invitation_id"],
        "token": token,
        "identity_id": invitation["identity_id"],
        "display_name": invitation["display_name"],
        "expires_at_utc": invitation["expires_at_utc"],
    }, ensure_ascii=False).replace("<", "\\u003c")
    return """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IdentityGuard consented registration</title>
<style>body{font:16px system-ui;max-width:680px;margin:2rem auto;padding:0 1rem;background:#101d30;color:#eef4ff}article{padding:1rem;background:#18324d;border-radius:10px}label,input,button{display:block;margin:1rem 0}button{padding:.8rem 1.2rem}input{max-width:100%}</style></head><body>
<h1>IdentityGuard registration sample</h1><article>This private offline page sends no network requests. It collects one face image and one voice recording only after consent. The invitation does not authenticate you or grant access. The received quarantine copy is deleted within 30 days; if approved, a separate training-quarantine copy is kept under the university project retention policy. Verify the recipient and invitation with the authorized project operator before submitting.</article>
<p>Identity: <b id="who"></b></p><label><input id="consent" type="checkbox"> I explicitly consent to submit this face image and voice recording for IdentityGuard training and evaluation, subject to the retention and deletion policy given to me by the project operator.</label>
<label>Face image (use the phone camera if offered)<input id="face" type="file" accept="image/png,image/jpeg" capture="user" disabled></label>
<label>Voice recording (WAV only)<input id="voice" type="file" accept="audio/wav,.wav" capture="microphone" disabled></label>
<button id="export" disabled>Download private submission</button><p id="status">Consent is required before selecting either sample.</p>
<script>
const invite=""" + data + """;
const consent=document.getElementById('consent'),face=document.getElementById('face'),voice=document.getElementById('voice'),button=document.getElementById('export'),status=document.getElementById('status');
document.getElementById('who').textContent=invite.display_name+' ('+invite.identity_id+')';
function update(){face.disabled=!consent.checked;voice.disabled=!consent.checked;button.disabled=!(consent.checked&&face.files.length&&voice.files.length);}
consent.addEventListener('change',update);face.addEventListener('change',update);voice.addEventListener('change',update);
function dataUrl(file){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(String(r.result).split(',',2)[1]);r.onerror=reject;r.readAsDataURL(file);});}
button.addEventListener('click',async()=>{if(button.disabled)return;try{const payload={format:'identityguard-remote-registration-submission-v1',invitation_id:invite.invitation_id,token:invite.token,identity_id:invite.identity_id,display_name:invite.display_name,consent_confirmed:true,consent_timestamp_utc:new Date().toISOString(),face:{filename:face.files[0].name,mime_type:face.files[0].type,data_base64:await dataUrl(face.files[0])},voice:{filename:voice.files[0].name,mime_type:voice.files[0].type,data_base64:await dataUrl(voice.files[0])}};const blob=new Blob([JSON.stringify(payload)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='identityguard_registration_submission.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);status.textContent='Submission downloaded. Transfer this file privately to the project operator; do not post it publicly.';}catch(e){status.textContent='Could not package the submission. Try selecting the image and WAV again.';}});
</script></body></html>"""


def issue_remote_registration_invitation(identity_id: str, display_name: str, *,
                                          role: str, partition: str,
                                          administrator_id: str,
                                          registered_users: dict,
                                          ttl_seconds: int = 7 * 24 * 60 * 60,
                                          registry_path=None, now=None) -> tuple[bytes, dict]:
    identity_id = _safe_id(identity_id)
    display_name = str(display_name or "").strip()
    if len(display_name) < 2 or len(display_name) > 100:
        raise ValueError("Provide a display name between 2 and 100 characters.")
    if role not in REMOTE_ROLES:
        raise ValueError("Remote provisional identities may only receive Guest or Staff roles.")
    if partition not in PARTITIONS:
        raise ValueError("Assign a fixed train, validation, or holdout partition before issuing the invite.")
    if identity_id in registered_users:
        raise ValueError("This identity is already registered; do not create a duplicate.")
    if not str(administrator_id or "").strip():
        raise ValueError("A verified Admin attribution is required to issue an invite.")
    ttl_seconds = int(ttl_seconds)
    if not 60 <= ttl_seconds <= MAX_INVITE_SECONDS:
        raise ValueError("Invitation expiry must be between one minute and 30 days.")

    target = Path(registry_path) if registry_path is not None else REGISTRY_PATH
    registry = _read_registry(target)
    now_utc = _utc_now(now)
    for item in registry["invitations"]:
        if item.get("identity_id") == identity_id and item.get("status") in {"ACTIVE", "PENDING_REVIEW"}:
            raise ValueError("An active or pending registration invitation already exists for this ID.")
    invitation_id = uuid4().hex
    token = secrets.token_urlsafe(32)
    invitation = {
        "invitation_id": invitation_id,
        "identity_id": identity_id,
        "display_name": display_name,
        "role": role,
        "partition": partition,
        "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
        "issued_by_admin": str(administrator_id).strip(),
        "issued_at_utc": now_utc.isoformat(),
        "expires_at_utc": (now_utc + timedelta(seconds=ttl_seconds)).isoformat(),
        "status": "ACTIVE",
        "submission_id": None,
    }
    registry["invitations"].append(invitation)
    _write_json_atomic(target, registry)
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("index.html", _registration_html(invitation, token))
        archive.writestr(
            "README.txt",
            "Private IdentityGuard registration invitation. Extract and open index.html. "
            "The invite is single-purpose and expires. Consent is required before sample selection. "
            "The remote quarantine copy is deleted within 30 days; approved training intake follows the project retention policy. "
            "Return the downloaded submission privately to the project operator. Do not post it publicly.",
        )
    return output.getvalue(), {key: invitation[key] for key in (
        "invitation_id", "identity_id", "role", "partition", "expires_at_utc",
    )}


def revoke_remote_registration_invitation(invitation_id: str, *, administrator_id: str,
                                          registry_path=None, now=None) -> None:
    if not str(administrator_id or "").strip():
        raise ValueError("Admin attribution is required to revoke an invitation.")
    registry = _read_registry(registry_path)
    rows = [row for row in registry["invitations"] if row.get("invitation_id") == invitation_id]
    if len(rows) != 1:
        raise ValueError("Remote registration invitation is missing or ambiguous.")
    row = rows[0]
    if row.get("status") not in {"ACTIVE", "PENDING_REVIEW"}:
        raise ValueError("Only active or pending invitations can be revoked.")
    row["status"] = "REVOKED"
    row["revoked_at_utc"] = _utc_now(now).isoformat()
    row["revoked_by_admin"] = str(administrator_id).strip()
    _write_json_atomic(Path(registry_path) if registry_path is not None else REGISTRY_PATH, registry)


def _decode_sample(row, *, kind):
    if not isinstance(row, dict):
        raise ValueError(f"Remote {kind} payload is malformed.")
    encoded = row.get("data_base64")
    if not isinstance(encoded, str) or len(encoded) > ((MAX_BYTES + 2) // 3) * 4 + 8:
        raise ValueError(f"Remote {kind} payload is missing or too large.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError(f"Remote {kind} payload is not valid base64.") from exc
    if not data or len(data) > MAX_BYTES:
        raise ValueError(f"Remote {kind} sample exceeds the local size limit.")
    if kind == "face" and not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise ValueError("Remote face sample must be a PNG or JPEG image.")
    if kind == "voice" and (len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE"):
        raise ValueError("Remote voice sample must be a WAV recording.")
    return data


def save_remote_registration_submission(payload: bytes, *, registry_path=None,
                                         quarantine_root=None, registered_users=None,
                                         now=None) -> dict:
    if not isinstance(payload, bytes) or len(payload) > (MAX_BYTES * 3 + 64_000):
        raise ValueError("Remote registration response is missing or exceeds the transfer limit.")
    try:
        submission = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Remote registration response is not valid JSON.") from exc
    if submission.get("format") != SUBMISSION_FORMAT:
        raise ValueError("Remote registration response has an unsupported format.")
    if submission.get("consent_confirmed") is not True:
        raise ValueError("Explicit consent is required before remote biometric samples are accepted.")
    invitation_id = str(submission.get("invitation_id", ""))
    registry = _read_registry(registry_path)
    matches = [row for row in registry["invitations"] if row.get("invitation_id") == invitation_id]
    if len(matches) != 1:
        raise ValueError("Remote invitation is missing or ambiguous.")
    invite = matches[0]
    if invite.get("status") != "ACTIVE":
        raise ValueError("Remote invitation is revoked, spent, or already pending review.")
    if _utc_now(now) >= datetime.fromisoformat(invite["expires_at_utc"]):
        invite["status"] = "EXPIRED"
        _write_json_atomic(Path(registry_path) if registry_path is not None else REGISTRY_PATH, registry)
        raise ValueError("Remote invitation has expired; ask an Admin for a new one.")
    token = str(submission.get("token", ""))
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not token or not hmac.compare_digest(token_hash, invite.get("token_sha256", "")):
        raise ValueError("Remote invitation token is invalid.")
    if (submission.get("identity_id") != invite.get("identity_id")
            or submission.get("display_name") != invite.get("display_name")):
        raise ValueError("Remote submission identity does not match its single-purpose invitation.")
    if invite["identity_id"] in (registered_users or {}):
        raise ValueError("This identity has since been registered; duplicate creation is blocked.")
    consent_time = datetime.fromisoformat(str(submission.get("consent_timestamp_utc", "")))
    consent_time = _utc_now(consent_time)
    if consent_time < datetime.fromisoformat(invite["issued_at_utc"]) or consent_time > _utc_now(now) + timedelta(minutes=5):
        raise ValueError("Remote consent timestamp is outside the active invitation period.")
    face_bytes = _decode_sample(submission.get("face"), kind="face")
    voice_bytes = _decode_sample(submission.get("voice"), kind="voice")

    root = Path(quarantine_root) if quarantine_root is not None else DATA / "remote_registration_quarantine"
    root = root.resolve()
    submission_id = uuid4().hex[:16]
    destination = (root / submission_id).resolve()
    if not destination.is_relative_to(root) or destination.exists():
        raise ValueError("Remote registration quarantine path is invalid or already exists.")
    destination.mkdir(parents=True)
    try:
        (destination / "face.png").write_bytes(face_bytes)
        (destination / "voice.wav").write_bytes(voice_bytes)
        manifest = {
            "format": QUARANTINE_FORMAT,
            "submission_id": submission_id,
            "invitation_id": invitation_id,
            "identity_id": invite["identity_id"],
            "display_name": invite["display_name"],
            "role": invite["role"],
            "partition": invite["partition"],
            "consent_confirmed": True,
            "consent_scope": "training_and_evaluation",
            "consent_timestamp_utc": consent_time.isoformat(),
            "collector_id": f"remote-submitter:{invite['identity_id']}",
            "issued_by_admin": invite["issued_by_admin"],
            "submitted_at_utc": _utc_now(now).isoformat(),
            "retention_until_utc": (_utc_now(now) + timedelta(days=REMOTE_SAMPLE_RETENTION_DAYS)).isoformat(),
            "face_sha256": hashlib.sha256(face_bytes).hexdigest(),
            "voice_sha256": hashlib.sha256(voice_bytes).hexdigest(),
            "identity_review_status": "PENDING_REVIEW",
            "quality_review_status": "PENDING_HUMAN_REVIEW",
            "authenticated_session_created": False,
            "permissions_granted": False,
            "commands_authorized": False,
        }
        _write_json_atomic(destination / "submission.json", manifest)
    except Exception:
        for child in destination.iterdir():
            child.unlink()
        destination.rmdir()
        raise
    invite["status"] = "PENDING_REVIEW"
    invite["submission_id"] = submission_id
    invite["submitted_at_utc"] = manifest["submitted_at_utc"]
    _write_json_atomic(Path(registry_path) if registry_path is not None else REGISTRY_PATH, registry)
    return {**manifest, "quarantine_path": destination}


def load_pending_remote_submission(submission_id: str, *, quarantine_root=None) -> tuple[Path, dict]:
    if not isinstance(submission_id, str) or len(submission_id) != 16 or not all(c in "0123456789abcdef" for c in submission_id):
        raise ValueError("Provide the exact 16-character remote submission ID.")
    root = Path(quarantine_root) if quarantine_root is not None else DATA / "remote_registration_quarantine"
    root = root.resolve()
    folder = (root / submission_id).resolve()
    if not folder.is_relative_to(root):
        raise ValueError("Remote submission path is invalid.")
    try:
        metadata = json.loads((folder / "submission.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Remote submission is missing or unreadable.") from exc
    if metadata.get("format") != QUARANTINE_FORMAT or metadata.get("submission_id") != submission_id:
        raise ValueError("Remote submission metadata is invalid.")
    return folder, metadata


def pending_remote_registration_submissions(*, quarantine_root=None) -> list[dict]:
    """Return remote quarantine metadata only; callers must explicitly load media for review."""
    root = Path(quarantine_root) if quarantine_root is not None else DATA / "remote_registration_quarantine"
    root = root.resolve()
    if not root.is_dir():
        return []
    rows = []
    for manifest_path in sorted(root.glob("*/submission.json")):
        folder = manifest_path.parent.resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Remote submission path escaped its quarantine root.")
        try:
            row = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("A remote quarantine manifest is unreadable.") from exc
        if (row.get("format") != QUARANTINE_FORMAT
                or row.get("submission_id") != folder.name):
            raise ValueError("A remote quarantine manifest has an invalid format or ID.")
        rows.append(row)
    return rows


def purge_expired_remote_submission(submission_id: str, *, administrator_id: str,
                                    quarantine_root=None, tombstone_path=None,
                                    now=None) -> dict:
    """Explicitly delete an expired remote quarantine copy and retain a metadata tombstone."""
    if not str(administrator_id or "").strip():
        raise ValueError("Admin attribution is required to delete remote quarantine data.")
    folder, metadata = load_pending_remote_submission(submission_id, quarantine_root=quarantine_root)
    retention_until = datetime.fromisoformat(metadata["retention_until_utc"])
    if _utc_now(now) < _utc_now(retention_until):
        raise ValueError("Remote sample retention period has not ended.")
    allowed = {"face.png", "voice.wav", "submission.json"}
    children = list(folder.iterdir())
    if any(child.is_symlink() or not child.is_file() or child.name not in allowed for child in children):
        raise ValueError("Quarantine contains unexpected paths; manual inspection is required.")
    target = Path(tombstone_path) if tombstone_path is not None else DATA / "remote_registration_tombstones.json"
    existing = []
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Remote deletion tombstone ledger is unreadable.") from exc
        if not isinstance(existing, list):
            raise ValueError("Remote deletion tombstone ledger has an invalid format.")
    tombstone = {
        "submission_id": submission_id,
        "invitation_id": metadata.get("invitation_id"),
        "identity_id": metadata.get("identity_id"),
        "face_sha256": metadata.get("face_sha256"),
        "voice_sha256": metadata.get("voice_sha256"),
        "deleted_at_utc": _utc_now(now).isoformat(),
        "deleted_by_admin": str(administrator_id).strip(),
        "reason": "remote quarantine retention period elapsed",
        "biometric_bytes_deleted": True,
    }
    if any(row.get("submission_id") == submission_id for row in existing):
        raise ValueError("Remote submission has already been recorded as deleted.")
    existing.append(tombstone)
    _write_json_atomic(target, existing)
    for child in children:
        child.unlink()
    folder.rmdir()
    return tombstone


def mark_remote_invitation_redeemed(invitation_id: str, submission_id: str, *,
                                    administrator_id: str, registry_path=None,
                                    outcome: str = "REDEEMED", now=None) -> None:
    if outcome not in {"REDEEMED", "REJECTED"}:
        raise ValueError("Remote invitation outcome must be REDEEMED or REJECTED.")
    registry = _read_registry(registry_path)
    rows = [row for row in registry["invitations"] if row.get("invitation_id") == invitation_id]
    if len(rows) != 1 or rows[0].get("status") != "PENDING_REVIEW" or rows[0].get("submission_id") != submission_id:
        raise ValueError("Remote invitation/submission state does not match the reviewed response.")
    rows[0]["status"] = outcome
    rows[0]["redeemed_by_admin"] = str(administrator_id).strip()
    rows[0]["redeemed_at_utc"] = _utc_now(now).isoformat()
    _write_json_atomic(Path(registry_path) if registry_path is not None else REGISTRY_PATH, registry)
