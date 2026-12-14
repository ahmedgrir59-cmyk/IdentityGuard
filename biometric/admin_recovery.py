"""One-time, out-of-band Admin recovery; tokens are separate from biometric sessions."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import threading
import time
from uuid import uuid4

from .store import DATA


RECOVERY_FORMAT = "identityguard-admin-recovery-v1"
RECOVERY_PATH = DATA / "admin_recovery_credentials.json"
PBKDF2_ITERATIONS = 310_000
MAX_RECOVERY_TTL_SECONDS = 24 * 60 * 60
MAX_SESSION_TTL_SECONDS = 15 * 60
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 300


def _utc(timestamp: float) -> datetime:
    return datetime.fromtimestamp(float(timestamp), timezone.utc)


def _derive(code: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", code.encode("utf-8"), salt, PBKDF2_ITERATIONS)


class AdminRecoveryAuthenticator:
    """Provisioned out of band; authenticates management actions only, never users."""

    def __init__(self, *, credential_path: str | Path | None = None,
                 clock=time.time, session_ttl_seconds: int = MAX_SESSION_TTL_SECONDS):
        self.credential_path = Path(credential_path) if credential_path else RECOVERY_PATH
        self.clock = clock
        self.session_ttl_seconds = int(session_ttl_seconds)
        if not 1 <= self.session_ttl_seconds <= MAX_SESSION_TTL_SECONDS:
            raise ValueError("Admin recovery sessions may last at most 15 minutes.")
        self._lock = threading.RLock()
        self._sessions: dict[str, dict] = {}

    def _read(self) -> dict:
        if not self.credential_path.is_file():
            return {"format": RECOVERY_FORMAT, "credentials": {}}
        try:
            payload = json.loads(self.credential_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Admin recovery credential store is unreadable; recovery is blocked.") from exc
        if (not isinstance(payload, dict) or payload.get("format") != RECOVERY_FORMAT
                or not isinstance(payload.get("credentials"), dict)):
            raise ValueError("Admin recovery credential store has an unsupported format; recovery is blocked.")
        return payload

    def _write(self, payload: dict) -> None:
        self.credential_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.credential_path.with_name(
            f".{self.credential_path.name}.{uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(self.credential_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def provision(self, admin_identity: str, *, registered_users: dict,
                  ttl_seconds: int = MAX_RECOVERY_TTL_SECONDS,
                  replace_existing: bool = False) -> str:
        """Create a one-use code; caller must run this from a trusted local operator console."""
        identity = str(admin_identity or "").strip()
        if registered_users.get(identity, {}).get("role") != "Admin":
            raise ValueError("Recovery credentials can be provisioned only for a registered Admin.")
        ttl_seconds = int(ttl_seconds)
        if not 60 <= ttl_seconds <= MAX_RECOVERY_TTL_SECONDS:
            raise ValueError("Recovery code expiry must be between one minute and 24 hours.")
        with self._lock:
            payload = self._read()
            credentials = payload["credentials"]
            if identity in credentials and replace_existing is not True:
                raise ValueError(
                    "A recovery credential already exists for this Admin; it cannot be overwritten from the app."
                )
            code = "IGR-" + secrets.token_urlsafe(32)
            salt = secrets.token_bytes(16)
            now = float(self.clock())
            credentials[identity] = {
                "salt_b64": base64.b64encode(salt).decode("ascii"),
                "code_hash": _derive(code, salt).hex(),
                "iterations": PBKDF2_ITERATIONS,
                "created_at_utc": _utc(now).isoformat(),
                "expires_at_utc": _utc(now + ttl_seconds).isoformat(),
                "consumed_at_utc": None,
                "failed_attempts": 0,
                "locked_until": 0.0,
            }
            self._write(payload)
            return code

    def authenticate(self, admin_identity: str, code: str, *,
                     registered_users: dict) -> str | None:
        """Consume a valid provisioned code and return a short-lived management token."""
        identity = str(admin_identity or "").strip()
        if registered_users.get(identity, {}).get("role") != "Admin":
            return None
        with self._lock:
            payload = self._read()
            credential = payload["credentials"].get(identity)
            if not isinstance(credential, dict):
                return None
            now = float(self.clock())
            expiry = datetime.fromisoformat(credential["expires_at_utc"]).timestamp()
            if (credential.get("consumed_at_utc") or now >= expiry
                    or now < float(credential.get("locked_until", 0.0))):
                return None
            try:
                salt = base64.b64decode(credential["salt_b64"], validate=True)
                expected = bytes.fromhex(credential["code_hash"])
            except (KeyError, ValueError) as exc:
                raise ValueError("Admin recovery credential record is malformed; recovery is blocked.") from exc
            supplied = _derive(str(code or ""), salt)
            if not hmac.compare_digest(supplied, expected):
                credential["failed_attempts"] = int(credential.get("failed_attempts", 0)) + 1
                if credential["failed_attempts"] >= MAX_FAILED_ATTEMPTS:
                    credential["locked_until"] = now + LOCKOUT_SECONDS
                    credential["failed_attempts"] = 0
                self._write(payload)
                return None
            credential["consumed_at_utc"] = _utc(now).isoformat()
            self._write(payload)
            token = secrets.token_urlsafe(32)
            self._sessions[token] = {
                "person": identity,
                "mode": "Admin Recovery",
                "session_ref": uuid4().hex[:12],
                "expires_at": now + self.session_ttl_seconds,
                "management_only": True,
                "session_issued": False,
                "permissions_granted": False,
            }
            return token

    def get_valid(self, token: str | None, *, registered_users: dict) -> dict | None:
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None
            if (float(self.clock()) >= session["expires_at"]
                    or registered_users.get(session["person"], {}).get("role") != "Admin"):
                self._sessions.pop(token, None)
                return None
            return dict(session)

    def revoke(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)
