"""Offline remote registration tests use synthetic biometric containers only."""
import base64
import json
import zipfile
from datetime import datetime, timezone
from io import BytesIO

import pytest

from biometric import remote_registration as remote


FACE = b"\x89PNG\r\n\x1a\nsynthetic-remote-face"
VOICE = b"RIFF\x00\x00\x00\x00WAVEsynthetic-remote-voice"
NOW = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)


def _issue(tmp_path, *, ttl_seconds=3600):
    return remote.issue_remote_registration_invitation(
        "person_c_01", "Person_C", role="Guest", partition="train",
        administrator_id="admin-01", registered_users={},
        ttl_seconds=ttl_seconds, registry_path=tmp_path / "invites.json", now=NOW,
    )


def _submission(invitation_bytes):
    with zipfile.ZipFile(BytesIO(invitation_bytes)) as archive:
        html = archive.read("index.html").decode("utf-8")
    marker = "const invite="
    start = html.index(marker) + len(marker)
    end = html.index(";\nconst consent", start)
    invite = json.loads(html[start:end])
    return {
        "format": remote.SUBMISSION_FORMAT,
        "invitation_id": invite["invitation_id"],
        "token": invite["token"],
        "identity_id": invite["identity_id"],
        "display_name": invite["display_name"],
        "consent_confirmed": True,
        "consent_timestamp_utc": NOW.isoformat(),
        "face": {"data_base64": base64.b64encode(FACE).decode("ascii")},
        "voice": {"data_base64": base64.b64encode(VOICE).decode("ascii")},
    }


def test_remote_invite_is_expiring_offline_and_collection_requires_consent(tmp_path):
    package, details = _issue(tmp_path)
    with zipfile.ZipFile(BytesIO(package)) as archive:
        assert set(archive.namelist()) == {"index.html", "README.txt"}
        html = archive.read("index.html").decode("utf-8")
    assert "capture=\"user\"" in html
    assert "capture=\"microphone\"" in html
    assert "https://" not in html
    assert details["partition"] == "train"


def test_remote_submission_is_quarantined_once_without_registering_or_authenticating(tmp_path):
    package, _details = _issue(tmp_path)
    payload = json.dumps(_submission(package)).encode("utf-8")
    result = remote.save_remote_registration_submission(
        payload, registry_path=tmp_path / "invites.json",
        quarantine_root=tmp_path / "quarantine", registered_users={}, now=NOW,
    )

    assert result["identity_review_status"] == "PENDING_REVIEW"
    assert result["quality_review_status"] == "PENDING_HUMAN_REVIEW"
    assert result["authenticated_session_created"] is False
    assert result["permissions_granted"] is False
    assert result["commands_authorized"] is False
    assert result["retention_until_utc"] == "2026-12-10T12:00:00+00:00"
    assert (result["quarantine_path"] / "face.png").read_bytes() == FACE
    assert (result["quarantine_path"] / "voice.wav").read_bytes() == VOICE
    registry = json.loads((tmp_path / "invites.json").read_text())
    assert registry["invitations"][0]["status"] == "PENDING_REVIEW"
    with pytest.raises(ValueError, match="already pending"):
        remote.save_remote_registration_submission(
            payload, registry_path=tmp_path / "invites.json",
            quarantine_root=tmp_path / "quarantine", registered_users={}, now=NOW,
        )


def test_remote_retention_requires_expiry_then_deletes_media_and_keeps_hash_tombstone(tmp_path):
    package, _details = _issue(tmp_path)
    result = remote.save_remote_registration_submission(
        json.dumps(_submission(package)).encode(),
        registry_path=tmp_path / "invites.json",
        quarantine_root=tmp_path / "quarantine", registered_users={}, now=NOW,
    )
    submission_id = result["submission_id"]
    assert remote.pending_remote_registration_submissions(
        quarantine_root=tmp_path / "quarantine"
    )[0]["submission_id"] == submission_id
    with pytest.raises(ValueError, match="retention period has not ended"):
        remote.purge_expired_remote_submission(
            submission_id, administrator_id="admin-01",
            quarantine_root=tmp_path / "quarantine",
            tombstone_path=tmp_path / "tombstones.json", now=NOW,
        )
    deleted = remote.purge_expired_remote_submission(
        submission_id, administrator_id="admin-01",
        quarantine_root=tmp_path / "quarantine",
        tombstone_path=tmp_path / "tombstones.json",
        now=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc),
    )
    assert deleted["biometric_bytes_deleted"] is True
    assert deleted["face_sha256"] == result["face_sha256"]
    assert not (result["quarantine_path"] / "face.png").exists()
    assert not (tmp_path / "quarantine" / submission_id).exists()
    assert json.loads((tmp_path / "tombstones.json").read_text())[0]["submission_id"] == submission_id


@pytest.mark.parametrize("mutate, message", [
    (lambda row: row.update(consent_confirmed=False), "consent"),
    (lambda row: row.update(token="wrong-token"), "token"),
    (lambda row: row["voice"].update(data_base64=base64.b64encode(b"not-wav").decode()), "WAV"),
])
def test_remote_submission_rejects_bad_consent_token_or_media(tmp_path, mutate, message):
    package, _details = _issue(tmp_path)
    row = _submission(package)
    mutate(row)
    with pytest.raises(ValueError, match=message):
        remote.save_remote_registration_submission(
            json.dumps(row).encode(), registry_path=tmp_path / "invites.json",
            quarantine_root=tmp_path / "quarantine", registered_users={}, now=NOW,
        )


def test_remote_invites_can_be_revoked_or_expire_before_submission(tmp_path):
    package, details = _issue(tmp_path)
    registry = tmp_path / "invites.json"
    remote.revoke_remote_registration_invitation(
        details["invitation_id"], administrator_id="admin-01", registry_path=registry, now=NOW,
    )
    with pytest.raises(ValueError, match="revoked"):
        remote.save_remote_registration_submission(
            json.dumps(_submission(package)).encode(), registry_path=registry,
            quarantine_root=tmp_path / "quarantine", registered_users={}, now=NOW,
        )

    expiring_package, expiring = _issue(tmp_path / "second", ttl_seconds=60)
    with pytest.raises(ValueError, match="expired"):
        remote.save_remote_registration_submission(
            json.dumps(_submission(expiring_package)).encode(),
            registry_path=tmp_path / "second" / "invites.json",
            quarantine_root=tmp_path / "second" / "quarantine", registered_users={},
            now=NOW.timestamp() + 61,
        )

