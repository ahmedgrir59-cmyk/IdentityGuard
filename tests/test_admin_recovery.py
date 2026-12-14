"""Independent Admin recovery tests use temporary credential storage."""
from datetime import datetime, timezone

import pytest

from biometric.admin_recovery import AdminRecoveryAuthenticator


NOW = datetime(2026, 11, 10, 13, 0, tzinfo=timezone.utc)
ADMINS = {"person_a_01": {"name": "Person_A", "role": "Admin"}}


def test_recovery_credential_is_single_use_and_creates_management_only_session(tmp_path):
    auth = AdminRecoveryAuthenticator(
        credential_path=tmp_path / "admin_recovery.json",
        clock=lambda: NOW.timestamp(), session_ttl_seconds=300,
    )
    code = auth.provision("person_a_01", registered_users=ADMINS)
    raw_file = (tmp_path / "admin_recovery.json").read_text(encoding="utf-8")
    assert code not in raw_file

    token = auth.authenticate("person_a_01", code, registered_users=ADMINS)
    session = auth.get_valid(token, registered_users=ADMINS)
    assert session["person"] == "person_a_01"
    assert session["mode"] == "Admin Recovery"
    assert session["management_only"] is True
    assert auth.authenticate("person_a_01", code, registered_users=ADMINS) is None
    assert auth.get_valid(token, registered_users={"person_a_01": {"role": "Guest"}}) is None


def test_recovery_provisioning_and_login_fail_closed(tmp_path):
    auth = AdminRecoveryAuthenticator(credential_path=tmp_path / "admin_recovery.json")
    with pytest.raises(ValueError, match="registered Admin"):
        auth.provision("guest_01", registered_users={"guest_01": {"role": "Guest"}})
    assert auth.authenticate("person_a_01", "wrong", registered_users=ADMINS) is None
    code = auth.provision("person_a_01", registered_users=ADMINS)
    assert auth.authenticate("person_a_01", "wrong", registered_users=ADMINS) is None
    assert auth.authenticate("person_a_01", code, registered_users=ADMINS)


def test_recovery_credential_expires_and_cannot_be_reprovisioned_over(tmp_path):
    clock = [NOW.timestamp()]
    auth = AdminRecoveryAuthenticator(
        credential_path=tmp_path / "admin_recovery.json", clock=lambda: clock[0],
    )
    code = auth.provision("person_a_01", registered_users=ADMINS, ttl_seconds=60)
    with pytest.raises(ValueError, match="already exists"):
        auth.provision("person_a_01", registered_users=ADMINS)
    clock[0] += 61
    assert auth.authenticate("person_a_01", code, registered_users=ADMINS) is None


def test_failed_codes_lock_recovery_and_explicit_local_rotation_invalidates_old_code(tmp_path):
    clock = [NOW.timestamp()]
    auth = AdminRecoveryAuthenticator(
        credential_path=tmp_path / "admin_recovery.json", clock=lambda: clock[0],
    )
    first_code = auth.provision("person_a_01", registered_users=ADMINS)
    for _ in range(5):
        assert auth.authenticate("person_a_01", "wrong", registered_users=ADMINS) is None
    assert auth.authenticate("person_a_01", first_code, registered_users=ADMINS) is None
    clock[0] += 301
    second_code = auth.provision(
        "person_a_01", registered_users=ADMINS, replace_existing=True,
    )
    assert auth.authenticate("person_a_01", first_code, registered_users=ADMINS) is None
    assert auth.authenticate("person_a_01", second_code, registered_users=ADMINS) is not None
