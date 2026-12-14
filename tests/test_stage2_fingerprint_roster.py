"""New users receive unique academic simulation subjects even before initial setup."""
import pytest

from biometric.fingerprint_simulation import (
    FingerprintSimulationError, initial_mapping_for_registered_users,
)


def test_initial_fingerprint_mapping_keeps_three_and_assigns_fourth_fifth_sixth():
    users = {identity: {} for identity in (
        "person_a_01", "person_d_02", "person_e_01", "person_04", "person_05", "person_06",
    )}
    test_subjects = {str(i) for i in range(1, 30)}
    mapping = initial_mapping_for_registered_users(users, test_subjects)
    assert mapping["person_a_01"] == "3"
    assert mapping["person_e_01"] == "7"
    assert mapping["person_d_02"] == "11"
    assert mapping["person_04"] == "1"
    assert mapping["person_05"] == "2"
    assert mapping["person_06"] == "4"
    assert len(mapping) == 6
    assert len(set(mapping.values())) == 6
    assert mapping == initial_mapping_for_registered_users(dict(reversed(list(users.items()))), test_subjects)


def test_initial_fingerprint_mapping_does_not_remap_existing_missing_subject():
    with pytest.raises(FingerprintSimulationError, match="original simulated subjects"):
        initial_mapping_for_registered_users({"person_a_01": {}}, {"2", "7", "11"})


def test_initial_fingerprint_mapping_fails_closed_when_no_subjects_left():
    users = {identity: {} for identity in ("person_a_01", "person_e_01", "person_d_02", "new_1")}
    with pytest.raises(FingerprintSimulationError, match="Not enough unused"):
        initial_mapping_for_registered_users(users, {"3", "7", "11"})
