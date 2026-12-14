"""Regressions for a separate, unverified, local command-demo pipeline."""
from __future__ import annotations

from io import BytesIO
import json
import numpy as np
import pytest
import soundfile as sf

from biometric import simple_command_demo as demo
from biometric.commands import authorize_command
from biometric.store import ISOLATED_COMMAND_WORDS


@pytest.fixture
def setup_demo(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITYGUARD_LOCAL_DEMO", "1")
    monkeypatch.setattr(demo, "DEMO_DATA", tmp_path / "demo_data")
    monkeypatch.setattr(demo, "DEMO_ARTIFACTS", tmp_path / "demo_artifacts")
    monkeypatch.setattr(demo, "DEMO_BACKUPS", tmp_path / "backups")
    users = {"person_a_01": {"role": "Admin"}, "person_d_02": {"role": "Guest"}}
    monkeypatch.setattr(demo, "list_users", lambda: users)
    # Fully deterministic features, without teaching the tested model from real voices.
    # WAV validators still run on the sample bytes.
    def fake_features(source):
        if isinstance(source, (bytes, bytearray)):
            return np.ones(30, dtype=np.float32)
        command = source.parent.parent.name
        mapping = {"OPEN_DASHBOARD": 1., "VIEW_REPORT": 5., "LOCK_SESSION": 9.}
        result = np.full(30, mapping[command], dtype=np.float32)
        result[-1] = int(source.stem[:2], 16) / 255.0
        return result
    monkeypatch.setattr(demo, "voice_features", fake_features)
    return users


def wav(seed):
    sr = 16000
    time = np.arange(9600, dtype=np.float64) / sr
    samples = .2 * np.sin(2 * np.pi * (180 + seed * 13) * time)
    buff = BytesIO()
    sf.write(buff, samples, sr, format="WAV", subtype="PCM_16")
    return buff.getvalue()


def fill_identity(person):
    for round_number in range(5):
        for command_number, command in enumerate(ISOLATED_COMMAND_WORDS):
            demo.save_demo_command_sample(
                person, command, wav(round_number * 3 + command_number + 1 + (100 if person != "person_a_01" else 0)),
                consent_confirmed=True, recording_round=f"session-{round_number}")


def test_demo_mode_flag_prevents_upload_and_training_without_explicit_opt_in(monkeypatch, setup_demo):
    monkeypatch.delenv("IDENTITYGUARD_LOCAL_DEMO")
    with pytest.raises(PermissionError):
        demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(1),
                                      consent_confirmed=True, recording_round="one")
    with pytest.raises(PermissionError):
        demo.train_demo_command_models()
    with pytest.raises(PermissionError):
        demo.preview_demo_command("person_a_01", wav(1))


def test_save_requires_consent_known_identity_valid_word_and_round(setup_demo):
    with pytest.raises(ValueError, match="consent"):
        demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(1),
                                      consent_confirmed=False, recording_round="s1")
    with pytest.raises(ValueError, match="existing registered"):
        demo.save_demo_command_sample("fake_person", "OPEN_DASHBOARD", wav(1),
                                      consent_confirmed=True, recording_round="s1")
    with pytest.raises(ValueError, match="known command"):
        demo.save_demo_command_sample("person_a_01", "SHELL_COMMAND", wav(1),
                                      consent_confirmed=True, recording_round="s1")
    with pytest.raises(ValueError, match="valid recording round"):
        demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(1),
                                      consent_confirmed=True, recording_round="")
    saved = demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(1),
                                          consent_confirmed=True, recording_round="s1")
    assert saved["command"] == "OPEN_DASHBOARD"
    records = demo.demo_command_records()
    assert len(records["person_a_01"]) == 1
    _, path, metadata = records["person_a_01"][0]
    assert metadata["speaker_verified"] is False
    assert path.is_relative_to(demo.DEMO_DATA)
    with pytest.raises(ValueError, match="Identical audio"):
        demo.save_demo_command_sample("person_a_01", "VIEW_REPORT", wav(1),
                                      consent_confirmed=True, recording_round="s1")
    with pytest.raises(ValueError, match="already saved"):
        demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(2),
                                      consent_confirmed=True, recording_round="s1")


def test_tampered_or_unconsented_files_never_count(setup_demo):
    demo.save_demo_command_sample("person_a_01", "VIEW_REPORT", wav(2),
                                  consent_confirmed=True, recording_round="r1")
    _, path, _ = demo.demo_command_records()["person_a_01"][0]
    path.write_bytes(path.read_bytes() + b"modified")
    assert not demo.demo_command_records()["person_a_01"]


def test_ready_and_train_only_existing_available_person(setup_demo):
    fill_identity("person_a_01")
    ready = demo.demo_command_readiness()
    assert ready["ready"] == ["person_a_01"]
    assert set(ready["missing"]) == {"person_d_02"}
    report = demo.train_demo_command_models()
    assert report["identities_trained"] == ["person_a_01"]
    assert len(report["per_identity"]["person_a_01"]["results"]) == 4
    assert {entry["model"] for entry in report["per_identity"]["person_a_01"]["results"]} == {"SVM", "Random Forest"}
    assert {entry["feature_kind"] for entry in report["per_identity"]["person_a_01"]["results"]} == {"voice_summary_v1", "isolated_temporal_mfcc_v1"}
    assert sum(report["per_identity"]["person_a_01"]["round_counts"].values()) == 5
    bundle = demo.load_demo_command_model()
    assert bundle["type"] == "unverified_command_demo_only"
    assert list(bundle["identities"]) == ["person_a_01"]
    result = demo.preview_demo_command("person_a_01", wav(16), bundle=bundle)
    assert result["speaker_verified"] is False
    assert result["actual_authorization"] is False
    assert result["executed"] is False
    assert result["command"] in ISOLATED_COMMAND_WORDS
    with pytest.raises(ValueError, match="does not have"):
        demo.preview_demo_command("person_d_02", wav(16), bundle=bundle)


def test_more_registered_person_can_be_trained_later_without_privileged_actions(setup_demo):
    fill_identity("person_a_01")
    demo.train_demo_command_models()
    fill_identity("person_d_02")
    report = demo.train_demo_command_models()
    assert set(report["identities_trained"]) == {"person_a_01", "person_d_02"}
    assert len(demo.demo_command_runs()) == 2
    # The protected authorization rule must not change, even if a demo model exists.
    assert authorize_command("OPEN_DASHBOARD", "Admin", identity_verified=False)["accepted"] is False
    assert authorize_command("VIEW_REPORT", "Guest", identity_verified=False)["accepted"] is False


def test_one_word_at_a_time_auto_advances_and_is_ready(setup_demo):
    """Record dashboard x5, report x5, lock x5, no manual next-round button."""
    labels = list(ISOLATED_COMMAND_WORDS)
    for command_number, command in enumerate(labels):
        for take in range(5):
            rid, number = demo.next_demo_recording_round("person_a_01", command)
            assert number == take + 1
            result = demo.save_demo_command_sample(
                "person_a_01", command, wav(10 * command_number + take + 1),
                consent_confirmed=True, recording_round=rid,
            )
            assert result["round"] == rid
    rows = demo.demo_command_records()["person_a_01"]
    groups = {meta["recording_round"] for _, _, meta in rows}
    assert len(groups) == 5
    assert {command: len([row for row in rows if row[0] == command]) for command in labels} == {
        command: 5 for command in labels
    }
    assert demo.demo_command_readiness()["ready"] == ["person_a_01"]


def test_automatic_round_reuses_previous_partially_filled_round(setup_demo):
    """Existing recordings from the original UI are kept and built upon."""
    labels = list(ISOLATED_COMMAND_WORDS)
    for index, command in enumerate(labels):
        demo.save_demo_command_sample(
            "person_a_01", command, wav(index + 1),
            consent_confirmed=True, recording_round="old-manual-round-id",
        )
    dashboard = labels[0]
    first_next, number = demo.next_demo_recording_round("person_a_01", dashboard)
    assert number == 2
    assert first_next != "old-manual-round-id"
    # The next new round ID is stable over unrelated UI reruns.
    assert demo.next_demo_recording_round("person_a_01", dashboard) == (first_next, 2)
    demo.save_demo_command_sample(
        "person_a_01", dashboard, wav(10),
        consent_confirmed=True, recording_round=first_next,
    )
    # The other words will be attached to that same new recording round.
    assert demo.next_demo_recording_round("person_a_01", labels[1]) == (first_next, 2)
    next_dashboard, number = demo.next_demo_recording_round("person_a_01", dashboard)
    assert number == 3
    assert next_dashboard not in (first_next, "old-manual-round-id")


def test_reset_requires_demo_mode_and_explicit_confirmation(monkeypatch, setup_demo):
    with pytest.raises(ValueError, match="Confirm"):
        demo.reset_demo_command_training()
    monkeypatch.delenv("IDENTITYGUARD_LOCAL_DEMO")
    with pytest.raises(PermissionError):
        demo.reset_demo_command_training(confirmed=True)


def test_reset_archives_only_demo_samples_and_demo_models(setup_demo, tmp_path):
    fill_identity("person_a_01")
    demo.train_demo_command_models()
    assert len(demo.demo_command_records()["person_a_01"]) == 15
    assert demo.load_demo_command_model() is not None
    # Create protected data in parallel; resetting the classroom demo cannot touch it.
    protected_samples = tmp_path / "data" / "commands_isolated" / "one.wav"
    protected_samples.parent.mkdir(parents=True)
    protected_samples.write_bytes(b"keep these protected samples")
    protected_models = tmp_path / "artifacts" / "models.joblib"
    protected_models.parent.mkdir(parents=True)
    protected_models.write_bytes(b"keep biometric model")
    other_sample = tmp_path / "data" / "sessions" / "face.jpg"
    other_sample.parent.mkdir(parents=True)
    other_sample.write_bytes(b"keep face data")
    result = demo.reset_demo_command_training(confirmed=True)
    assert result["reset"] is True
    assert result["archived"] is True
    assert result["recordings"] == 15
    assert result["model_runs"] == 1
    assert all(not records for records in demo.demo_command_records().values())
    assert demo.load_demo_command_model() is None
    backup = demo.DEMO_BACKUPS / __import__("pathlib").Path(result["backup_dir"]).name
    assert (backup / "commands_demo").is_dir()
    assert (backup / "simple_command_demo_runs").is_dir()
    assert len(list((backup / "commands_demo").rglob("*.wav"))) == 15
    assert protected_samples.read_bytes() == b"keep these protected samples"
    assert protected_models.read_bytes() == b"keep biometric model"
    assert other_sample.read_bytes() == b"keep face data"
    # The same identity can start new training from scratch after reset.
    demo.save_demo_command_sample("person_a_01", "OPEN_DASHBOARD", wav(33),
                                  consent_confirmed=True, recording_round="fresh-1")
    assert len(demo.demo_command_records()["person_a_01"]) == 1


def test_reset_empty_demo_is_safe(setup_demo):
    result = demo.reset_demo_command_training(confirmed=True)
    assert result["reset"] is True
    assert result["archived"] is False
    assert result["recordings"] == 0
    assert result["model_runs"] == 0


def test_reset_rolls_back_if_model_archive_move_fails(monkeypatch, setup_demo, tmp_path):
    fill_identity("person_a_01")
    demo.train_demo_command_models()
    real_move = demo.shutil.move
    def fail_second_move(src, dst):
        if src == str(demo.DEMO_ARTIFACTS):
            raise OSError("simulated archive failure")
        return real_move(src, dst)
    monkeypatch.setattr(demo.shutil, "move", fail_second_move)
    with pytest.raises(OSError, match="simulated"):
        demo.reset_demo_command_training(confirmed=True)
    assert len(demo.demo_command_records()["person_a_01"]) == 15
    assert demo.load_demo_command_model() is not None
