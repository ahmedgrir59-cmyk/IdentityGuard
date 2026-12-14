"""Local classroom demonstration must never manufacture biometric auth."""
import pytest
from pathlib import Path

from biometric import simple_demo


def test_demo_disabled_cannot_register_save_or_train(monkeypatch):
    monkeypatch.delenv(simple_demo.DEMO_ENV, raising=False)
    with pytest.raises(PermissionError, match="disabled"):
        simple_demo.register_demo_identity("person_c_04", "Person_C", consent=True)
    with pytest.raises(PermissionError, match="disabled"):
        simple_demo.save_demo_pair("person_a_01", b"face", b"voice", consent=True)
    with pytest.raises(PermissionError, match="disabled"):
        simple_demo.train_demo_candidate()


def test_registration_must_have_consent_and_never_creates_admin(monkeypatch):
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    saved = {}
    monkeypatch.setattr(simple_demo, "list_users", lambda: {"person_a_01": {"role": "Admin"}, **saved})
    def fake_save(identifier, name, role):
        saved[identifier] = {"name": name, "role": role}
    monkeypatch.setattr(simple_demo, "save_user", fake_save)
    with pytest.raises(ValueError, match="consent"):
        simple_demo.register_demo_identity("person_c_04", "Person_C", consent=False)
    assert not saved
    assert simple_demo.register_demo_identity("person_c_04", "Person_C", consent=True) == "person_c_04"
    assert saved["person_c_04"]["role"] == "Guest"
    with pytest.raises(ValueError, match="already exists"):
        simple_demo.register_demo_identity("person_c_04", "Different", consent=True)


def test_demo_capture_is_consent_based_but_does_not_need_existing_verification(monkeypatch):
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(simple_demo, "list_users", lambda: {"person_a_01": {"role": "Admin"}})
    recorded = {}
    def fake_session(identity, face, voice, *, metadata):
        recorded.update(identity=identity, face=face, voice=voice, metadata=metadata)
        return "session123"
    monkeypatch.setattr(simple_demo, "add_session", fake_session)
    with pytest.raises(ValueError, match="consent"):
        simple_demo.save_demo_pair("person_a_01", b"face", b"voice", consent=False)
    with pytest.raises(ValueError, match="Register"):
        simple_demo.save_demo_pair("unknown_01", b"face", b"voice", consent=True)
    assert simple_demo.save_demo_pair("person_a_01", b"face", b"voice", consent=True) == "session123"
    assert recorded["metadata"]["consent_confirmed"] is True
    assert recorded["metadata"]["face_voice_verification"] == "NOT_PERFORMED_DEMO_COLLECTION"
    assert "authorization" not in recorded["metadata"]


def test_training_creates_candidate_without_activation(monkeypatch, tmp_path):
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    # Isolate this no-prior-candidate test from real persisted holdout manifests.
    # Existing-holdout behavior is exercised separately by dedicated tests below.
    monkeypatch.setattr(simple_demo, "ARTIFACTS", tmp_path / "artifacts")
    trained = {}
    target = tmp_path / "candidate_new"
    monkeypatch.setattr(simple_demo, "new_team_candidate_dir", lambda: target)
    def fake_train(*, artifact_dir):
        trained["target"] = artifact_dir
        return {"bundle": "staged"}, {"evaluation_status": "INSUFFICIENT_EVALUATION"}
    monkeypatch.setattr(simple_demo, "train_all", fake_train)
    path, report = simple_demo.train_demo_candidate()
    assert path == target
    assert trained["target"] == target
    assert report["evaluation_status"] == "INSUFFICIENT_EVALUATION"


def test_failed_new_person_save_rolls_back_only_empty_guest(monkeypatch, tmp_path):
    from biometric import store
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(simple_demo, "DATA", tmp_path / "data")
    monkeypatch.setattr(simple_demo, "ARTIFACTS", tmp_path / "artifacts")
    store.init_storage()
    store.save_user("person_a_01", "Person_A", "Admin")
    monkeypatch.setattr(simple_demo, "save_demo_pair", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("duplicate sample")))
    with pytest.raises(ValueError, match="duplicate sample"):
        simple_demo.register_and_save_demo_pair("person_c_04", "Person_C", b"face", b"voice", consent=True)
    assert store.list_users() == {"person_a_01": {"name": "Person_A", "role": "Admin"}}


def test_new_person_registers_and_saves_in_one_action(monkeypatch, tmp_path):
    from biometric import store
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(simple_demo, "DATA", tmp_path / "data")
    store.init_storage()
    monkeypatch.setattr(simple_demo, "save_demo_pair", lambda identity, face, voice, *, consent: "sample_01")
    identity, sample = simple_demo.register_and_save_demo_pair(
        "person_c_04", "Person_C", b"face", b"voice", consent=True,
    )
    assert (identity, sample) == ("person_c_04", "sample_01")
    assert store.list_users()["person_c_04"] == {"name": "Person_C", "role": "Guest"}


def test_failed_save_never_deletes_new_guest_with_existing_files(monkeypatch, tmp_path):
    from biometric import store
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(simple_demo, "DATA", tmp_path / "data")
    store.init_storage()
    def partial_write(*args, **kwargs):
        dest = store.DATA / "sessions" / "person_c_04" / "partial"
        dest.mkdir(parents=True)
        (dest / "face.png").write_bytes(b"do not remove")
        raise OSError("disk error")
    monkeypatch.setattr(simple_demo, "save_demo_pair", partial_write)
    with pytest.raises(RuntimeError, match="preserved for manual review"):
        simple_demo.register_and_save_demo_pair("person_c_04", "Person_C", b"face", b"voice", consent=True)
    assert "person_c_04" in store.list_users()
    assert (store.DATA / "sessions" / "person_c_04" / "partial" / "face.png").read_bytes() == b"do not remove"


def test_demo_holdout_never_moves_prior_test_sample_into_fit(monkeypatch, tmp_path):
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(simple_demo, "ARTIFACTS", tmp_path / "artifacts")
    state = {"records": [
        {"person": person, "id": f"{person}_{index}"}
        for person in ("person_a", "person_e", "person_d") for index in range(8)
    ]}
    monkeypatch.setattr(simple_demo, "sessions", lambda: state["records"])
    first = tmp_path / "c1"
    second = tmp_path / "c2"
    next_candidate = iter((first, second))
    monkeypatch.setattr(simple_demo, "new_team_candidate_dir", lambda: next(next_candidate))
    captures = []
    def fake_train(*, artifact_dir, test_session_ids=None):
        captures.append(test_session_ids)
        tests = test_session_ids or ["person_a_0", "person_e_0", "person_d_0"]
        return {}, {"partition_session_ids": {"test": list(tests)}}
    monkeypatch.setattr(simple_demo, "train_all", fake_train)
    simple_demo.train_demo_candidate()
    assert captures[0] is None
    previous = {"person_a_0", "person_e_0", "person_d_0"}
    state["records"] += [{"person": "person_c", "id": f"person_c_{i}"} for i in range(8)]
    _, report = simple_demo.train_demo_candidate()
    assert previous.issubset(set(captures[1]))
    assert len(set(captures[1])) == len(captures[1])
    assert len([sid for sid in captures[1] if sid.startswith("person_c_")]) == 2
    assert previous.issubset(set(report["partition_session_ids"]["test"]))
    registry = (tmp_path / "artifacts" / "simple_demo_frozen_holdout.json")
    assert registry.exists()


def test_missing_frozen_holdout_refuses_training_instead_of_leaking(monkeypatch, tmp_path):
    import json
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(simple_demo, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(simple_demo, "sessions", lambda: [
        {"person": person, "id": f"{person}_{index}"}
        for person in ("person_a", "person_e", "person_d") for index in range(8)
    ])
    path = tmp_path / "artifacts" / "simple_demo_frozen_holdout.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format":"identityguard-demo-frozen-test-v1", "test_session_ids":["no_such_session"]}))
    def should_not_train(**kwargs):
        raise AssertionError("must fail before training")
    monkeypatch.setattr(simple_demo, "train_all", should_not_train)
    with pytest.raises(ValueError, match="missing/duplicated"):
        simple_demo.train_demo_candidate()


def test_demo_bootstraps_previous_staged_test_ids_without_repartition(monkeypatch, tmp_path):
    import json
    root = tmp_path / "artifacts"
    previous = root / "team_candidates" / "candidate_20261110T170445875123Z"
    previous.mkdir(parents=True)
    original = ["person_a_0", "person_e_0", "person_d_0"]
    (previous / "metrics.json").write_text(json.dumps({
        "partition_session_ids": {"train": [], "validation": [], "test": original},
    }), encoding="utf-8")
    monkeypatch.setattr(simple_demo, "ARTIFACTS", root)
    monkeypatch.setattr(simple_demo, "sessions", lambda: [
        {"person": person, "id": f"{person}_{index}"}
        for person in ("person_a", "person_e", "person_d", "person_c") for index in range(8)
    ])
    selected = simple_demo._extended_frozen_holdout(simple_demo._prior_demo_holdout())
    assert set(original).issubset(selected)
    assert len([sid for sid in selected if sid.startswith("person_c_")]) == 2


def test_new_registration_without_consent_does_not_write_anything(monkeypatch, tmp_path):
    from biometric import store
    monkeypatch.setenv(simple_demo.DEMO_ENV, "1")
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(simple_demo, "DATA", tmp_path / "data")
    store.init_storage()
    with pytest.raises(ValueError, match="consent"):
        simple_demo.register_and_save_demo_pair("person_c_04", "Person_C", b"face", b"voice", consent=False)
    assert store.list_users() == {}
