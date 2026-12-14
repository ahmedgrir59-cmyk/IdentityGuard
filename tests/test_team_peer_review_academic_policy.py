from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from biometric import exploratory_evaluation as exploratory
from biometric import trainer


IDENTITIES = ("person_a_01", "person_b_04", "person_c_03")
SESSION_IDS = {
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
ALL_SESSION_IDS = tuple(sid for identity in IDENTITIES for sid in SESSION_IDS[identity])
PEERS = {
    "person_a_01": ["person_a_01", "person_b_04", "person_c_03"],
    "person_b_04": ["person_b_04", "person_a_01"],
    "person_c_03": ["person_c_03", "person_a_01"],
}
LISTENING = {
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


class _SyntheticClassifier:
    def fit(self, vectors, labels):
        self.classes_ = np.asarray(sorted(set(map(str, labels))))
        self.centers_ = np.stack([
            vectors[np.asarray(labels) == identity].mean(axis=0)
            for identity in self.classes_
        ])
        return self

    def predict_proba(self, vectors):
        distances = np.stack([
            np.linalg.norm(vectors - center, axis=1) for center in self.centers_
        ], axis=1)
        scores = np.exp(-distances)
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, vectors):
        distances = np.stack([
            np.linalg.norm(vectors - center, axis=1) for center in self.centers_
        ], axis=1)
        return self.classes_[np.argmin(distances, axis=1)]


def _academic_fixture(monkeypatch):
    records = []
    rows = []
    event_ids = {}
    features = {}
    for class_index, identity in enumerate(IDENTITIES):
        for sample_index, session_id in enumerate(SESSION_IDS[identity]):
            day = "2026-11-10" if identity == "person_a_01" and session_id in {
                "ee8431c96479", "a181e7988bdc",
            } else "2026-11-11"
            event_id = f"owner-reported-{identity}-{day}"
            event_ids[session_id] = event_id
            face_hash = hashlib.sha256(f"synthetic-face-{session_id}".encode()).hexdigest()
            voice_hash = hashlib.sha256(f"synthetic-voice-{session_id}".encode()).hexdigest()
            records.append({
                "id": session_id, "person": identity, "stored_person": identity,
                "label_override_applied": False, "consent_confirmed": True,
                "consent_scope": None, "consent_evidence_reference": None,
                "face": f"synthetic-face:{session_id}",
                "voice": f"synthetic-voice:{session_id}",
                "fingerprint": None, "fingerprint_label": None,
            })
            rows.append({
                "session_id": session_id, "identity_id": identity,
                "face_session_id": session_id, "voice_session_id": session_id,
                "face_sha256": face_hash, "voice_sha256": voice_hash,
                "consent": {
                    "confirmed": True, "scope": "training_and_evaluation",
                    "evidence_reference": "owner statement in Phase 3.7 request",
                    "verification_status": "OWNER_ATTESTED_NOT_INDEPENDENTLY_VERIFIED",
                    "reviewer_id": "PENDING_INDEPENDENT_REVIEWER",
                    "independent_evidence_verified": False,
                    "independent_evidence_reference": "PENDING",
                },
                "collection": {
                    "owner_present_confirmed": True,
                    "collector_id": identity,
                    "attestation_status": "OWNER_ATTESTED_NOT_INDEPENDENTLY_VERIFIED",
                },
                "identity_review": {
                    "decision": "OWNER_REPORTED_PRIOR_TEAM_PEER_REVIEW",
                    "status": "OWNER_REPORTED_PRIOR_TEAM_REVIEW",
                    "reviewer_identity_ids": PEERS[identity],
                    "independently_verified": False,
                    "evidence_reference": "owner statement in Phase 3.7 request",
                },
                "quality_review": {
                    "decision": "OWNER_CURRENT_ACCEPTANCE",
                    "status": "OWNER_ATTESTED_CURRENT_ACCEPTANCE",
                    "reviewer_id": "PENDING_INDIVIDUAL_REVIEWER",
                    "independently_verified": False,
                    "notes": "Owner accepts the exact scoped set; not a per-session playback decision.",
                    "audio_listening_status": LISTENING.get(
                        session_id, "NO_INDIVIDUAL_PLAYBACK_DECISION_ON_RECORD",
                    ),
                },
                "recording_event": {
                    "event_id": event_id, "review_status": "OWNER_REPORTED",
                    "owner_reviewed": True, "provenance_kind": "owner_reported",
                    "independently_verified": False,
                    "provenance_reference": "owner-reported sitting dates mapped in Phase 3.6 draft",
                },
            })
            face = np.zeros(20, dtype=np.float32)
            voice = np.zeros(8, dtype=np.float32)
            face[class_index] = 5 + sample_index * 0.01
            voice[class_index] = 4 + sample_index * 0.01
            features[session_id] = (face, voice)

    manifest = {
        "format": exploratory.STUDY_MANIFEST_FORMAT,
        "study_id": "official-team-phase37-synthetic",
        "status": "APPROVED",
        "identity_scope": list(IDENTITIES),
        "approved_session_ids": list(ALL_SESSION_IDS),
        "evaluation": {
            "mode": "SAME_SITTING_EXPLORATORY", "outer_splits": 4,
            "inner_splits": 2, "repeats": 3, "random_state": 3701,
            "partition_policy": {"event_disjoint": False},
        },
        "owner_review": {
            "status": "OWNER_ATTESTED", "reviewer_role": "project_owner",
            "evidence_reference": "owner statement in Phase 3.7 request",
        },
        "review_policy": {
            "policy": "TEAM_PEER_REVIEW_ACADEMIC",
            "scope_session_ids": list(ALL_SESSION_IDS),
            "source_reference": "owner statement in Phase 3.7 request",
            "independently_verified": False,
            "consent_attestation": {
                "status": "OWNER_ATTESTED", "scope": "training_and_evaluation",
                "session_ids": list(ALL_SESSION_IDS),
                "source_reference": "owner statement in Phase 3.7 request",
                "independently_verified": False,
            },
            "collection_attestation": {
                "status": "OWNER_ATTESTED", "session_ids": list(ALL_SESSION_IDS),
                "owner_present_confirmed": True,
                "collectors_by_identity": {identity: identity for identity in IDENTITIES},
                "source_reference": "owner statement in Phase 3.7 request",
                "independently_verified": False,
            },
            "quality_attestation": {
                "status": "OWNER_CURRENT_ACCEPTANCE", "session_ids": list(ALL_SESSION_IDS),
                "source_reference": "owner statement in Phase 3.7 request",
                "independently_verified": False,
            },
            "team_peer_review_attestations": [
                {
                    "identity_id": identity, "session_ids": list(SESSION_IDS[identity]),
                    "reviewer_identity_ids": PEERS[identity],
                    "status": "OWNER_REPORTED_PRIOR_TEAM_REVIEW",
                    "source_reference": "owner statement in Phase 3.7 request",
                    "independently_verified": False,
                }
                for identity in IDENTITIES
            ],
            "sitting_attestation": {
                "status": "OWNER_REPORTED", "session_event_ids": event_ids,
                "source_reference": "owner-reported sitting dates and Phase 3.6 draft mapping",
                "independently_verified": False,
            },
        },
        "sessions": rows,
    }
    monkeypatch.setattr(exploratory, "sessions", lambda: records)
    monkeypatch.setattr(trainer, "build_classifier", lambda *args, **kwargs: _SyntheticClassifier())

    calls = []

    def feature_provider(record):
        calls.append(record["id"])
        return features[record["id"]]

    def hash_provider(record):
        row = next(item for item in manifest["sessions"] if item["session_id"] == record["id"])
        return row["face_sha256"], row["voice_sha256"]

    return records, manifest, feature_provider, hash_provider, calls


def _claim_independent_verification(manifest):
    manifest["review_policy"]["independently_verified"] = True


def test_isolated_runtime_imports_and_outputs_stay_in_temp():
    root = Path(os.environ["IDENTITYGUARD_PHASE37_WORKSPACE"]).resolve()
    for module in (exploratory, trainer):
        assert Path(module.__file__).resolve().is_relative_to(root)
    assert Path(trainer.ARTIFACTS).resolve().is_relative_to(root)
    assert not (root / "data").exists()
    assert not (root / "artifacts").exists()
    assert not (root / "datasets").exists()
    forbidden = (
        Path(r"C:\IdentityGuard_Private_Refactor").resolve(),
        Path(r"C:\IdentityGuard_Private_Submission").resolve(),
    )
    for entry in sys.path:
        if entry:
            resolved = Path(entry).resolve()
            assert all(not resolved.is_relative_to(path) for path in forbidden)


def test_academic_policy_accepts_exact_team_scope_without_fourth_reviewer(monkeypatch):
    _, manifest, feature_provider, hash_provider, calls = _academic_fixture(monkeypatch)
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, feature_provider=feature_provider,
        hash_provider=hash_provider,
    )
    assert result["evaluation_status"] == "SAME_SITTING_EXPLORATORY"
    assert result["identity_scope"] == list(IDENTITIES)
    assert result["approved_session_ids"] == list(ALL_SESSION_IDS)
    assert result["candidate_saved"] is False
    assert result["candidate_activated"] is False
    assert len(calls) == 25
    assert result["review_policy"]["policy"] == "TEAM_PEER_REVIEW_ACADEMIC"
    assert result["review_policy"]["independently_verified"] is False


def test_explicit_canonical_inventory_avoids_storage_initialization(monkeypatch):
    records, manifest, feature_provider, hash_provider, _ = _academic_fixture(monkeypatch)
    monkeypatch.setattr(exploratory, "sessions", lambda: pytest.fail("storage must not initialize"))
    result = exploratory.evaluate_official_team_exploratory(
        study_manifest=manifest, canonical_records=records,
        feature_provider=feature_provider, hash_provider=hash_provider,
    )
    assert result["evaluation_status"] == "SAME_SITTING_EXPLORATORY"


@pytest.mark.parametrize("mutation,match", [
    (lambda m: m["review_policy"]["scope_session_ids"].pop(), "scope"),
    (lambda m: m["approved_session_ids"].append("historical-person_a"), "allowlist|scope"),
    (_claim_independent_verification, "independent|owner-attested"),
    (lambda m: m["review_policy"]["quality_attestation"].update(session_ids=m["approved_session_ids"][:-1]), "scope"),
    (lambda m: m["review_policy"]["team_peer_review_attestations"][0].update(
        reviewer_identity_ids=["person_a_01"]), "peer"),
    (lambda m: m["review_policy"]["team_peer_review_attestations"][1].update(
        reviewer_identity_ids=["person_b_04", "person_e_01"]), "reviewer|peer"),
    (lambda m: m["review_policy"]["sitting_attestation"]["session_event_ids"].pop(
        "0ba90cfcf180"), "event|sitting"),
    (lambda m: m["evaluation"].update(mode="EVENT_DISJOINT"), "SAME_SITTING_EXPLORATORY"),
    (lambda m: m["sessions"][0]["identity_review"].update(
        reviewer_identity_ids=["person_a_01", "person_e_01"]), "reviewer|peer|team-review"),
    (lambda m: m["sessions"][0]["consent"].update(confirmed=False), "consent"),
    (lambda m: next(row for row in m["sessions"]
                    if row["session_id"] == "57e581c8f3a9")["quality_review"].update(
                        audio_listening_status="DIRECT_PASS"), "listening history"),
])
def test_academic_manifest_rejects_invalid_scope_or_attestation_before_features(
        monkeypatch, mutation, match):
    records, manifest, feature_provider, hash_provider, calls = _academic_fixture(monkeypatch)
    mutation(manifest)
    with pytest.raises(ValueError, match=match):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, feature_provider=feature_provider,
            hash_provider=hash_provider,
        )
    assert calls == []


def test_corrected_identity_cannot_enter_academic_scope(monkeypatch):
    records, manifest, feature_provider, hash_provider, calls = _academic_fixture(monkeypatch)
    records[0]["person"] = "person_e_01"
    records[0]["stored_person"] = "person_a_01"
    records[0]["label_override_applied"] = True
    with pytest.raises(ValueError, match="identity|ownership|correction"):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, feature_provider=feature_provider,
            hash_provider=hash_provider,
        )
    assert calls == []


def test_academic_caller_records_must_match_canonical_allowlist(monkeypatch):
    records, manifest, feature_provider, hash_provider, calls = _academic_fixture(monkeypatch)
    supplied = copy.deepcopy(records)
    supplied[0]["person"] = "person_b_04"
    with pytest.raises(ValueError, match="caller|canonical|identity"):
        exploratory.evaluate_official_team_exploratory(
            study_manifest=manifest, records=supplied,
            feature_provider=feature_provider, hash_provider=hash_provider,
        )
    assert calls == []


def test_production_intake_remains_strict_for_three_member_academic_policy():
    with pytest.raises(ValueError, match="Official session approval manifest"):
        trainer.validate_official_training_inputs(
            canonical_records=[], records=None,
            approved_session_ids=list(ALL_SESSION_IDS),
            session_approval_manifest={"policy": "TEAM_PEER_REVIEW_ACADEMIC"},
            recording_event_manifest={},
        )
