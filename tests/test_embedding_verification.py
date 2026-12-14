"""Synthetic vector tests for staged embedding-template policy and persistence."""
from pathlib import Path
import sys

import numpy as np
import pytest

from biometric.embedding_verification import (
    EmbeddingError, WindowsDpapiProtector, build_embedding_candidate,
    load_candidate, verify_embedding_candidate,
)


class TestOnlyProtector:
    """Reversible test cipher; it is deliberately not a production protector."""

    @staticmethod
    def _transform(value):
        return bytes(byte ^ 0xA5 for byte in value)

    def protect(self, value):
        return self._transform(value)

    def unprotect(self, value):
        return self._transform(value)


class MockEncoder:
    def __init__(self, model_id, values):
        self.model_id = model_id
        self.values = values

    def encode(self, source):
        key = source.decode() if isinstance(source, bytes) else str(source)
        if key not in self.values:
            raise AssertionError(f"Unexpected encode call for {key}")
        return np.asarray(self.values[key], dtype=np.float32)


def make_records(identities, *, train=4, validation=3, include_holdout=True):
    records, face_values, voice_values = [], {}, {}
    dimensions = len(identities) + 2
    for index, identity in enumerate(identities):
        vector = np.zeros(dimensions, dtype=np.float32)
        vector[index] = 1.0
        for partition, count in (("train", train), ("validation", validation)):
            for sequence in range(count):
                sample_id = f"{identity}-{partition}-{sequence}"
                face_key, voice_key = f"face:{sample_id}", f"voice:{sample_id}"
                records.append({
                    "id": sample_id,
                    "person": identity,
                    "training_partition": partition,
                    "training_intake": {"training_eligible": True},
                    "face": face_key,
                    "voice": voice_key,
                })
                face_values[face_key] = vector
                voice_values[voice_key] = vector
        if include_holdout:
            # No encoder mapping exists for these rows; the builder must never touch them.
            records.append({
                "id": f"{identity}-holdout-0",
                "person": identity,
                "training_partition": "holdout",
                "training_intake": {"training_eligible": True},
                "face": f"holdout-face:{identity}",
                "voice": f"holdout-voice:{identity}",
            })
    return records, face_values, voice_values


def build(tmp_path, identities=("person_a_01", "person_e_01", "person_d_02")):
    records, faces, voices = make_records(identities)
    face_encoder = MockEncoder("mock-face-v1", faces)
    voice_encoder = MockEncoder("mock-voice-v1", voices)
    protector = TestOnlyProtector()
    manifest = {"format": "synthetic-test-manifest", "weights": {"sha256": "a" * 64}}
    candidate = build_embedding_candidate(
        records, identities, face_encoder, voice_encoder,
        output_root=tmp_path, protector=protector,
        model_asset_manifest=manifest,
    )
    return candidate, records, faces, voices, face_encoder, voice_encoder, protector, manifest


def test_candidates_use_train_templates_validation_calibration_and_skip_holdout(tmp_path):
    candidate, records, *_ = build(tmp_path, identities=("id_a", "id_b", "id_c", "id_d", "id_e"))
    report, _templates = load_candidate(candidate, protector=TestOnlyProtector(), candidate_root=tmp_path)
    assert report["status"] == "STAGED"
    assert report["activation_eligible"] is False
    assert report["calibration_status"] == "PRELIMINARY_VALIDATION_ONLY"
    assert report["partition_policy"] == {
        "templates": "train", "calibration": "validation", "holdout": "not read or used",
    }
    assert report["training_samples_per_identity"] == {identity: 4 for identity in ("id_a", "id_b", "id_c", "id_d", "id_e")}
    assert not (candidate / "templates.dpapi").read_bytes().find(b"id_a") >= 0
    assert len([row for row in records if row["training_partition"] == "holdout"]) == 5


def test_same_identity_is_accepted_ephemerally_without_authentication(tmp_path):
    candidate, _records, faces, voices, face_encoder, voice_encoder, protector, manifest = build(tmp_path)
    result = verify_embedding_candidate(
        candidate, "person_a_01", face_bytes=b"face:person_a_01-train-0",
        voice_bytes=b"voice:person_a_01-train-0", face_encoder=face_encoder,
        voice_encoder=voice_encoder, protector=protector,
        model_asset_manifest=manifest, candidate_root=tmp_path,
    )
    assert result["verified"] is True
    assert result["face"]["status"] == result["voice"]["status"] == "ACCEPTED"
    assert result["authenticated_session_created"] is False
    assert result["permissions_granted"] is False
    assert result["commands_authorized"] is False


def test_cross_identity_claim_and_unknown_identity_fail_closed(tmp_path):
    candidate, _records, _faces, _voices, face_encoder, voice_encoder, protector, manifest = build(tmp_path)
    mismatch = verify_embedding_candidate(
        candidate, "person_a_01", face_bytes=b"face:person_e_01-train-0",
        voice_bytes=b"voice:person_e_01-train-0", face_encoder=face_encoder,
        voice_encoder=voice_encoder, protector=protector,
        model_asset_manifest=manifest, candidate_root=tmp_path,
    )
    assert mismatch["verified"] is False
    assert mismatch["face"]["status"] == "IDENTITY_MISMATCH"
    unknown = verify_embedding_candidate(
        candidate, "unknown_id", face_bytes=b"unread", voice_bytes=b"unread",
        face_encoder=face_encoder, voice_encoder=voice_encoder,
        protector=protector, model_asset_manifest=manifest, candidate_root=tmp_path,
    )
    assert unknown["status"] == "UNKNOWN_IDENTITY"
    assert unknown["authenticated_session_created"] is False


def test_new_candidate_versions_do_not_overwrite_prior_templates(tmp_path):
    first, *_ = build(tmp_path, identities=("id_a", "id_b"))
    first_bytes = (first / "templates.dpapi").read_bytes()
    second, *_ = build(tmp_path, identities=("id_a", "id_b", "id_c", "id_d", "id_e"))
    assert first != second
    assert (first / "templates.dpapi").read_bytes() == first_bytes
    assert (second / "candidate.json").is_file()


def test_invalid_evidence_or_missing_partition_samples_prevents_staging(tmp_path):
    records, faces, voices = make_records(("id_a", "id_b"), train=3, validation=3)
    with pytest.raises(EmbeddingError, match="approved train samples"):
        build_embedding_candidate(
            records, ("id_a", "id_b"), MockEncoder("face", faces),
            MockEncoder("voice", voices), output_root=tmp_path,
            protector=TestOnlyProtector(),
        )
    records, faces, voices = make_records(("id_a", "id_b"))
    records[0]["training_intake"]["training_eligible"] = False
    with pytest.raises(EmbeddingError, match="no approved training eligibility"):
        build_embedding_candidate(
            records, ("id_a", "id_b"), MockEncoder("face", faces),
            MockEncoder("voice", voices), output_root=tmp_path,
            protector=TestOnlyProtector(),
        )


def test_candidate_integrity_and_model_provenance_are_required(tmp_path):
    candidate, _records, _faces, _voices, face_encoder, voice_encoder, protector, manifest = build(tmp_path)
    encrypted = candidate / "templates.dpapi"
    encrypted.write_bytes(encrypted.read_bytes() + b"tamper")
    with pytest.raises(EmbeddingError, match="integrity"):
        load_candidate(candidate, protector=protector, candidate_root=tmp_path)

    candidate, _records, _faces, _voices, face_encoder, voice_encoder, protector, manifest = build(tmp_path / "second")
    with pytest.raises(EmbeddingError, match="model provenance"):
        verify_embedding_candidate(
            candidate, "person_a_01", face_bytes=b"face:person_a_01-train-0",
            voice_bytes=b"voice:person_a_01-train-0", face_encoder=face_encoder,
            voice_encoder=voice_encoder, protector=protector,
            candidate_root=tmp_path / "second",
        )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI is only available on Windows")
def test_dpapi_roundtrip_for_synthetic_non_biometric_payload():
    protector = WindowsDpapiProtector()
    payload = b"synthetic-template-test-payload"
    assert protector.unprotect(protector.protect(payload)) == payload
