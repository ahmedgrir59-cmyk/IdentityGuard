from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from biometric.academic_command_models import fit_academic_command_models
from biometric.academic_command_models import _validated_readiness_attestation
from biometric import academic_command_models, academic_command_pipeline
from biometric import commands
from biometric.commands import ISOLATED_COMMAND_CONFIDENCE_THRESHOLD
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES
from biometric.store import ISOLATED_COMMAND_WORDS


def _synthetic_rows():
    rng = np.random.default_rng(445)
    rows = []
    for identity_index, identity in enumerate(OFFICIAL_TEAM_IDENTITIES):
        for command_index, command in enumerate(ISOLATED_COMMAND_WORDS):
            for group_index in range(6):
                vector = rng.normal(0, 0.03, 30).astype(np.float32)
                vector[command_index] += 4.0
                vector[10 + identity_index] += 0.2
                raw_id = f"{identity}:{command}:{group_index}".encode()
                rows.append({
                    "identity_id": identity,
                    "command": command,
                    "features": vector,
                    "recording_round": f"{identity}-round-{group_index}",
                    "sha256": hashlib.sha256(raw_id).hexdigest(),
                    "speaker_verified": False,
                })
    return rows


def _owner_attestation(rows):
    return {
        "status": "OWNER_ATTESTED_CURRENT_STATEMENT",
        "source_reference": "synthetic test fixture",
        "independently_verified": False,
        "historical_per_record_review_fabricated": False,
        "scope": {"total": len(rows)},
    }


def test_readiness_report_display_command_names_map_to_internal_labels():
    readiness = {
        "format": "identityguard-academic-command-recording-readiness-v1",
        "academic_demo_only": True,
        "owner_attestation": {
            "status": "OWNER_ATTESTED_CURRENT_STATEMENT",
            "independently_verified": False,
            "historical_per_record_review_fabricated": False,
        },
        "scope": {
            "identities": list(OFFICIAL_TEAM_IDENTITIES),
            "commands": ["Dashboard", "Report", "Lock"],
            "source": "data/commands_demo only",
            "recording_counts": {
                "person_a_01": {"recordings": 25, "by_command": {
                    "OPEN_DASHBOARD": 7, "VIEW_REPORT": 10, "LOCK_SESSION": 8}},
                "person_b_04": {"recordings": 20, "by_command": {
                    "OPEN_DASHBOARD": 7, "VIEW_REPORT": 7, "LOCK_SESSION": 6}},
                "person_c_03": {"recordings": 24, "by_command": {
                    "OPEN_DASHBOARD": 9, "VIEW_REPORT": 8, "LOCK_SESSION": 7}},
            },
            "total": 69,
        },
        "integrity_and_audio_quality": {"sha256_and_quality_pass": 69, "failures": 0},
    }

    assert _validated_readiness_attestation(readiness)["independently_verified"] is False


def test_academic_command_fit_includes_owner_reviewed_unverified_official_samples():
    rows = _synthetic_rows()
    bundle, report = fit_academic_command_models(
        rows, owner_review_attestation=_owner_attestation(rows),
    )

    assert bundle["academic_demo_only"] is True
    assert bundle["dataset_source"] == "Team Isolated Commands"
    assert set(bundle["identities"]) == set(OFFICIAL_TEAM_IDENTITIES)
    assert report["recordings_included"] == len(rows)
    assert report["speaker_verified_source_records"] == 0
    assert report["owner_review_attestation"]["independently_verified"] is False
    assert report["threshold_note"].find(str(ISOLATED_COMMAND_CONFIDENCE_THRESHOLD)) >= 0
    for identity in OFFICIAL_TEAM_IDENTITIES:
        assert set(bundle["identities"][identity]["models"]) == {"SVM", "Random Forest"}
        assert bundle["identities"][identity]["selected"] in {"SVM", "Random Forest"}
        assert set(report["per_identity"][identity]["counts"]) == set(ISOLATED_COMMAND_WORDS)
        split = report["per_identity"][identity]["split_recording_rounds"]
        assert not (set(split["train"]) & set(split["validation"]))
        assert not (set(split["train"]) & set(split["test"]))
        assert not (set(split["validation"]) & set(split["test"]))
    assert set(report["overall_grouped_holdout"]) == {"SVM", "Random Forest"}


def test_academic_command_fit_rejects_duplicate_audio_digest():
    rows = _synthetic_rows()
    rows[-1]["sha256"] = rows[0]["sha256"]

    with pytest.raises(ValueError, match="duplicate audio"):
        fit_academic_command_models(
            rows, owner_review_attestation=_owner_attestation(rows),
        )


def test_academic_command_fit_rejects_unknown_identity_or_command():
    rows = _synthetic_rows()
    rows[0]["identity_id"] = "person_e_01"

    with pytest.raises(ValueError, match="official identity"):
        fit_academic_command_models(
            rows, owner_review_attestation=_owner_attestation(rows),
        )


def test_academic_bundle_saves_and_reloads_only_from_a_new_academic_run(tmp_path, monkeypatch):
    rows = _synthetic_rows()
    attestation = _owner_attestation(rows)
    bundle, report = fit_academic_command_models(rows, owner_review_attestation=attestation)
    report["format"] = academic_command_pipeline.ACADEMIC_COMMAND_FORMAT
    report["identity_scope"] = list(OFFICIAL_TEAM_IDENTITIES)
    root = tmp_path / "artifacts" / "academic_demo" / "commands"
    run = root / "run_synthetic_001"
    monkeypatch.setattr(academic_command_models, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setenv("IDENTITYGUARD_JOBLIB_DUMP_ALLOW", str(run / "command_bundle.joblib"))
    monkeypatch.setenv("IDENTITYGUARD_JOBLIB_LOAD_ALLOW", str(run / "command_bundle.joblib"))

    academic_command_models.save_academic_command_models(bundle, report, output_dir=run)
    monkeypatch.setattr(academic_command_pipeline, "ACADEMIC_COMMAND_ROOT", root)
    loaded = academic_command_pipeline.load_academic_command_bundle(run)

    assert academic_command_pipeline.latest_academic_command_artifacts(root) == run
    assert set(loaded["identities"]) == set(OFFICIAL_TEAM_IDENTITIES)
    with pytest.raises(FileExistsError):
        academic_command_models.save_academic_command_models(bundle, report, output_dir=run)


def test_academic_recognizer_uses_identity_scoped_model_after_feature_extraction(monkeypatch):
    rows = _synthetic_rows()
    bundle, _ = fit_academic_command_models(
        rows, owner_review_attestation=_owner_attestation(rows),
    )
    vector = next(row["features"] for row in rows
                  if row["identity_id"] == "person_a_01"
                  and row["command"] == "OPEN_DASHBOARD")
    monkeypatch.setattr(commands, "voice_features", lambda _audio: vector)

    recognized = commands.recognize_isolated_command(
        b"synthetic", "person_a_01", bundle=bundle,
    )
    assert recognized["identity"] == "person_a_01"
    assert recognized["command"] == "OPEN_DASHBOARD"
    assert recognized["accepted"] is True
    assert commands.recognize_isolated_command(
        b"synthetic", "person_c_03", bundle=bundle,
    )["identity"] == "person_c_03"
