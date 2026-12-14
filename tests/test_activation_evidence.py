"""Synthetic, side-effect-free tests for staged activation evidence."""
import hashlib
import json
from pathlib import Path

import joblib
import pytest

from biometric import trainer


IDENTITIES = ["person_a_01", "person_d_02", "person_e_01"]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_report(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{_digest(path)}  {path.name}\n", encoding="ascii",
    )


def _write_fixture(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    candidate = artifacts / "team_candidates" / "candidate-synthetic"
    candidate.mkdir(parents=True)
    monkeypatch.setattr(trainer, "ARTIFACTS", artifacts)
    # SOURCE_ONLY archive intentionally excludes personal registry files.
    # Keep the synthetic test roster self-contained.
    monkeypatch.setattr(trainer, "list_users", lambda: {key: {"role": "Guest"} for key in IDENTITIES})
    model = {
        "classes": IDENTITIES,
        "selected": {mode: "SVM" for mode in ("face", "voice", "fusion")},
        **{
            mode: {"SVM": {"threshold": 0.5}, "Random Forest": {"threshold": 0.5}}
            for mode in ("face", "voice", "fusion")
        },
    }
    model_path = candidate / "models.joblib"
    joblib.dump(model, model_path)
    sample_ids = [f"source-{index}" for index in range(12)]
    partition_ids = {
        "train": sample_ids[:6], "validation": sample_ids[6:9], "test": sample_ids[9:]
    }
    metrics = {
        "evaluation_status": "INSUFFICIENT_EVALUATION",
        "per_person_sessions": {identity: 4 for identity in IDENTITIES},
        "test_sessions_per_identity": {identity: 1 for identity in IDENTITIES},
        "number_sessions": 12,
        "partition_session_ids": partition_ids,
        "quality_review_status_counts": {"PENDING_HUMAN_REVIEW": 12},
        "quality_review_pending_sessions": sample_ids,
        "metrics": [],
    }
    for mode in ("face", "voice", "fusion"):
        for algorithm in ("SVM", "Random Forest"):
            metrics["metrics"].append({
                "mode": mode, "algorithm": algorithm,
                "identity_labels": IDENTITIES,
                "identity_confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            })
    metrics_path = candidate / "metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    # A separate, exact-candidate-bound evaluation report and reviewed manifest.
    evaluation_dir = artifacts / "evaluations" / candidate.name
    evaluation_dir.mkdir(parents=True)
    manifest_path = tmp_path / "holdout-manifest.json"
    samples = []
    for identity in IDENTITIES:
        for index in range(3):
            samples.append({
                "sample_id": f"holdout-{identity}-{index}", "identity_id": identity,
                "consent_confirmed": True, "consent_scope": "evaluation_only",
                "identity_review_status": "APPROVED", "quality_review_status": "APPROVED",
                "collector_id": "collector", "reviewer_id": "independent-reviewer",
            })
    manifest = {
        "format": "identityguard-reviewed-evaluation-v1", "dataset_id": "synthetic-holdout",
        "partition": "holdout", "samples": samples,
        "mismatched_trials": [{"trial_id": "mismatch-1"}],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    eval_report = {
        "format": "identityguard-staged-holdout-evaluation-v1",
        "candidate_name": candidate.name,
        "candidate_path": candidate.relative_to(artifacts).as_posix(),
        "candidate_model_sha256": _digest(model_path),
        "candidate_metrics_sha256": _digest(metrics_path),
        "evaluation_manifest_path": str(manifest_path.resolve()),
        "evaluation_manifest_sha256": _digest(manifest_path),
        "dataset_id": "synthetic-holdout", "partition": "holdout",
        "thresholds_modified": False, "candidate_status_unchanged": True,
        "authenticated_sessions_created": False, "protected_commands_enabled": False,
        "sample_counts": {identity: 3 for identity in IDENTITIES},
        "minimum_samples_per_identity": 3, "sample_gate_status": "MEETS_REPORTING_MINIMUM",
        "mismatched_trial_count": 1, "mismatched_trial_accepts": 0,
        "hierarchical": {
            "selected_models": model["selected"],
            "thresholds": {mode: 0.5 for mode in ("face", "voice", "fusion")},
        },
        "per_identity": {
            identity: {
                "face": {"genuine_samples": 3}, "voice": {"genuine_samples": 3},
                "hierarchical": {"genuine_samples": 3, "genuine_accepts": 3,
                                 "false_rejects": 0, "false_accepts": 0},
            } for identity in IDENTITIES
        },
    }
    eval_path = evaluation_dir / "report.json"
    _write_report(eval_path, eval_report)

    review_dir = artifacts / "candidate_reviews" / candidate.name
    review_dir.mkdir(parents=True)
    review_path = review_dir / "training_eligibility.json"
    review_path.write_text(json.dumps({
        "format": "identityguard-training-eligibility-v1",
        "sessions": [{
            "session_id": session_id,
            "identity_id": IDENTITIES[index // 4],
            "voice_review_status": "HUMAN_CONFIRMED",
            "quality_review_status": "APPROVED", "eligible": True,
            "collector_id": "source-collector",
            "identity_reviewer_id": "independent-source-reviewer",
            "quality_reviewer_id": "independent-source-reviewer",
            "eligibility_reasons": [], "feature_validation": "VALID",
        } for index, session_id in enumerate(sample_ids)],
    }), encoding="utf-8")
    pointer_path = artifacts / "active_team_model.json"
    pointer_path.write_text(json.dumps({"active_candidate": "team_runs/unchanged"}), encoding="utf-8")
    return candidate, eval_path, review_path, pointer_path


def test_valid_separate_report_and_external_source_reviews_are_eligible(tmp_path, monkeypatch):
    candidate, report, review, pointer = _write_fixture(tmp_path, monkeypatch)
    active_before = pointer.read_bytes()
    assert trainer.validate_team_candidate_activation_evidence(
        candidate, evaluation_report_path=report, training_eligibility_path=review,
    ) is True
    assert pointer.read_bytes() == active_before
    assert json.loads(pointer.read_text(encoding="utf-8"))["active_candidate"] == "team_runs/unchanged"


@pytest.mark.parametrize("field", ["candidate_model_sha256", "candidate_metrics_sha256"])
def test_report_rejects_candidate_artifact_hash_mismatch(tmp_path, monkeypatch, field):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload[field] = "0" * 64
    _write_report(report, payload)
    with pytest.raises(ValueError, match="hash"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


def test_missing_report_or_source_review_fails_closed(tmp_path, monkeypatch):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="separately generated reviewed holdout report"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, training_eligibility_path=review,
        )
    review.unlink()
    with pytest.raises(ValueError, match="review manifest"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report,
        )


@pytest.mark.parametrize("status", ["PENDING_HUMAN_REVIEW", "REJECTED"])
def test_pending_or_rejected_source_review_fails_closed(tmp_path, monkeypatch, status):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    payload = json.loads(review.read_text(encoding="utf-8"))
    payload["sessions"][0]["quality_review_status"] = status
    review.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="review"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


@pytest.mark.parametrize("bad_counts", [
    {"person_a_01": 2, "person_d_02": 3, "person_e_01": 3},
    {"person_a_01": 3, "person_d_02": 3},
])
def test_insufficient_holdout_evidence_fails_closed(tmp_path, monkeypatch, bad_counts):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["sample_counts"] = bad_counts
    _write_report(report, payload)
    with pytest.raises(ValueError, match="holdout|sample"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


def test_manifest_tampering_and_mismatched_identity_are_rejected(tmp_path, monkeypatch):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    evaluation = json.loads(report.read_text(encoding="utf-8"))
    manifest_path = Path(evaluation["evaluation_manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples"][0]["identity_review_status"] = "PENDING_REVIEW"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )
    evaluation["evaluation_manifest_sha256"] = _digest(manifest_path)
    _write_report(report, evaluation)
    with pytest.raises(ValueError, match="consent|review"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


@pytest.mark.parametrize("change,expected", [
    ("reviewer", "independent identity/quality review"),
    ("identity", "independent identity/quality review"),
])
def test_manifest_requires_independent_reviews_for_registered_identities(
        tmp_path, monkeypatch, change, expected):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    manifest_path = Path(payload["evaluation_manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if change == "reviewer":
        manifest["samples"][0]["reviewer_id"] = manifest["samples"][0]["collector_id"]
    else:
        manifest["samples"][0]["identity_id"] = "unregistered_identity"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    payload["evaluation_manifest_sha256"] = _digest(manifest_path)
    _write_report(report, payload)
    with pytest.raises(ValueError, match=expected):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


def test_report_integrity_checksum_and_mismatch_acceptance_fail_closed(tmp_path, monkeypatch):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    report.write_text(report.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity hash"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )
    candidate, report, review, _pointer = _write_fixture(tmp_path / "second", monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["mismatched_trial_accepts"] = 1
    _write_report(report, payload)
    with pytest.raises(ValueError, match="accepted mismatch"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


def test_hierarchical_false_accept_blocks_eligibility(tmp_path, monkeypatch):
    candidate, report, review, _pointer = _write_fixture(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["per_identity"]["person_a_01"]["hierarchical"]["false_accepts"] = 1
    _write_report(report, payload)
    with pytest.raises(ValueError, match="false accept"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )


def test_failed_eligibility_does_not_change_active_pointer(tmp_path, monkeypatch):
    candidate, report, review, pointer = _write_fixture(tmp_path, monkeypatch)
    before = pointer.read_bytes()
    bad = json.loads(report.read_text(encoding="utf-8"))
    bad["candidate_name"] = "different-candidate"
    _write_report(report, bad)
    with pytest.raises(ValueError):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )
    assert pointer.read_bytes() == before


def test_report_with_no_genuine_users_accepted_must_not_activate(tmp_path, monkeypatch):
    candidate, report, review, pointer = _write_fixture(tmp_path, monkeypatch)
    before = pointer.read_bytes()
    evidence = json.loads(report.read_text(encoding="utf-8"))
    evidence["per_identity"]["person_a_01"]["hierarchical"].update({
        "genuine_accepts": 0, "false_rejects": 3,
    })
    _write_report(report, evidence)
    with pytest.raises(ValueError, match="insufficient genuine acceptance"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )
    assert pointer.read_bytes() == before


def test_report_with_one_in_three_genuine_users_accepted_must_not_activate(tmp_path, monkeypatch):
    candidate, report, review, pointer = _write_fixture(tmp_path, monkeypatch)
    evidence = json.loads(report.read_text(encoding="utf-8"))
    evidence["per_identity"]["person_d_02"]["hierarchical"].update({
        "genuine_accepts": 1, "false_rejects": 2,
    })
    _write_report(report, evidence)
    with pytest.raises(ValueError, match="insufficient genuine acceptance"):
        trainer.validate_team_candidate_activation_evidence(
            candidate, evaluation_report_path=report, training_eligibility_path=review,
        )
    assert pointer.is_file()
