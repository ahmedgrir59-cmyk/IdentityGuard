import hashlib
import json

import pytest

from biometric import academic_fingerprint as academic
from biometric.fingerprint_simulation import SIMULATION_LABEL
from ui_academic_pipeline import fingerprint_calibration_matches_gallery


class FakeRegistry:
    matcher_run_id = "synthetic-run"

    def __init__(self, manifest):
        self.manifest_path = manifest
        self._assignments = {
            identity: {
                "label": SIMULATION_LABEL,
                "identityguard_identity_id": identity,
                "source_subject_id": subject,
            }
            for identity, subject in {
                "person_a_01": "3", "person_b_04": "25", "person_c_03": "12",
                "person_e_01": "7", "person_d_02": "11",
            }.items()
        }
        self.calibrated = False

    def assignments(self):
        return self._assignments

    def calibrate_gallery_threshold(self, algorithm):
        self.calibrated = True
        assert algorithm == "SVM"
        return {"format": "identityguard-socofing-gallery-calibration-v1",
                "partition": "validation", "algorithm": algorithm, "gallery_size": 5,
                "matcher_run_id": self.matcher_run_id, "threshold": 0.4}


def test_academic_calibration_uses_validation_gallery_and_preserves_assignments(tmp_path, monkeypatch):
    root = tmp_path / "artifacts" / "academic_demo"
    manifest = tmp_path / "assignments.json"
    manifest.write_text('{"unchanged":true}', encoding="utf-8")
    monkeypatch.setattr(academic, "ACADEMIC_FINGERPRINT_ROOT", root)
    registry = FakeRegistry(manifest)
    path = root / "fingerprint_calibration.json"

    result = academic.create_academic_fingerprint_calibration(registry, output_path=path)

    assert registry.calibrated is True
    assert result["academic_demo_only"] is True
    assert result["hypothetical_identity_mapping"] is True
    assert result["format"] == "identityguard-socofing-gallery-calibration-v1"
    assert result["academic_format"] == academic.ACADEMIC_FINGERPRINT_FORMAT
    assert result["assignment_count"] == 5
    assert fingerprint_calibration_matches_gallery(
        result, registry._assignments, registry.matcher_run_id
    ) is True
    assert result["assignment_manifest_sha256"] == hashlib.sha256(
        manifest.read_bytes()).hexdigest()
    assert json.loads(path.read_text(encoding="utf-8")) == result


def test_academic_calibration_rejects_changed_official_assignment(tmp_path, monkeypatch):
    root = tmp_path / "artifacts" / "academic_demo"
    manifest = tmp_path / "assignments.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(academic, "ACADEMIC_FINGERPRINT_ROOT", root)
    registry = FakeRegistry(manifest)
    registry._assignments["person_a_01"]["source_subject_id"] = "99"

    with pytest.raises(ValueError, match="assignments do not match"):
        academic.create_academic_fingerprint_calibration(
            registry, output_path=root / "fingerprint_calibration.json")
    assert not root.exists()


def test_academic_calibration_rejects_overwrite_and_external_path(tmp_path, monkeypatch):
    root = tmp_path / "artifacts" / "academic_demo"
    monkeypatch.setattr(academic, "ACADEMIC_FINGERPRINT_ROOT", root)
    manifest = tmp_path / "assignments.json"
    manifest.write_text("{}", encoding="utf-8")
    registry = FakeRegistry(manifest)
    existing = root / "fingerprint_calibration.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        academic.create_academic_fingerprint_calibration(registry, output_path=existing)
    with pytest.raises(ValueError, match="under academic_demo"):
        academic.create_academic_fingerprint_calibration(registry, output_path=tmp_path / "outside.json")
