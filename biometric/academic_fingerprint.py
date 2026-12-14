"""Separate academic calibration for the current hypothetical SOCOFing gallery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .fingerprint_simulation import SIMULATION_LABEL
from .store import ARTIFACTS

ACADEMIC_FINGERPRINT_ROOT = ARTIFACTS / "academic_demo"
ACADEMIC_FINGERPRINT_CALIBRATION = ACADEMIC_FINGERPRINT_ROOT / "fingerprint_calibration_v2.json"
ACADEMIC_FINGERPRINT_FORMAT = "identityguard-academic-socofing-calibration-v1"
OFFICIAL_HYPOTHETICAL_ASSIGNMENTS = {
    "person_a_01": "3", "person_b_04": "25", "person_c_03": "12",
}


def create_academic_fingerprint_calibration(registry, *, output_path=None) -> dict:
    """Calibrate a separate threshold on validation subjects for the current gallery.

    The registry must be backed by the existing SOCOFing matcher and unchanged
    assignment manifest. This function writes only a new academic JSON artifact.
    """
    target = Path(output_path or ACADEMIC_FINGERPRINT_CALIBRATION).resolve()
    root = ACADEMIC_FINGERPRINT_ROOT.resolve()
    if not target.is_relative_to(root):
        raise ValueError("Academic fingerprint calibration must stay under academic_demo.")
    if target.exists():
        raise FileExistsError("Refusing to overwrite an existing academic fingerprint calibration.")

    assignments = registry.assignments()
    for identity, subject in OFFICIAL_HYPOTHETICAL_ASSIGNMENTS.items():
        row = assignments.get(identity)
        if (not isinstance(row, dict) or row.get("label") != SIMULATION_LABEL
                or row.get("identityguard_identity_id") != identity
                or str(row.get("source_subject_id")) != subject):
            raise ValueError("Existing hypothetical official SOCOFing assignments do not match.")
    if not assignments or registry.matcher_run_id is None:
        raise ValueError("A saved SOCOFing matcher and assignment gallery are required.")
    manifest_path = Path(registry.manifest_path).resolve()
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    calibration = registry.calibrate_gallery_threshold("SVM")
    if (calibration.get("partition") != "validation"
            or calibration.get("gallery_size") != len(assignments)
            or calibration.get("matcher_run_id") != registry.matcher_run_id):
        raise ValueError("SOCOFing calibration does not match the current validation gallery.")
    payload = {
        **calibration,
        "academic_format": ACADEMIC_FINGERPRINT_FORMAT,
        "academic_demo_only": True,
        "identity_scope": sorted(OFFICIAL_HYPOTHETICAL_ASSIGNMENTS),
        "assignment_count": len(assignments),
        "assignment_manifest_sha256": manifest_digest,
        "assignment_label": SIMULATION_LABEL,
        "hypothetical_identity_mapping": True,
        "production_calibration": False,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return payload
