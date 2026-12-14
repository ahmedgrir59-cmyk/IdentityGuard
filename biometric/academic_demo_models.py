"""Explicitly academic-only model preparation and loading helpers.

These artifacts live outside Team production candidates and are never selected
by the production active-model resolver.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import median, mean
import json

import joblib
import numpy as np

from .trainer import OFFICIAL_TEAM_IDENTITIES, FusionEncoder, build_classifier
from .store import ARTIFACTS


ACADEMIC_DEMO_ROOT = ARTIFACTS / "academic_demo" / "team_models"
ACADEMIC_DEMO_FORMAT = "identityguard-same-sitting-academic-demo-v1"
_MODES = ("face", "voice", "fusion")
_ALGORITHMS = ("SVM", "Random Forest")


def latest_academic_demo_artifacts(root: str | Path | None = None) -> Path | None:
    """Find the latest valid academic bundle without consulting production candidates."""
    base = Path(root or ACADEMIC_DEMO_ROOT).resolve()
    if base.name != "team_models" or base.parent.name != "academic_demo":
        raise ValueError("Academic model discovery must use the academic demo root.")
    candidates = sorted((path for path in base.glob("run_*")
                         if path.is_dir()
                         and (path / "biometric_bundle.joblib").is_file()
                         and (path / "academic_demo_metrics.json").is_file()),
                        key=lambda path: path.name)
    for candidate in reversed(candidates):
        try:
            report = json.loads((candidate / "academic_demo_metrics.json").read_text(
                encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (report.get("format") == ACADEMIC_DEMO_FORMAT
                and report.get("evaluation_status") == "SAME_SITTING_EXPLORATORY"
                and set(report.get("identity_scope", [])) == set(OFFICIAL_TEAM_IDENTITIES)):
            return candidate
    return None


def select_demo_algorithms_and_thresholds(evaluation_results: dict):
    """Use saved inner-validation selection and thresholds from Phase 3.8 only."""
    if (not isinstance(evaluation_results, dict)
            or evaluation_results.get("evaluation_status") != "SAME_SITTING_EXPLORATORY"
            or set(evaluation_results.get("identity_scope", []))
            != set(OFFICIAL_TEAM_IDENTITIES)
            or evaluation_results.get("session_counts") != {
                "person_a_01": 8, "person_b_04": 9, "person_c_03": 8
            }):
        raise ValueError("Saved Phase 3.8 results do not match the approved same-sitting study.")
    folds = evaluation_results.get("folds")
    if not isinstance(folds, list) or len(folds) != 12:
        raise ValueError("Phase 3.8 must contain the approved 4-fold × 3-repeat results.")
    protocol = evaluation_results.get("protocol", {})
    if (protocol.get("outer_splits") != 4 or protocol.get("inner_splits") != 2
            or protocol.get("repeats") != 3 or protocol.get("random_state") != 3701):
        raise ValueError("Phase 3.8 evaluation protocol does not match the approved settings.")

    selection, thresholds = {}, {}
    for mode in _MODES:
        score_rows = {algorithm: [] for algorithm in _ALGORITHMS}
        threshold_rows = {algorithm: [] for algorithm in _ALGORITHMS}
        for fold in folds:
            scores = fold.get("inner_selection_mean_scores", {}).get(mode, {})
            branches = fold.get("branches", {}).get(mode, {})
            for algorithm in _ALGORITHMS:
                score = scores.get(algorithm)
                branch = branches.get(algorithm)
                threshold = branch.get("threshold") if isinstance(branch, dict) else None
                if (not isinstance(score, (int, float)) or not np.isfinite(score)
                        or not isinstance(threshold, (int, float)) or not np.isfinite(threshold)):
                    raise ValueError(f"Saved Phase 3.8 {mode}/{algorithm} validation data is incomplete.")
                score_rows[algorithm].append(float(score))
                threshold_rows[algorithm].append(float(threshold))
        means = {algorithm: mean(score_rows[algorithm]) for algorithm in _ALGORITHMS}
        selection[mode] = max(_ALGORITHMS, key=lambda name: (means[name], name == "SVM"))
        thresholds[mode] = {
            algorithm: float(median(threshold_rows[algorithm]))
            for algorithm in _ALGORITHMS
        }
    return selection, thresholds


def fit_academic_demo_bundle(face_features, voice_features, labels,
                             evaluation_results: dict):
    """Fit in-memory face, voice, and early-fusion model branches on approved data."""
    faces = np.asarray(face_features, dtype=np.float32)
    voices = np.asarray(voice_features, dtype=np.float32)
    labels = np.asarray(labels, dtype=str)
    if (faces.ndim != 2 or voices.ndim != 2 or not len(faces)
            or len(faces) != len(voices) or len(faces) != len(labels)
            or not faces.shape[1] or not voices.shape[1]
            or not np.isfinite(faces).all() or not np.isfinite(voices).all()):
        raise ValueError("Approved face/voice features must be aligned finite matrices.")
    if set(labels) != set(OFFICIAL_TEAM_IDENTITIES):
        raise ValueError("Academic model must contain exactly the official three identities.")
    selection, thresholds = select_demo_algorithms_and_thresholds(evaluation_results)
    encoder = FusionEncoder().fit(faces, voices)
    vectors = {
        "face": faces,
        "voice": voices,
        "fusion": encoder.transform(faces, voices),
    }
    bundle = {
        "classes": list(OFFICIAL_TEAM_IDENTITIES),
        "fusion_encoder": encoder,
        "selected": selection,
        "academic_demo_only": True,
        "evaluation_status": "SAME_SITTING_EXPLORATORY",
    }
    for mode, matrix in vectors.items():
        bundle[mode] = {}
        for algorithm in _ALGORITHMS:
            model = build_classifier(algorithm, mode, len(labels), matrix.shape[1])
            model.fit(matrix, labels)
            bundle[mode][algorithm] = {
                "model": model,
                "threshold": thresholds[mode][algorithm],
            }
    counts = dict(Counter(labels))
    report = {
        "format": ACADEMIC_DEMO_FORMAT,
        "dataset_source": "Official Team Face+Voice",
        "identity_scope": list(OFFICIAL_TEAM_IDENTITIES),
        "session_counts": counts,
        "training_sessions": int(len(labels)),
        "feature_dimensions": {"face": int(faces.shape[1]), "voice": int(voices.shape[1]),
                               "fusion": int(vectors["fusion"].shape[1])},
        "selected_algorithms_from_phase38_inner_validation": selection,
        "verification_thresholds_from_phase38_inner_validation_medians": thresholds,
        "evaluation_status": "SAME_SITTING_EXPLORATORY",
        "production_candidate": False,
        "activated": False,
        "limitations": [
            "This is a same-sitting academic demo model, not an independent-event evaluation.",
            "The reported Phase 3.8 metrics remain the evaluation evidence; this final refit is not separately tested.",
        ],
    }
    return bundle, report


def prepare_official_team_demo(*, study_manifest: dict, canonical_records,
                               records, evaluation_results: dict,
                               feature_provider=None, hash_provider=None):
    """Validate the approved Phase 3.7 scope, then fit its academic demo bundle."""
    from . import exploratory_evaluation as evaluation

    parsed = evaluation._parse_study_manifest(study_manifest)
    selected, event_groups = evaluation._validate_academic_exploratory_inputs(
        canonical_records=canonical_records, records=records, parsed=parsed,
    )
    if set(parsed["approved_ids"]) != set(evaluation.OFFICIAL_TEAM_SESSION_ALLOWLIST):
        raise ValueError("Academic training requires the exact Phase 3.6 25-session allowlist.")
    rows_by_id = {row["session_id"]: row for row in parsed["rows"]}
    provider = feature_provider or evaluation._default_feature_provider
    digest_provider = hash_provider or evaluation._file_pair_hashes
    face_rows, voice_rows, labels, session_ids = [], [], [], []
    for record in selected:
        session_id = str(record["id"])
        approved = rows_by_id.get(session_id)
        if approved is None:
            raise ValueError(f"Approved study metadata is missing for {session_id}.")
        face_digest, voice_digest = digest_provider(record)
        if (str(face_digest).lower() != str(approved["face_sha256"]).lower()
                or str(voice_digest).lower() != str(approved["voice_sha256"]).lower()):
            raise ValueError(f"Approved Phase 3.6 hashes do not match session {session_id}.")
        face, voice = provider(record)
        face = np.asarray(face, dtype=np.float32).reshape(-1)
        voice = np.asarray(voice, dtype=np.float32).reshape(-1)
        if not face.size or not voice.size or not np.isfinite(face).all() or not np.isfinite(voice).all():
            raise ValueError(f"Session {session_id} returned invalid traditional features.")
        face_rows.append(face)
        voice_rows.append(voice)
        labels.append(str(record["person"]))
        session_ids.append(session_id)
    try:
        faces = np.stack(face_rows)
        voices = np.stack(voice_rows)
    except ValueError as exc:
        raise ValueError("Official team feature dimensions do not align across sessions.") from exc
    expected_counts = {"person_a_01": 8, "person_b_04": 9, "person_c_03": 8}
    if dict(Counter(labels)) != expected_counts or len(session_ids) != 25:
        raise ValueError("Academic training data must contain exactly the approved 8/9/8 sessions.")

    bundle, report = fit_academic_demo_bundle(faces, voices, labels, evaluation_results)
    report.update({
        "study_id": parsed["study_id"],
        "study_manifest_format": study_manifest["format"],
        "approved_session_ids": session_ids,
        "owner_reported_event_groups": event_groups,
        "review_policy": study_manifest.get("review_policy"),
        "owner_attestations": study_manifest.get("owner_attestations", []),
        "study_manifest": study_manifest,
        "phase38_report_protocol": evaluation_results.get("protocol"),
        "recording_event_independence_claim": False,
    })
    return bundle, report


def save_academic_demo_artifacts(bundle: dict, report: dict,
                                 output_dir: str | Path,
                                 allowed_root: str | Path | None = None) -> Path:
    """Save to a new academic-only directory, refusing production destinations."""
    root = Path(allowed_root or ACADEMIC_DEMO_ROOT).resolve()
    target = Path(output_dir).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("Academic demo output must be inside the academic demo artifact root.")
    if target.exists():
        raise FileExistsError("Academic demo output directory already exists; refusing overwrite.")
    if (bundle.get("academic_demo_only") is not True
            or bundle.get("evaluation_status") != "SAME_SITTING_EXPLORATORY"
            or set(bundle.get("classes", [])) != set(OFFICIAL_TEAM_IDENTITIES)):
        raise ValueError("Refusing to save a nonacademic or incorrectly scoped model bundle.")
    target.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, target / "biometric_bundle.joblib")
    (target / "academic_demo_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if isinstance(report.get("study_manifest"), dict):
        (target / "study_manifest.json").write_text(
            json.dumps(report["study_manifest"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return target


def load_academic_demo_bundle(artifact_dir: str | Path) -> dict:
    """Load only an explicit academic demo bundle; never search/fall back to active."""
    root = ACADEMIC_DEMO_ROOT.resolve()
    target = Path(artifact_dir).resolve()
    model_path = target / "biometric_bundle.joblib"
    metrics_path = target / "academic_demo_metrics.json"
    if not target.is_relative_to(root) or not model_path.is_file() or not metrics_path.is_file():
        raise ValueError("Explicit academic demo artifacts are unavailable or outside their root.")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (report.get("format") != ACADEMIC_DEMO_FORMAT
            or report.get("evaluation_status") != "SAME_SITTING_EXPLORATORY"
            or set(report.get("identity_scope", [])) != set(OFFICIAL_TEAM_IDENTITIES)):
        raise ValueError("Academic demo artifact metadata failed its identity-scope checks.")
    bundle = joblib.load(model_path)
    if (not isinstance(bundle, dict) or bundle.get("academic_demo_only") is not True
            or set(bundle.get("classes", [])) != set(OFFICIAL_TEAM_IDENTITIES)):
        raise ValueError("Academic demo model bundle failed its identity-scope checks.")
    return bundle
