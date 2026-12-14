"""Academic-only isolated-word command models for the official Team demo.

This path intentionally does not use the protected command intake validator:
its samples are owner-reviewed, but are not speaker-verified by that system.
It never changes source recording metadata or production command artifacts.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .command_enrollment import validate_isolated_word_audio
from .commands import _isolated_split, ISOLATED_COMMAND_CONFIDENCE_THRESHOLD
from .features import voice_features
from .simple_command_demo import _valid_recording
from .store import ARTIFACTS, DATA, ISOLATED_COMMAND_WORDS
from .trainer import OFFICIAL_TEAM_IDENTITIES, build_classifier

ACADEMIC_COMMAND_FORMAT = "identityguard-academic-isolated-command-demo-v1"
ACADEMIC_COMMAND_BUNDLE_FORMAT = "identityguard-academic-command-bundle-v1"
OFFICIAL_RECORDING_COUNTS = {
    "person_a_01": {"recordings": 25, "by_command": {
        "OPEN_DASHBOARD": 7, "VIEW_REPORT": 10, "LOCK_SESSION": 8}},
    "person_b_04": {"recordings": 20, "by_command": {
        "OPEN_DASHBOARD": 7, "VIEW_REPORT": 7, "LOCK_SESSION": 6}},
    "person_c_03": {"recordings": 24, "by_command": {
        "OPEN_DASHBOARD": 9, "VIEW_REPORT": 8, "LOCK_SESSION": 7}},
}


def _validate_owner_attestation(attestation: dict) -> None:
    if (not isinstance(attestation, dict)
            or attestation.get("status") != "OWNER_ATTESTED_CURRENT_STATEMENT"
            or attestation.get("independently_verified") is not False
            or attestation.get("historical_per_record_review_fabricated") is not False):
        raise ValueError("A current, non-independent owner review attestation is required.")


def _validated_readiness_attestation(readiness: dict) -> dict:
    scope = readiness.get("scope", {}) if isinstance(readiness, dict) else {}
    attestation = readiness.get("owner_attestation", {}) if isinstance(readiness, dict) else {}
    _validate_owner_attestation(attestation)
    expected_identities = set(OFFICIAL_TEAM_IDENTITIES)
    expected_display_commands = {"Dashboard", "Report", "Lock"}
    if (readiness.get("format") != "identityguard-academic-command-recording-readiness-v1"
            or readiness.get("academic_demo_only") is not True
            or set(scope.get("identities", [])) != expected_identities
            or set(scope.get("commands", [])) != expected_display_commands
            or scope.get("source") != "data/commands_demo only"
            or scope.get("recording_counts") != OFFICIAL_RECORDING_COUNTS
            or scope.get("total") != 69
            or readiness.get("integrity_and_audio_quality", {}).get("sha256_and_quality_pass") != 69
            or readiness.get("integrity_and_audio_quality", {}).get("failures") != 0):
        raise ValueError("The saved readiness evidence does not match the exact approved 69-recording scope.")
    return attestation


def collect_academic_command_samples(
        *, data_root: str | Path = DATA,
        owner_attestation_path: str | Path | None = None) -> tuple[list[dict], dict]:
    """Read and validate only the exact three-identity Simple Demo WAV scope."""
    root = Path(data_root).resolve()
    if root.name != "data":
        raise ValueError("Academic command collection requires the project's data root.")
    attestation_file = (Path(owner_attestation_path) if owner_attestation_path else
                        root.parent / "artifacts" / "academic_demo" /
                        "command_recording_eligibility.json")
    try:
        readiness = json.loads(attestation_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The saved owner review attestation is unavailable or invalid.") from exc
    attestation = _validated_readiness_attestation(readiness)

    rows: list[dict] = []
    seen_hashes: set[str] = set()
    base = root / "commands_demo"
    for identity in OFFICIAL_TEAM_IDENTITIES:
        for command in ISOLATED_COMMAND_WORDS:
            folder = base / command / identity
            paths = sorted(folder.glob("*.wav")) if folder.is_dir() else []
            if len(paths) != OFFICIAL_RECORDING_COUNTS[identity]["by_command"][command]:
                raise ValueError(f"Recording inventory mismatch for {identity}/{command}.")
            for path in paths:
                metadata = _valid_recording(path, identity, command)
                if metadata is None:
                    raise ValueError(f"Recording metadata or hash validation failed for {path.name}.")
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    raise ValueError("Duplicate audio bytes cannot be included in academic evaluation.")
                seen_hashes.add(digest)
                try:
                    quality = validate_isolated_word_audio(raw)
                    vector = voice_features(raw)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Audio validation failed for {path.name}: {exc}") from exc
                vector = np.asarray(vector, dtype=np.float32)
                if vector.shape != (30,) or not np.isfinite(vector).all():
                    raise ValueError(f"Unexpected MFCC/ZCR/RMS feature vector for {path.name}.")
                rows.append({
                    "identity_id": identity,
                    "command": command,
                    "features": vector,
                    "recording_round": str(metadata["recording_round"]),
                    "sha256": digest,
                    "speaker_verified": metadata.get("speaker_verified") is True,
                    "source_path": str(path.relative_to(root.parent)).replace("\\", "/"),
                    "quality": quality,
                })
    if len(rows) != 69 or len(seen_hashes) != 69:
        raise ValueError("The academic command scope must contain exactly 69 unique recordings.")
    return rows, attestation


def _classification_metrics(actual: np.ndarray, predicted: np.ndarray,
                             classes: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision_macro": round(float(np.mean(precision)), 4),
        "recall_macro": round(float(np.mean(recall)), 4),
        "f1_macro": round(float(np.mean(f1)), 4),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=classes).tolist(),
        "class_order": classes,
        "support_by_command": {command: int(support[index])
                               for index, command in enumerate(classes)},
        "test_samples": int(len(actual)),
    }


def fit_academic_command_models(
        samples: list[dict], *, owner_review_attestation: dict) -> tuple[dict, dict]:
    """Fit per-identity SVM/RF command classifiers with round-grouped holdouts."""
    _validate_owner_attestation(owner_review_attestation)
    if not isinstance(samples, list) or not samples:
        raise ValueError("Academic command training requires an explicit sample list.")
    expected_identities = set(OFFICIAL_TEAM_IDENTITIES)
    seen_hashes: set[str] = set()
    by_identity: dict[str, list[dict]] = {identity: [] for identity in OFFICIAL_TEAM_IDENTITIES}
    for row in samples:
        identity = row.get("identity_id") if isinstance(row, dict) else None
        command = row.get("command") if isinstance(row, dict) else None
        digest = str(row.get("sha256", "")).lower() if isinstance(row, dict) else ""
        group = row.get("recording_round") if isinstance(row, dict) else None
        vector = np.asarray(row.get("features"), dtype=np.float32) if isinstance(row, dict) else np.asarray([])
        if identity not in expected_identities:
            raise ValueError("Only an official identity can enter academic command training.")
        if command not in ISOLATED_COMMAND_WORDS:
            raise ValueError("Unknown command label cannot enter academic command training.")
        if len(digest) != 64 or digest in seen_hashes:
            raise ValueError("Missing or duplicate audio digest; duplicate audio is not allowed.")
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Every command sample needs its existing recording-round group.")
        if vector.shape != (30,) or not np.isfinite(vector).all():
            raise ValueError("Command samples must have finite 30-value voice feature vectors.")
        seen_hashes.add(digest)
        by_identity[identity].append({**row, "features": vector})
    if set(identity for identity, rows in by_identity.items() if rows) != expected_identities:
        raise ValueError("Training input must include exactly the three official identities.")

    command_classes = list(ISOLATED_COMMAND_WORDS)
    identities_bundle: dict[str, dict] = {}
    per_identity_report: dict[str, dict] = {}
    all_predictions: dict[str, list[str]] = {name: [] for name in ("SVM", "Random Forest")}
    all_actual: list[str] = []
    total_source_verified = 0
    for identity in OFFICIAL_TEAM_IDENTITIES:
        rows = by_identity[identity]
        labels = np.asarray([row["command"] for row in rows])
        vectors = np.stack([row["features"] for row in rows])
        groups = np.asarray([row["recording_round"] for row in rows])
        train_idx, validation_idx, test_idx = _isolated_split(labels, groups)
        split_groups = {name: sorted(set(groups[index].tolist())) for name, index in (
            ("train", train_idx), ("validation", validation_idx), ("test", test_idx),
        )}
        if (set(split_groups["train"]) & set(split_groups["validation"])
                or set(split_groups["train"]) & set(split_groups["test"])
                or set(split_groups["validation"]) & set(split_groups["test"])):
            raise ValueError("Recording-round leakage detected across command evaluation splits.")
        models = {}
        validation_accuracy = {}
        results = {}
        for algorithm in ("SVM", "Random Forest"):
            model = build_classifier(algorithm, "voice", len(train_idx), vectors.shape[1])
            model.fit(vectors[train_idx], labels[train_idx])
            validation_accuracy[algorithm] = float(accuracy_score(
                labels[validation_idx], model.predict(vectors[validation_idx]),
            ))
            test_prediction = model.predict(vectors[test_idx])
            results[algorithm] = {
                "validation_accuracy": round(validation_accuracy[algorithm], 4),
                **_classification_metrics(labels[test_idx], test_prediction, command_classes),
            }
            models[algorithm] = model
            all_predictions[algorithm].extend(str(value) for value in test_prediction)
        selected = max(("SVM", "Random Forest"),
                       key=lambda name: (validation_accuracy[name], name == "SVM"))
        final_model = build_classifier(selected, "voice", len(vectors), vectors.shape[1])
        final_model.fit(vectors, labels)
        identities_bundle[identity] = {
            "models": models,
            "selected": selected,
            "model": final_model,
            "confidence_threshold": ISOLATED_COMMAND_CONFIDENCE_THRESHOLD,
        }
        per_identity_report[identity] = {
            "recordings": len(rows),
            "counts": dict(Counter(labels.tolist())),
            "recording_round_counts": len(set(groups.tolist())),
            "split_counts": {name: int(len(indices)) for name, indices in (
                ("train", train_idx), ("validation", validation_idx), ("test", test_idx),
            )},
            "split_recording_rounds": split_groups,
            "selected_by_validation_accuracy": selected,
            "algorithms": results,
        }
        total_source_verified += sum(row.get("speaker_verified") is True for row in rows)
        all_actual.extend(str(value) for value in labels[test_idx])

    overall = {
        algorithm: _classification_metrics(
            np.asarray(all_actual), np.asarray(all_predictions[algorithm]), command_classes,
        )
        for algorithm in ("SVM", "Random Forest")
    }

    report = {
        "format": ACADEMIC_COMMAND_FORMAT,
        "academic_demo_only": True,
        "evaluation_status": "ROUND_GROUPED_EXPLORATORY",
        "identity_scope": list(OFFICIAL_TEAM_IDENTITIES),
        "command_classes": command_classes,
        "dataset_source": "data/commands_demo only",
        "recordings_included": len(samples),
        "speaker_verified_source_records": total_source_verified,
        "owner_review_attestation": dict(owner_review_attestation),
        "split_method": "Existing per-identity recording_round groups; group-disjoint train/validation/test.",
        "independent_session_testing": False,
        "selection_method": "SVM versus Random Forest selected by validation accuracy only; held-out test is not used for selection.",
        "threshold": ISOLATED_COMMAND_CONFIDENCE_THRESHOLD,
        "threshold_note": (f"Fixed runtime rejection threshold {ISOLATED_COMMAND_CONFIDENCE_THRESHOLD}; "
                           "not calibrated from these held-out results and not production security evidence."),
        "limitations": [
            "Owner-reviewed Simple Demo labels are not protected-system speaker verification.",
            "Recording-round groups are metadata groups and are not independently verified recording sessions.",
            "Results are exploratory for these recordings; they do not establish new-session or production security performance.",
        ],
        "per_identity": per_identity_report,
        "overall_grouped_holdout": overall,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    bundle = {
        "format": ACADEMIC_COMMAND_BUNDLE_FORMAT,
        "academic_demo_only": True,
        "dataset_source": "Team Isolated Commands",
        "command_words": dict(ISOLATED_COMMAND_WORDS),
        "classes": command_classes,
        "identities": identities_bundle,
    }
    return bundle, report


def save_academic_command_models(bundle: dict, report: dict, *, output_dir: str | Path) -> Path:
    """Create a new academic-only artifact run; refuse any overwrite or other root."""
    import joblib

    target = Path(output_dir).resolve()
    allowed_root = (ARTIFACTS / "academic_demo" / "commands").resolve()
    if not target.is_relative_to(allowed_root) or target == allowed_root:
        raise ValueError("Academic command artifacts must be saved in a new run under artifacts/academic_demo/commands.")
    if target.exists():
        raise FileExistsError("Academic command run already exists; refusing to overwrite it.")
    if (bundle.get("academic_demo_only") is not True
            or set(bundle.get("identities", {})) != set(OFFICIAL_TEAM_IDENTITIES)
            or report.get("academic_demo_only") is not True
            or set(report.get("identity_scope", [])) != set(OFFICIAL_TEAM_IDENTITIES)):
        raise ValueError("Academic command bundle identity-scope validation failed.")
    target.mkdir(parents=True, exist_ok=False)
    try:
        joblib.dump(bundle, target / "command_bundle.joblib")
        (target / "academic_command_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    except Exception:
        # Preserve any partial run for inspection; never delete user data automatically.
        raise
    return target
