"""Optional isolated-word traditional ML commands, guarded by verified identity."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from .features import voice_features
from .store import (
    ARTIFACTS, COMMAND_WORDS, ISOLATED_COMMAND_WORDS,
    command_samples, isolated_command_samples, list_users,
    isolated_command_metadata,
    isolated_command_sample_approved,
)
from .trainer import build_classifier

# Demonstration-only role-based action permissions (no actual OS/security actions).
PERMISSIONS = {
    "Admin": set(COMMAND_WORDS),
    "Staff": {"VIEW_REPORT", "LOCK_SESSION"},
    "Guest": {"VIEW_REPORT"},
}
ISOLATED_COMMAND_CONFIDENCE_THRESHOLD = 0.55


def authorize_command(command: str, role: str, *, identity_verified: bool) -> dict:
    """Return a user-facing decision; command recognition never grants identity."""
    if not identity_verified:
        return {"accepted": False, "reason": "Active full identity verification is required."}
    if command not in COMMAND_WORDS:
        return {"accepted": False, "reason": "The recognized command is unknown."}
    allowed = PERMISSIONS.get(role)
    if allowed is None:
        return {"accepted": False, "reason": "The identity has no recognized role."}
    if command not in allowed:
        return {"accepted": False, "reason": f"Role {role} is not allowed to run {command}."}
    return {"accepted": True, "reason": f"Role {role} is allowed to run {command}."}


def command_run_dirs():
    parent = ARTIFACTS / "command_runs"
    return sorted((path for path in parent.glob("run_*")
                   if (path / "command_model.joblib").is_file()
                   and (path / "command_metrics.json").is_file()),
                  key=lambda path: path.name)


def latest_command_artifacts():
    runs = command_run_dirs()
    if runs:
        return runs[-1]
    legacy = ARTIFACTS / "command_model.joblib"
    return ARTIFACTS if legacy.is_file() else None


def train_commands(artifact_dir=None):
    records = command_samples()
    labels = []
    vectors = []
    bad = []
    for label, path in records:
        try:
            vectors.append(voice_features(path))
            labels.append(label)
        except ValueError as e:
            bad.append(f"{path.name}: {e}")
    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 4:
        raise ValueError("Record at least FOUR clean samples of EACH of at least TWO commands. "
                         f"Current: {dict(counts)}")
    X, y = np.stack(vectors), np.array(labels)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=44, stratify=y
    )
    rows = []
    for algorithm in ("SVM", "Random Forest"):
        model = build_classifier(algorithm, "voice", len(train_idx), X.shape[1])
        model.fit(X[train_idx], y[train_idx])
        prediction = model.predict(X[test_idx])
        names = sorted(counts)
        rows.append({"model": algorithm,
                     "holdout_accuracy": round(float(accuracy_score(y[test_idx], prediction)), 4),
                     "classes": names,
                     "confusion_matrix": confusion_matrix(y[test_idx], prediction, labels=names).tolist()})
    # Production demo model trained on all samples; metrics above are from held-out models.
    final_model = build_classifier("SVM", "voice", len(X), X.shape[1])
    final_model.fit(X, y)
    if artifact_dir is None:
        parent = ARTIFACTS / "command_runs"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = parent / f"run_{stamp}"
        suffix = 1
        while output_dir.exists():
            output_dir = parent / f"run_{stamp}_{suffix:02d}"
            suffix += 1
    else:
        output_dir = Path(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(final_model, output_dir / "command_model.joblib")
    report = {"trained_at_utc": datetime.now(timezone.utc).isoformat(),
              "counts": dict(counts), "results": rows, "excluded": bad,
              "note": "Holdout metrics use models fit on training split. Deployed demo SVM is retrained on all data."}
    (output_dir / "command_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def load_command_model(artifact_dir=None):
    if artifact_dir is not None:
        path = Path(artifact_dir) / "command_model.joblib"
    else:
        artifacts = latest_command_artifacts()
        path = artifacts / "command_model.joblib" if artifacts else None
    return joblib.load(path) if path is not None and path.exists() else None


def recognize_command(audio_bytes, model=None):
    if model is None:
        model = load_command_model()
    if model is None:
        raise ValueError("Train the command model first")
    probs = model.predict_proba(voice_features(audio_bytes).reshape(1, -1))[0]
    idx = int(np.argmax(probs))
    command = str(model.classes_[idx])
    return {"command": command, "confidence": round(float(probs[idx]), 4),
            "accepted": bool(float(probs[idx]) >= 0.55)}


def isolated_command_run_dirs():
    parent = ARTIFACTS / "isolated_command_runs"
    return sorted((path for path in parent.glob("run_*")
                   if (path / "isolated_command_bundle.joblib").is_file()
                   and (path / "isolated_command_metrics.json").is_file()),
                  key=lambda path: path.name)


def latest_isolated_command_artifacts():
    runs = isolated_command_run_dirs()
    return runs[-1] if runs else None


def load_isolated_command_bundle(artifact_dir=None):
    if artifact_dir is None:
        artifact_dir = latest_isolated_command_artifacts()
    path = Path(artifact_dir) / "isolated_command_bundle.joblib" if artifact_dir else None
    return joblib.load(path) if path is not None and path.is_file() else None


def _isolated_split(labels: np.ndarray, groups: np.ndarray):
    """Find deterministic group-disjoint partitions containing every word class."""
    classes = len(np.unique(labels))
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("Need at least three independent recording sessions per identity for train/validation/test.")
    for command in np.unique(labels):
        if len(set(groups[labels == command])) < 3:
            raise ValueError(f"Command {command} must appear in at least three separate recording sessions.")
    indices = np.arange(len(labels))
    for seed in range(71, 2071):
        outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        train_validation, test = next(outer.split(indices, labels, groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
        train_rel, validation_rel = next(inner.split(
            train_validation, labels[train_validation], groups[train_validation]
        ))
        train, validation = train_validation[train_rel], train_validation[validation_rel]
        if all(set(labels[part]) == set(np.unique(labels))
               for part in (train, validation, test)):
            return train, validation, test
    raise ValueError("Could not create group-disjoint splits with every command represented; collect more sessions.")


def isolated_command_training_readiness(users=None, records=None) -> dict:
    """Explain whether all owners have enough reviewed data for grouped evaluation."""
    users = users if users is not None else list_users()
    records = records if records is not None else isolated_command_samples()
    by_identity = {person: [] for person in users}
    rejected = 0
    seen_hashes = set()
    for label, path in records:
        if (path.parent.name not in by_identity
                or label not in ISOLATED_COMMAND_WORDS
                or not isolated_command_sample_approved(label, path)):
            rejected += 1
            continue
        meta = isolated_command_metadata(path)
        group = meta.get("collection_session_id")
        digest = meta.get("audio_sha256")
        if not group or (digest and digest in seen_hashes):
            rejected += 1
            continue
        if digest:
            seen_hashes.add(digest)
        by_identity[path.parent.name].append((label, str(group)))
    missing = {}
    split_errors = {}
    for person in users:
        counts = Counter(label for label, _ in by_identity[person])
        deficits = {label: max(0, 5 - counts.get(label, 0))
                    for label in ISOLATED_COMMAND_WORDS
                    if counts.get(label, 0) < 5}
        if deficits:
            missing[person] = deficits
            continue
        labels = np.asarray([label for label, _ in by_identity[person]])
        groups = np.asarray([group for _, group in by_identity[person]])
        try:
            _isolated_split(labels, groups)
        except ValueError as exc:
            split_errors[person] = str(exc)
    ready = bool(users) and not missing and not split_errors
    return {"ready": ready, "missing": missing, "split_errors": split_errors,
            "excluded_recordings": rejected,
            "identities": sorted(users)}


def train_isolated_commands(artifact_dir=None):
    """Train separate one-word command models per registered, verified speaker.

    Legacy multiword samples and artifacts are intentionally never read here.
    Every identity must provide at least five recordings of each one-word action.
    """
    users = list_users()
    if not users:
        raise ValueError("Enroll registered Team identities before collecting commands.")
    records = isolated_command_samples()
    if not records:
        raise ValueError(
            "Record at least five isolated examples of each one-word command for each registered identity."
        )

    by_identity = {person: [] for person in users}
    excluded = []
    seen_audio_hashes = set()
    for label, path in records:
        owner = path.parent.name
        if owner not in by_identity:
            excluded.append({"path": path.name, "reason": "owner is not currently registered"})
            continue
        if label not in ISOLATED_COMMAND_WORDS:
            excluded.append({"path": path.name, "reason": "unknown isolated command label"})
            continue
        if not isolated_command_sample_approved(label, path):
            excluded.append({"path": path.name,
                             "reason": "missing Admin/owner word review, speaker verification, provenance, or intact audio hash"})
            continue
        try:
            vector = voice_features(path)
        except (ValueError, OSError) as exc:
            excluded.append({"path": path.name, "reason": str(exc)})
            continue
        metadata = isolated_command_metadata(path)
        audio_digest = metadata.get("audio_sha256")
        if audio_digest and audio_digest in seen_audio_hashes:
            excluded.append({"path": path.name,
                             "reason": "duplicate audio bytes cannot count as an independent recording"})
            continue
        if audio_digest:
            seen_audio_hashes.add(audio_digest)
        group = metadata.get("collection_session_id") or str(path.resolve())
        by_identity[owner].append((label, path, vector, group))

    expected_commands = set(ISOLATED_COMMAND_WORDS)
    for person in users:
        counts = Counter(label for label, _, _, _ in by_identity[person])
        missing = {command: counts.get(command, 0) for command in expected_commands
                   if counts.get(command, 0) < 5}
        if missing:
            raise ValueError(
                "Need at least five clean isolated recordings of each word for each registered identity; "
                f"{person} is missing/short on {missing}. No isolated model was saved."
            )

    classes = sorted(expected_commands)
    identities = {}
    report_by_identity = {}
    for person in sorted(users):
        rows = by_identity[person]
        labels = np.asarray([label for label, _, _, _ in rows])
        vectors = np.stack([vector for _, _, vector, _ in rows])
        groups = np.asarray([group for _, _, _, group in rows])
        train_idx, validation_idx, test_idx = _isolated_split(labels, groups)
        models = {}
        validation_accuracy = {}
        results = []
        for algorithm in ("SVM", "Random Forest"):
            model = build_classifier(algorithm, "voice", len(train_idx), vectors.shape[1])
            model.fit(vectors[train_idx], labels[train_idx])
            valid_prediction = model.predict(vectors[validation_idx])
            validation_accuracy[algorithm] = float(accuracy_score(
                labels[validation_idx], valid_prediction
            ))
            test_prediction = model.predict(vectors[test_idx])
            precision, recall, f1, support = precision_recall_fscore_support(
                labels[test_idx], test_prediction, labels=classes, zero_division=0,
            )
            results.append({
                "model": algorithm,
                "validation_accuracy": round(validation_accuracy[algorithm], 4),
                "test_accuracy": round(float(accuracy_score(labels[test_idx], test_prediction)), 4),
                "test_confusion_matrix": confusion_matrix(
                    labels[test_idx], test_prediction, labels=classes
                ).tolist(),
                "test_precision_macro": round(float(np.mean(precision)), 4),
                "test_recall_macro": round(float(np.mean(recall)), 4),
                "test_f1_macro": round(float(np.mean(f1)), 4),
                "per_command": {
                    command: {"precision": round(float(precision[i]), 4),
                              "recall": round(float(recall[i]), 4),
                              "f1": round(float(f1[i]), 4),
                              "support": int(support[i])}
                    for i, command in enumerate(classes)
                },
                "test_samples": int(len(test_idx)),
                "test_recording_sessions": int(len(set(groups[test_idx]))),
            })
            models[algorithm] = model

        selected = max(("SVM", "Random Forest"),
                       key=lambda algorithm: (validation_accuracy[algorithm],
                                              algorithm == "SVM"))
        final_model = build_classifier(selected, "voice", len(vectors), vectors.shape[1])
        final_model.fit(vectors, labels)
        identities[person] = {
            "models": models,
            "selected": selected,
            "model": final_model,
            "confidence_threshold": ISOLATED_COMMAND_CONFIDENCE_THRESHOLD,
        }
        report_by_identity[person] = {
            "counts": dict(Counter(labels)),
            "split_counts": {"train": int(len(train_idx)),
                             "validation": int(len(validation_idx)),
                             "test": int(len(test_idx))},
            "split_sessions": {"train": int(len(set(groups[train_idx]))),
                               "validation": int(len(set(groups[validation_idx]))),
                               "test": int(len(set(groups[test_idx])))},
            "selected": selected,
            "results": results,
            "threshold": ISOLATED_COMMAND_CONFIDENCE_THRESHOLD,
        }

    bundle = {
        "dataset_source": "Team Isolated Commands",
        "command_words": dict(ISOLATED_COMMAND_WORDS),
        "identities": identities,
        "classes": classes,
    }
    report = {
        "dataset_source": "Team Isolated Commands",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "per_identity": report_by_identity,
        "identities_included": sorted(report_by_identity),
        "recordings_included": int(sum(sum(metrics["counts"].values())
                                        for metrics in report_by_identity.values())),
        "evaluation_dataset_size": int(sum(
            row["test_samples"] for metrics in report_by_identity.values()
            for row in metrics["results"][:1]
        )),
        "excluded": excluded,
        "split_method": "GroupShuffleSplit by original collection_session_id; all clips from one recording session stay within one partition. Each partition contains all words.",
        "confidence_threshold_note": "0.55 fixed rejection guard; not a calibrated security threshold.",
        "legacy_phrase_data_used": False,
    }
    if artifact_dir is None:
        parent = ARTIFACTS / "isolated_command_runs"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
        output_dir = parent / stamp
        suffix = 1
        while output_dir.exists():
            output_dir = parent / f"{stamp}_{suffix:02d}"
            suffix += 1
    else:
        output_dir = Path(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, output_dir / "isolated_command_bundle.joblib")
    (output_dir / "isolated_command_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def recognize_isolated_command(audio_bytes, identity, bundle=None):
    """Recognize one protected word using only that verified identity's model."""
    if bundle is None:
        bundle = load_isolated_command_bundle()
    if bundle is None:
        raise ValueError("No isolated-word command model is trained.")
    if identity not in bundle.get("identities", {}):
        raise ValueError("No isolated-word command model exists for this verified identity.")
    if not audio_bytes:
        raise ValueError("Record one isolated command before recognition.")
    feature = voice_features(audio_bytes).reshape(1, -1)
    identity_model = bundle["identities"][identity]
    model = identity_model["model"]
    probabilities = model.predict_proba(feature)[0]
    index = int(np.argmax(probabilities))
    command = str(model.classes_[index])
    confidence = float(probabilities[index])
    return {
        "command": command,
        "spoken_word": ISOLATED_COMMAND_WORDS.get(command),
        "confidence": round(confidence, 4),
        "accepted": bool(command in ISOLATED_COMMAND_WORDS
                         and confidence >= identity_model["confidence_threshold"]),
        "identity": identity,
        "threshold": float(identity_model["confidence_threshold"]),
        "model": identity_model["selected"],
    }
