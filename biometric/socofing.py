"""SOCOFing fingerprint-pair verification with subject-disjoint evaluation.

Altered images are synthetic transformations of a Real fingerprint, not new
finger captures. SOCOFing identities are isolated from Team and RAVDESS IDs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .features import fingerprint_signature
from .store import ARTIFACTS

SOCOFING_ROOT = ARTIFACTS.parent / "datasets" / "SOCOFing"
FINGERPRINT_ARTIFACTS = ARTIFACTS / "fingerprint"
SMOKE_RUNS = FINGERPRINT_ARTIFACTS / "smoke_runs"
FULL_RUNS = FINGERPRINT_ARTIFACTS / "full_runs"

_REAL_PATTERN = re.compile(
    r"^(?P<subject>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_"
    r"(?P<finger>thumb|index|middle|ring|little)_finger\.BMP$", re.IGNORECASE
)
_ALTERED_PATTERN = re.compile(
    r"^(?P<subject>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_"
    r"(?P<finger>thumb|index|middle|ring|little)_finger_"
    r"(?P<operation>CR|Obl|Zcut)\.BMP$", re.IGNORECASE
)
_SEVERITIES = {"altered-easy": "Easy", "altered-medium": "Medium", "altered-hard": "Hard"}
PAIR_FEATURE_NAMES = (
    "hog_cosine", "hog_l2_mean", "hog_abs_mean", "hog_abs_std", "hog_abs_p90",
    "lbp_cosine", "lbp_chi_square", "lbp_intersection",
    "quality_abs_mean", "quality_abs_max", "quality_mean",
)


class SOCOFingDatasetError(ValueError):
    """SOCOFing files cannot be safely matched or evaluated."""


@dataclass(frozen=True)
class SOCOFingFile:
    path: Path
    subject_id: str
    gender: str
    hand: str
    finger: str
    identity_key: str
    kind: str
    operation: str | None = None
    severity: str | None = None


@dataclass(frozen=True)
class SOCOFingIdentity:
    identity_key: str
    subject_id: str
    gender: str
    hand: str
    finger: str
    real: SOCOFingFile
    altered: tuple[SOCOFingFile, ...]


@dataclass(frozen=True)
class SOCOFingIndex:
    root: Path
    identities: dict[str, SOCOFingIdentity]
    subjects: tuple[str, ...]
    summary: dict


@dataclass(frozen=True)
class PairRow:
    left_path: Path
    right_path: Path
    label: int
    left_identity: str
    right_identity: str
    subject_ids: frozenset[str]
    partition: str
    severity: str | None
    operation: str | None


def parse_socofing_filename(path: str | Path) -> SOCOFingFile:
    """Parse SOCOFing metadata and alteration difficulty from its path."""
    path = Path(path)
    real_match = _REAL_PATTERN.fullmatch(path.name)
    altered_match = _ALTERED_PATTERN.fullmatch(path.name)
    match = real_match or altered_match
    if not match:
        raise SOCOFingDatasetError(f"Unexpected SOCOFing BMP filename: {path.name}")
    subject_id = str(int(match.group("subject")))
    gender = match.group("gender").upper()
    hand = match.group("hand").title()
    finger = match.group("finger").lower()
    identity_key = f"{subject_id}__{hand}__{finger}"
    altered_parts = [part.lower() for part in path.parts if part.lower() in _SEVERITIES]
    if altered_match:
        if not altered_parts:
            raise SOCOFingDatasetError(
                f"Altered image lacks an Altered-Easy/Medium/Hard folder: {path}"
            )
        severity = _SEVERITIES[altered_parts[-1]]
        operation = altered_match.group("operation")
        operation = {"cr": "CR", "obl": "Obl", "zcut": "Zcut"}[operation.lower()]
        return SOCOFingFile(path, subject_id, gender, hand, finger, identity_key,
                            "altered", operation, severity)
    if altered_parts:
        raise SOCOFingDatasetError(f"An Altered image is missing its operation suffix: {path}")
    return SOCOFingFile(path, subject_id, gender, hand, finger, identity_key, "real")


def index_socofing(root: str | Path = SOCOFING_ROOT) -> SOCOFingIndex:
    """Index original prints and match every altered file to its exact source print."""
    root = Path(root)
    real_root, altered_root = root / "Real", root / "Altered"
    if not real_root.is_dir():
        raise SOCOFingDatasetError(f"SOCOFing Real/ folder not found: {real_root}")
    if not altered_root.is_dir():
        raise SOCOFingDatasetError(
            f"SOCOFing Altered/ folder is missing: {altered_root}. "
            "Provide the official Altered-Easy, Altered-Medium, and Altered-Hard images "
            "before claiming a valid verification evaluation."
        )

    originals: dict[str, SOCOFingFile] = {}
    altered: dict[str, list[SOCOFingFile]] = defaultdict(list)
    subject_gender: dict[str, str] = {}
    for path in sorted(real_root.rglob("*.BMP")):
        record = parse_socofing_filename(path)
        if record.kind != "real":
            raise SOCOFingDatasetError(f"Altered-style filename found under Real/: {path.name}")
        if record.identity_key in originals:
            raise SOCOFingDatasetError(f"Duplicate Real fingerprint identity: {record.identity_key}")
        known_gender = subject_gender.setdefault(record.subject_id, record.gender)
        if known_gender != record.gender:
            raise SOCOFingDatasetError(f"Inconsistent gender metadata for subject {record.subject_id}")
        originals[record.identity_key] = record

    for path in sorted(altered_root.rglob("*.BMP")):
        record = parse_socofing_filename(path)
        if record.kind != "altered":
            raise SOCOFingDatasetError(f"Original-style filename found under Altered/: {path.name}")
        if record.identity_key not in originals:
            raise SOCOFingDatasetError(
                f"Altered fingerprint has no exact Real match: {path.relative_to(root)}"
            )
        original = originals[record.identity_key]
        if (record.subject_id, record.gender, record.hand, record.finger) != (
                original.subject_id, original.gender, original.hand, original.finger):
            raise SOCOFingDatasetError(f"Altered metadata conflicts with Real identity: {path.name}")
        altered[record.identity_key].append(record)

    if not originals:
        raise SOCOFingDatasetError(f"No valid SOCOFing Real BMP files found under {real_root}")
    if not altered:
        raise SOCOFingDatasetError(
            "No SOCOFing Altered BMP files were found. Genuine verification pairs cannot be "
            "built from one original image per fingerprint identity."
        )

    identities = {
        key: SOCOFingIdentity(key, record.subject_id, record.gender, record.hand,
                              record.finger, record, tuple(sorted(altered.get(key, []),
                                                                  key=lambda x: str(x.path))))
        for key, record in originals.items()
    }
    altered_counts = Counter(item.severity for values in altered.values() for item in values)
    operation_counts = Counter(item.operation for values in altered.values() for item in values)
    summary = {
        "real_images": len(originals),
        "altered_images": sum(map(len, altered.values())),
        "subjects": len(subject_gender),
        "fingerprint_identities": len(identities),
        "identities_with_altered": len(altered),
        "unmatched_altered": 0,
        "difficulty_counts": dict(sorted(altered_counts.items())),
        "operation_counts": dict(sorted(operation_counts.items())),
        "altered_are_synthetic_variations": True,
    }
    return SOCOFingIndex(root, identities, tuple(sorted(subject_gender, key=int)), summary)


def split_subjects(subjects, *, random_state: int = 42,
                   train_fraction: float = 0.6, validation_fraction: float = 0.2,
                   test_fraction: float = 0.2) -> dict[str, list[str]]:
    """Partition whole subjects before generating pairs to prevent identity leakage."""
    subjects = sorted({str(int(s)) for s in subjects}, key=int)
    if len(subjects) < 5:
        raise ValueError("At least five distinct subjects are needed for train/validation/test splits.")
    if min(train_fraction, validation_fraction, test_fraction) <= 0 or not np.isclose(
            train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("Train, validation, and test fractions must be positive and sum to 1.")
    trainval, test = train_test_split(subjects, test_size=test_fraction,
                                      random_state=random_state, shuffle=True)
    validation_ratio = validation_fraction / (train_fraction + validation_fraction)
    train, validation = train_test_split(trainval, test_size=validation_ratio,
                                         random_state=random_state + 1, shuffle=True)
    return {"train": sorted(train, key=int), "validation": sorted(validation, key=int),
            "test": sorted(test, key=int)}


def build_pair_rows(index: SOCOFingIndex,
                    subject_splits: dict[str, list[str]]) -> dict[str, list[PairRow]]:
    """Build balanced genuine/impostor pairs entirely inside each subject partition."""
    all_subjects = set(index.subjects)
    seen = [set(map(str, subject_splits.get(name, [])))
            for name in ("train", "validation", "test")]
    if any(a & b for i, a in enumerate(seen) for b in seen[i + 1:]):
        raise ValueError("A subject appears in more than one partition")
    if set.union(*seen) != all_subjects:
        raise ValueError("Every indexed subject must belong to exactly one split")

    rows = {name: [] for name in ("train", "validation", "test")}
    for partition, subject_ids in zip(rows, seen):
        by_subject: dict[str, list[SOCOFingIdentity]] = defaultdict(list)
        for identity in index.identities.values():
            if identity.subject_id in subject_ids and identity.altered:
                by_subject[identity.subject_id].append(identity)
        for subject in sorted(by_subject, key=int):
            identities = sorted(by_subject[subject], key=lambda x: x.identity_key)
            for identity_idx, identity in enumerate(identities):
                same_subject_alternatives = [item for item in identities
                                             if item.identity_key != identity.identity_key]
                cross_subject_alternatives = [candidate for other_subject, values in by_subject.items()
                                              if other_subject != subject for candidate in values]
                if not same_subject_alternatives and not cross_subject_alternatives:
                    raise ValueError(
                        f"Subject {subject} has no second fingerprint identity for impostor pairs."
                    )
                for version_idx, altered_file in enumerate(identity.altered):
                    rows[partition].append(PairRow(
                        altered_file.path, identity.real.path, 1,
                        identity.identity_key, identity.identity_key,
                        frozenset([subject]), partition, altered_file.severity,
                        altered_file.operation,
                    ))
                    if cross_subject_alternatives and version_idx % 2:
                        alternatives = cross_subject_alternatives
                    else:
                        alternatives = same_subject_alternatives or cross_subject_alternatives
                    donor = alternatives[(identity_idx + version_idx) % len(alternatives)]
                    rows[partition].append(PairRow(
                        altered_file.path, donor.real.path, 0,
                        identity.identity_key, donor.identity_key,
                        frozenset([subject, donor.subject_id]), partition,
                        altered_file.severity, altered_file.operation,
                    ))
    for partition, pairs in rows.items():
        allowed = seen[("train", "validation", "test").index(partition)]
        if not pairs or any(not pair.subject_ids <= allowed for pair in pairs):
            raise ValueError(f"Could not create subject-disjoint genuine/impostor pairs for {partition}.")
    return rows


def pairwise_features(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> np.ndarray:
    """Create compact comparison features from two handcrafted fingerprint signatures."""
    left_descriptor = np.asarray(left["descriptor"], dtype=np.float32)
    right_descriptor = np.asarray(right["descriptor"], dtype=np.float32)
    left_quality = np.asarray(left["quality"], dtype=np.float32)
    right_quality = np.asarray(right["quality"], dtype=np.float32)
    if left_descriptor.shape != right_descriptor.shape or left_descriptor.size <= 10:
        raise ValueError("Fingerprint signatures must have matching HOG/LBP dimensions.")
    if left_quality.shape != right_quality.shape or left_quality.size == 0:
        raise ValueError("Fingerprint image-quality feature dimensions do not match.")
    hog_left, hog_right = left_descriptor[:-10], right_descriptor[:-10]
    lbp_left, lbp_right = left_descriptor[-10:], right_descriptor[-10:]
    hog_delta = np.abs(hog_left - hog_right)
    hog_cosine = float(np.dot(hog_left, hog_right) /
                       max(float(np.linalg.norm(hog_left) * np.linalg.norm(hog_right)), 1e-12))
    lbp_cosine = float(np.dot(lbp_left, lbp_right) /
                       max(float(np.linalg.norm(lbp_left) * np.linalg.norm(lbp_right)), 1e-12))
    lbp_chi_square = float(0.5 * np.sum((lbp_left - lbp_right) ** 2 /
                                       (lbp_left + lbp_right + 1e-8)))
    quality_delta = np.abs(left_quality - right_quality)
    values = np.asarray([
        hog_cosine,
        float(np.sqrt(np.mean((hog_left - hog_right) ** 2))),
        float(hog_delta.mean()), float(hog_delta.std()), float(np.quantile(hog_delta, 0.90)),
        lbp_cosine, lbp_chi_square,
        float(np.minimum(lbp_left, lbp_right).sum()),
        float(quality_delta.mean()), float(quality_delta.max()),
        float((left_quality.mean() + right_quality.mean()) / 2.0),
    ], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("Fingerprint pair produced non-finite comparison features.")
    return values


def _metric_dict(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    prediction = (scores >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(labels, prediction)), 4),
        "precision": round(float(precision_score(labels, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, prediction, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, prediction, zero_division=0)), 4),
        "far": round(float(fp / max(fp + tn, 1)), 4),
        "frr": round(float(fn / max(fn + tp, 1)), 4),
        "tar": round(float(tp / max(tp + fn, 1)), 4),
        "tnr": round(float(tn / max(tn + fp, 1)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "genuine_pairs": int(tp + fn), "impostor_pairs": int(tn + fp),
        "test_pairs": int(len(labels)),
    }


def _choose_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    unique = np.unique(np.r_[scores, np.min(scores) - 1e-6, np.max(scores) + 1e-6])
    candidates = np.r_[unique[:-1], (unique[:-1] + unique[1:]) / 2.0, unique[-1]]
    best_threshold, best_objective = float(candidates[0]), -1.0
    for threshold in candidates:
        predicted = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        tar = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        far = fp / max(fp + tn, 1)
        objective = 0.5 * (tar + tnr) - 0.03 * far
        if objective > best_objective + 1e-10 or (
                abs(objective - best_objective) <= 1e-10 and threshold > best_threshold):
            best_threshold, best_objective = float(threshold), float(objective)
    return best_threshold, best_objective


def _scores(model, algorithm: str, values: np.ndarray) -> np.ndarray:
    if algorithm == "SVM":
        return np.asarray(model.decision_function(values), dtype=np.float64).reshape(-1)
    class_index = list(model.classes_).index(1)
    return np.asarray(model.predict_proba(values)[:, class_index], dtype=np.float64)


def train_pairwise_models(pair_features_by_split: dict[str, np.ndarray],
                          labels_by_split: dict[str, np.ndarray], *,
                          output_dir: str | Path,
                          run_metadata: dict | None = None) -> tuple[dict, dict]:
    """Fit two traditional classifiers, tune thresholds on validation, test once."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite fingerprint artifacts: {output_dir}")
    for part in ("train", "validation", "test"):
        x, y = pair_features_by_split[part], labels_by_split[part]
        if x.ndim != 2 or len(x) != len(y) or len(np.unique(y)) != 2:
            raise ValueError(f"{part} pair data must contain both pair labels and equal feature/label counts.")

    models = {
        "SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, class_weight="balanced", dual="auto",
                      random_state=42, max_iter=10000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=18, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        ),
    }
    thresholds, metrics, objectives = {}, {}, {}
    for name, model in models.items():
        model.fit(pair_features_by_split["train"], labels_by_split["train"])
        validation_scores = _scores(model, name, pair_features_by_split["validation"])
        threshold, objective = _choose_threshold(
            labels_by_split["validation"], validation_scores
        )
        test_scores = _scores(model, name, pair_features_by_split["test"])
        thresholds[name] = float(threshold)
        objectives[name] = round(float(objective), 6)
        metrics[name] = _metric_dict(labels_by_split["test"], test_scores, threshold)

    bundle = {
        "dataset_source": "SOCOFing",
        "models": models,
        "thresholds": thresholds,
        "threshold_objectives": objectives,
        "feature_version": "hog_lbp_quality_pair_v1",
        "feature_names": list(PAIR_FEATURE_NAMES),
        "score_types": {"SVM": "linear SVM decision margin", "Random Forest": "positive-class probability"},
        "classes": [0, 1],
    }
    report = {
        "dataset_source": "SOCOFing",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": ["SVM", "Random Forest"],
        "thresholds": thresholds,
        "threshold_objectives": objectives,
        "threshold_source": "Validation pairs only; test pairs are never used to select thresholds.",
        "preprocessing": "OpenCV grayscale + CLAHE; existing HOG/LBP descriptors; deterministic image-quality indicators. StandardScaler is inside the SVM pipeline and is fit on training pairs only.",
        "pair_feature_names": list(PAIR_FEATURE_NAMES),
        "metrics": metrics,
        "pair_counts": {name: int(len(pair_features_by_split[name]))
                         for name in ("train", "validation", "test")},
        "positive_negative_balance": {
            name: {"genuine": int(np.sum(labels_by_split[name] == 1)),
                   "impostor": int(np.sum(labels_by_split[name] == 0))}
            for name in ("train", "validation", "test")
        },
        **(run_metadata or {}),
        "caution": "SOCOFing Altered-Easy/Medium/Hard images are synthetic transformations, not independent fingerprint captures. Test subjects are disjoint from training and validation subjects; metrics describe this dataset only and are not hardware or real-world security results.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "models.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return bundle, report


def _new_run_dir(*, smoke: bool) -> Path:
    parent = SMOKE_RUNS if smoke else FULL_RUNS
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
    target = parent / stamp
    suffix = 1
    while target.exists():
        target = parent / f"{stamp}_{suffix:02d}"
        suffix += 1
    target.mkdir()
    return target


def latest_socofing_artifacts(*, smoke: bool = False) -> Path | None:
    parent = SMOKE_RUNS if smoke else FULL_RUNS
    runs = sorted((path for path in parent.glob("run_*")
                   if (path / "models.joblib").is_file()
                   and (path / "metrics.json").is_file()), key=lambda x: x.name)
    return runs[-1] if runs else None


def load_socofing_bundle(artifact_dir: str | Path | None = None) -> dict | None:
    path = Path(artifact_dir) if artifact_dir else latest_socofing_artifacts()
    model_file = path / "models.joblib" if path else None
    return joblib.load(model_file) if model_file and model_file.is_file() else None


def load_socofing_metrics(artifact_dir: str | Path | None = None) -> dict | None:
    path = Path(artifact_dir) if artifact_dir else latest_socofing_artifacts()
    metrics_file = path / "metrics.json" if path else None
    return json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file and metrics_file.is_file() else None


def _subset_index(index: SOCOFingIndex, subjects: set[str]) -> SOCOFingIndex:
    selected = {key: row for key, row in index.identities.items()
                if row.subject_id in subjects}
    return SOCOFingIndex(index.root, selected, tuple(sorted(subjects, key=int)), index.summary)


def _pair_matrices(pair_rows: dict[str, list[PairRow]],
                   signatures: dict[Path, dict[str, np.ndarray]]):
    x, y = {}, {}
    for partition, rows in pair_rows.items():
        x[partition] = np.stack([pairwise_features(signatures[row.left_path],
                                                    signatures[row.right_path])
                                 for row in rows])
        y[partition] = np.asarray([row.label for row in rows], dtype=np.int32)
    return x, y


def run_socofing_experiment(*, root: str | Path = SOCOFING_ROOT,
                            output_dir: str | Path | None = None,
                            max_subjects: int | None = None,
                            smoke: bool = False,
                            progress_callback: Callable[[int, int], None] | None = None):
    """Extract local SOCOFing features, create subject-safe pairs, and train SVM/RF."""
    index = index_socofing(root)
    selected_subjects = list(index.subjects)
    if max_subjects is not None:
        if max_subjects < 5:
            raise ValueError("A smoke run needs at least five subjects for all three partitions.")
        if max_subjects < len(selected_subjects):
            positions = np.linspace(0, len(selected_subjects) - 1,
                                    num=max_subjects, dtype=int)
            selected_subjects = [selected_subjects[i] for i in positions]
    index = _subset_index(index, set(selected_subjects))
    splits = split_subjects(index.subjects)
    pairs = build_pair_rows(index, splits)
    unique_paths = sorted({path for values in pairs.values() for pair in values
                           for path in (pair.left_path, pair.right_path)}, key=str)
    signatures = {}
    total = len(unique_paths)
    for number, path in enumerate(unique_paths, start=1):
        try:
            signatures[path] = fingerprint_signature(path)
        except (OSError, ValueError) as exc:
            raise SOCOFingDatasetError(f"Could not extract fingerprint features from {path}: {exc}") from exc
        if progress_callback and (number == total or number % 250 == 0):
            progress_callback(number, total)
    x, y = _pair_matrices(pairs, signatures)
    pair_counts = Counter(pair.partition for values in pairs.values() for pair in values)
    split_subject_ids = {name: list(ids) for name, ids in splits.items()}
    used_subjects = set.union(*(set(values) for values in splits.values()))
    selected_identities = [identity for identity in index.identities.values()
                           if identity.subject_id in used_subjects]
    difficulty_counts = Counter(
        altered.severity for identity in selected_identities for altered in identity.altered
    )
    cross_subject_impostors = {
        name: sum(pair.label == 0 and len(pair.subject_ids) > 1 for pair in rows)
        for name, rows in pairs.items()
    }
    metadata = {
        "smoke_test": bool(smoke),
        "dataset_inventory": index.summary,
        "subject_disjoint": True,
        "partition_unit": "subject_id",
        "split_subject_ids": split_subject_ids,
        "pair_counts": dict(pair_counts),
        "fingerprint_identity_count": len(selected_identities),
        "subject_count": len(index.subjects),
        "real_images_used": len(selected_identities),
        "altered_images_used": sum(len(item.altered) for item in selected_identities),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "cross_subject_impostor_pairs": cross_subject_impostors,
        "synthetic_alterations_are_independent_captures": False,
    }
    target = Path(output_dir) if output_dir is not None else _new_run_dir(smoke=smoke)
    return train_pairwise_models(x, y, output_dir=target, run_metadata=metadata)


def matching_scores(model_bundle: dict, features: np.ndarray, algorithm: str) -> np.ndarray:
    """Return raw pairwise scores for one or more rows with one model call."""
    if algorithm not in model_bundle.get("models", {}):
        raise ValueError(f"No saved {algorithm} fingerprint model is available.")
    values=np.asarray(features,dtype=np.float32)
    if values.ndim==1: values=values.reshape(1,-1)
    if values.ndim!=2 or len(values)==0 or not np.all(np.isfinite(values)):
        raise ValueError("Fingerprint pair features must be a nonempty finite matrix.")
    scores=_scores(model_bundle["models"][algorithm],algorithm,values)
    if len(scores)!=len(values) or not np.all(np.isfinite(scores)):
        raise ValueError("Fingerprint matcher returned invalid scores.")
    return scores


def matching_score(model_bundle: dict, features: np.ndarray, algorithm: str) -> dict:
    """Score one image pair using the selected saved model and validation threshold."""
    score=float(matching_scores(model_bundle,features,algorithm)[0])
    threshold = float(model_bundle["thresholds"][algorithm])
    if algorithm == "SVM":
        display_score = 100.0 / (1.0 + np.exp(-np.clip(score, -50, 50)))
        display_threshold = 100.0 / (1.0 + np.exp(-np.clip(threshold, -50, 50)))
    else:
        display_score, display_threshold = score * 100.0, threshold * 100.0
    return {"score": round(float(display_score), 2),
            "threshold": round(float(display_threshold), 2),
            "accepted": bool(score >= threshold), "raw_score": score,
            "raw_threshold": threshold, "algorithm": algorithm}


def verify_socofing_upload(model_bundle: dict, index: SOCOFingIndex,
                           claimed_identity: str, image_bytes: bytes,
                           *, algorithm: str = "SVM") -> dict:
    """Compare an uploaded image with the claimed identity's Real SOCOFing template."""
    if claimed_identity not in index.identities:
        raise ValueError("Claimed SOCOFing fingerprint identity is not in the indexed dataset.")
    if not image_bytes:
        raise ValueError("Upload a fingerprint image to verify the claim.")
    template = fingerprint_signature(index.identities[claimed_identity].real.path)
    query = fingerprint_signature(image_bytes)
    pair = pairwise_features(query, template)
    result = matching_score(model_bundle, pair, algorithm)
    result.update({"claimed_identity": claimed_identity,
                   "mode": "SOCOFing demonstration",
                   "verified": result["accepted"],
                   "reference_kind": "SOCOFing Real original"})
    return result
