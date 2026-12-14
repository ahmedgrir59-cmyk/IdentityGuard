"""Local RAVDESS audio/video pairing and traditional-ML evaluation.

RAVDESS actor IDs are the identity labels. The emotion code is retained only
as metadata. This module reads only files already present on the local disk.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json

import cv2
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .features import face_features, voice_features
from .store import ARTIFACTS
from .trainer import (
    FusionEncoder,
    _evaluate_hierarchy,
    _train_branch,
)


AUDIO_ROOT = ARTIFACTS.parent / "datasets" / "RAVDESS" / "audio_speech"
VIDEO_ROOT = ARTIFACTS.parent / "datasets" / "RAVDESS" / "video_speech"
RAVDESS_ARTIFACTS = ARTIFACTS / "ravdess"
RAVDESS_FULL_RUNS = RAVDESS_ARTIFACTS / "full_runs"
RAVDESS_SMOKE_RUNS = RAVDESS_ARTIFACTS / "smoke_runs"
RAVDESS_UNIQUE_VOICE_RUNS = RAVDESS_ARTIFACTS / "unique_voice_runs"


def new_ravdess_run_dir(*, smoke: bool = False) -> Path:
    """Reserve a fresh run directory so a previous model/report is never replaced."""
    parent = RAVDESS_SMOKE_RUNS if smoke else RAVDESS_FULL_RUNS
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = parent / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = parent / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def latest_ravdess_artifacts() -> Path | None:
    """Return the newest completed full run, or the initial separated run folder."""
    runs = sorted(
        (path for path in RAVDESS_FULL_RUNS.glob("run_*")
         if (path / "models.joblib").is_file() and (path / "metrics.json").is_file()),
        key=lambda path: path.name,
    )
    if runs:
        return runs[-1]
    if (RAVDESS_ARTIFACTS / "models.joblib").is_file() and (RAVDESS_ARTIFACTS / "metrics.json").is_file():
        return RAVDESS_ARTIFACTS
    return None


@dataclass(frozen=True)
class RavdessFilename:
    modality: str
    vocal_channel: str
    emotion: str
    intensity: str
    statement: str
    repetition: str
    actor_id: str

    @property
    def identity(self) -> str:
        return f"actor_{self.actor_id}"

    @property
    def utterance_key(self) -> tuple[str, ...]:
        return (self.actor_id, self.vocal_channel, self.emotion, self.intensity,
                self.statement, self.repetition)

    @property
    def group_id(self) -> str:
        return "-".join((self.identity, self.vocal_channel, self.emotion,
                         self.intensity, self.statement, self.repetition))


def parse_ravdess_filename(path: str | Path) -> RavdessFilename:
    """Parse and validate the seven official RAVDESS filename fields."""
    file_path = Path(path)
    parts = file_path.stem.split("-")
    if len(parts) != 7 or any(len(part) != 2 or not part.isdigit() for part in parts):
        raise ValueError(f"Not an official seven-field RAVDESS filename: {file_path.name}")
    item = RavdessFilename(*parts)
    if item.modality not in {"01", "02", "03"}:
        raise ValueError(f"Unsupported RAVDESS modality in {file_path.name}")
    if item.vocal_channel not in {"01", "02"}:
        raise ValueError(f"Unsupported vocal channel in {file_path.name}")
    if item.emotion not in {f"{n:02d}" for n in range(1, 9)}:
        raise ValueError(f"Unsupported emotion code in {file_path.name}")
    if item.intensity not in {"01", "02"}:
        raise ValueError(f"Unsupported intensity code in {file_path.name}")
    if item.emotion == "01" and item.intensity != "01":
        raise ValueError(f"Neutral RAVDESS clips must use normal intensity: {file_path.name}")
    if item.statement not in {"01", "02"} or item.repetition not in {"01", "02"}:
        raise ValueError(f"Unsupported statement/repetition code in {file_path.name}")
    if not 1 <= int(item.actor_id) <= 24:
        raise ValueError(f"Actor code must be between 01 and 24: {file_path.name}")
    expected_ext = ".wav" if item.modality == "03" else ".mp4"
    if file_path.suffix.lower() != expected_ext:
        raise ValueError(f"Modality {item.modality} requires {expected_ext}: {file_path.name}")
    return item


def pair_ravdess_files(audio_root: str | Path = AUDIO_ROOT,
                       video_root: str | Path = VIDEO_ROOT) -> list[dict]:
    """Pair each video with its actor/utterance WAV, including both video modes."""
    audio_root, video_root = Path(audio_root), Path(video_root)
    if not audio_root.is_dir() or not video_root.is_dir():
        raise FileNotFoundError(f"RAVDESS audio/video folders not found: {audio_root}, {video_root}")

    audio_by_key: dict[tuple[str, ...], Path] = {}
    for audio_path in sorted(audio_root.rglob("*.wav")):
        parsed = parse_ravdess_filename(audio_path)
        if parsed.modality != "03" or parsed.vocal_channel != "01":
            continue
        if audio_path.parent.name != f"Actor_{parsed.actor_id}":
            raise ValueError(f"Actor directory disagrees with filename: {audio_path}")
        if parsed.utterance_key in audio_by_key:
            raise ValueError(f"Ambiguous WAV match for actor/utterance: {audio_path.name}")
        audio_by_key[parsed.utterance_key] = audio_path

    rows = []
    video_keys = set()
    for video_path in sorted(video_root.rglob("*.mp4")):
        parsed = parse_ravdess_filename(video_path)
        if parsed.modality not in {"01", "02"} or parsed.vocal_channel != "01":
            continue
        if video_path.parent.name != f"Actor_{parsed.actor_id}":
            raise ValueError(f"Actor directory disagrees with filename: {video_path}")
        video_key = (*parsed.utterance_key, parsed.modality)
        if video_key in video_keys:
            raise ValueError(f"Duplicate video modality for actor/utterance: {video_path.name}")
        video_keys.add(video_key)
        audio_path = audio_by_key.get(parsed.utterance_key)
        if audio_path is None:
            raise ValueError(f"No same-actor, same-utterance WAV for {video_path.name}")
        rows.append({
            "id": video_path.stem,
            "person": parsed.identity,
            "actor_id": parsed.actor_id,
            "video": video_path,
            "voice": audio_path,
            "group_id": parsed.group_id,
            "video_modality": parsed.modality,
            "metadata": {
                "vocal_channel": parsed.vocal_channel,
                "emotion": parsed.emotion,
                "intensity": parsed.intensity,
                "statement": parsed.statement,
                "repetition": parsed.repetition,
            },
        })
    if not rows:
        raise ValueError("No paired RAVDESS speech videos and WAV files were found.")
    return rows


def _face_cascade() -> cv2.CascadeClassifier:
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if detector.empty():
        raise RuntimeError("OpenCV frontal-face cascade could not be loaded.")
    return detector


def select_clear_face_frame(video_path: str | Path, *, max_frames: int = 8) -> tuple[bytes, dict]:
    """Choose the sharpest sampled frame containing exactly one detectable face."""
    if max_frames < 1:
        raise ValueError("max_frames must be at least one")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        detector = _face_cascade()
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            raise ValueError(f"Video has no readable frames: {video_path}")
        positions = np.unique(np.linspace(
            0, frame_count - 1, num=min(max_frames, frame_count), dtype=int
        ))
        best: tuple[float, bytes, dict] | None = None
        decoded = multiple_faces = 0
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                continue
            decoded += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
            )
            if len(faces) != 1:
                multiple_faces += int(len(faces) > 1)
                continue
            x, y, width, height = (int(value) for value in faces[0])
            sharpness = float(cv2.Laplacian(gray[y:y + height, x:x + width], cv2.CV_64F).var())
            score = (width * height) * (1.0 + min(sharpness, 100.0) / 100.0)
            encoded, buffer = cv2.imencode(".png", frame)
            if not encoded:
                continue
            info = {"frame_index": int(position), "decoded_frames": decoded,
                    "multiple_face_frames": multiple_faces, "face_count": 1,
                    "face_sharpness": round(sharpness, 3)}
            candidate = (score, buffer.tobytes(), info)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is None:
            reason = "multiple faces" if multiple_faces else "no clear single face"
            raise ValueError(f"No valid one-face frame found ({reason}): {video_path}")
        best[2]["decoded_frames"] = decoded
        best[2]["multiple_face_frames"] = multiple_faces
        return best[1], best[2]
    finally:
        capture.release()


def extract_ravdess_features(records: list[dict], *, max_frames: int = 8) -> tuple[list[dict], list[dict]]:
    """Extract existing HOG/LBP and MFCC/ZCR/RMS vectors; return accepted and rejected rows."""
    accepted, rejected = [], []
    voice_cache: dict[Path, np.ndarray] = {}
    for record in records:
        try:
            frame_bytes, frame_info = select_clear_face_frame(record["video"], max_frames=max_frames)
            face_vector = face_features(frame_bytes)
            voice_path = Path(record["voice"])
            if voice_path not in voice_cache:
                voice_cache[voice_path] = voice_features(voice_path)
            voice_vector = voice_cache[voice_path]
            if not np.all(np.isfinite(face_vector)) or not np.all(np.isfinite(voice_vector)):
                raise ValueError("Non-finite feature vector")
            accepted.append({**record, "face_feature": face_vector,
                             "voice_feature": voice_vector, "frame_info": frame_info})
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            rejected.append({"id": record.get("id", "unknown"), "reason": str(exc)})
    return accepted, rejected


def split_grouped_indices(labels: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
    """Create repeatable stratified splits with no actor/utterance group leakage."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(labels) != len(groups) or len(labels) == 0:
        raise ValueError("Labels and group IDs must have equal non-zero length")
    classes = set(labels.tolist())
    groups_by_class = {label: len(set(groups[labels == label].tolist())) for label in classes}
    if min(groups_by_class.values()) < 5:
        raise ValueError("Need at least five distinct utterance groups per actor for grouped splits")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    trainval, test = next(outer.split(np.zeros(len(labels)), labels, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=43)
    inner_train, validation = next(inner.split(
        np.zeros(len(trainval)), labels[trainval], groups[trainval]
    ))
    train = trainval[inner_train]
    validation = trainval[validation]
    result = {"train": train, "validation": validation, "test": test}
    for name, indices in result.items():
        if set(labels[indices].tolist()) != classes:
            raise ValueError(f"Grouped {name} split does not contain every actor identity")
    group_sets = {name: set(groups[indices].tolist()) for name, indices in result.items()}
    if (group_sets["train"] & group_sets["validation"] or
            group_sets["train"] & group_sets["test"] or
            group_sets["validation"] & group_sets["test"]):
        raise RuntimeError("An utterance group crossed a train/validation/test boundary")
    return result


def train_ravdess_features(records: list[dict], *, artifact_dir: str | Path | None = None,
                           run_metadata: dict | None = None) -> tuple[dict, dict]:
    """Train and evaluate the RAVDESS identity pipeline from precomputed features."""
    if not records:
        raise ValueError("No valid RAVDESS face/audio records were supplied")
    target = Path(artifact_dir) if artifact_dir is not None else RAVDESS_ARTIFACTS
    if target.resolve() == ARTIFACTS.resolve():
        raise ValueError("RAVDESS artifacts must not overwrite the Team artifact directory")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing RAVDESS artifacts: {target}")
    labels = np.asarray([record["person"] for record in records])
    groups = np.asarray([record["group_id"] for record in records])
    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise ValueError("RAVDESS verification requires at least two actor identities")
    split = split_grouped_indices(labels, groups)
    face_vectors = np.stack([record["face_feature"] for record in records])
    voice_vectors = np.stack([record["voice_feature"] for record in records])
    vectors = {"face": face_vectors, "voice": voice_vectors}
    encoder = FusionEncoder().fit(face_vectors[split["train"]], voice_vectors[split["train"]])
    vectors["fusion"] = encoder.transform(face_vectors, voice_vectors)
    bundle = {"classes": classes, "fusion_encoder": encoder, "selected": {},
              "has_fingerprints": False, "dataset_source": "RAVDESS"}
    reports = []
    for mode, x in vectors.items():
        models, model_reports, selected = _train_branch(
            x[split["train"]], x[split["validation"]], x[split["test"]],
            labels[split["train"]], labels[split["validation"]], labels[split["test"]],
            mode, classes,
        )
        bundle[mode] = models
        bundle["selected"][mode] = selected
        reports.extend(model_reports)
    hierarchy = _evaluate_hierarchy(bundle, vectors, labels, split["test"])
    reports.append({"mode": "hierarchical", "algorithm": "sequential AND",
                    "threshold": None, **hierarchy})

    group_counts = Counter(groups.tolist())
    actor_groups = Counter({actor: len(set(groups[labels == actor].tolist())) for actor in classes})
    split_group_ids = {name: sorted(set(groups[indices].tolist())) for name, indices in split.items()}
    summary = {
        "dataset_source": "RAVDESS",
        **(run_metadata or {}),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "number_identities": len(classes),
        "identity_label_source": "actor_id",
        "emotion_used_as_identity": False,
        "number_sessions": len(records),
        "unique_utterance_groups": len(group_counts),
        "per_person_sessions": dict(Counter(labels.tolist())),
        "per_person_utterance_groups": dict(actor_groups),
        "split": {name: int(len(indices)) for name, indices in split.items()},
        "split_groups": {name: len(ids) for name, ids in split_group_ids.items()},
        "partition_group_ids": split_group_ids,
        "models": bundle["selected"],
        "fingerprint_enabled": False,
        "metrics": reports,
        "trial_method": "Each test video sample is scored against every claimed actor; modality variants of one utterance remain grouped in one split.",
        "threshold_method": "Thresholds are selected using validation identity claims only.",
        "caution": "RAVDESS results cover only four paired video actors and do not generalize to other people or conditions. Two video modality rows share each WAV/utterance; grouped splitting prevents cross-split leakage, but the two voice trials are correlated and are not independent observations. These are not security assurances.",
    }
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target / "models.joblib")
    (target / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return bundle, summary


def evaluate_unique_ravdess_voice(*, artifact_dir: str | Path | None = None,
                                  output_dir: str | Path | None = None) -> dict:
    """Evaluate saved RAVDESS voice model once per unique actor/utterance WAV.

    This is a read-only evaluation: it never fits a model or changes the source
    model/report. The threshold is selected from one WAV per validation group.
    """
    from .trainer import (choose_threshold, identity_trials, load_metrics,
                          load_models, metric_dict, probabilities_in_order)

    source_dir = Path(artifact_dir) if artifact_dir is not None else latest_ravdess_artifacts()
    if source_dir is None:
        raise FileNotFoundError("No saved RAVDESS model run was found")
    bundle = load_models(source_dir)
    source_report = load_metrics(source_dir)
    if not bundle or not source_report:
        raise FileNotFoundError(f"Saved RAVDESS model/report is incomplete: {source_dir}")

    # Each video modality points at the same actor/utterance WAV. Keep one row.
    unique_by_group: dict[str, dict] = {}
    wav_by_group: dict[str, Path] = {}
    for row in pair_ravdess_files():
        group_id = row["group_id"]
        wav_path = Path(row["voice"]).resolve()
        if group_id in unique_by_group:
            if (unique_by_group[group_id]["person"] != row["person"]
                    or wav_by_group[group_id] != wav_path):
                raise ValueError(f"Conflicting WAVs for RAVDESS group {group_id}")
            continue
        unique_by_group[group_id] = row
        wav_by_group[group_id] = wav_path

    partitions = source_report.get("partition_group_ids", {})
    split_records = {
        name: [unique_by_group[group] for group in partitions.get(name, [])
               if group in unique_by_group]
        for name in ("train", "validation", "test")
    }
    if not split_records["validation"] or not split_records["test"]:
        raise ValueError("Saved RAVDESS split has no unique validation or test WAV groups")

    def features(rows):
        return np.stack([voice_features(row["voice"]) for row in rows])

    classes = list(bundle["classes"])
    validation_y = np.asarray([row["person"] for row in split_records["validation"]])
    test_y = np.asarray([row["person"] for row in split_records["test"]])
    validation_proba = probabilities_in_order(
        bundle["voice"][bundle["selected"]["voice"]]["model"],
        features(split_records["validation"]), classes,
    )
    test_proba = probabilities_in_order(
        bundle["voice"][bundle["selected"]["voice"]]["model"],
        features(split_records["test"]), classes,
    )
    threshold, validation_objective = choose_threshold(validation_proba, validation_y, classes)
    truths, scores = identity_trials(test_proba, test_y, classes)
    metrics = metric_dict(truths, (scores >= threshold).astype(np.int32))
    summary = {
        "dataset_source": "RAVDESS",
        "evaluation": "voice_only_unique_wav_groups",
        "source_model_run": str(source_dir),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": bundle["selected"]["voice"],
        "number_identities": len(classes),
        "unique_wav_groups": len(unique_by_group),
        "partition_unique_wav_groups": {name: len(rows) for name, rows in split_records.items()},
        "partition_group_ids": {name: [row["group_id"] for row in rows]
                                for name, rows in split_records.items()},
        "threshold": threshold,
        "threshold_source": "Unique WAV validation groups only; saved model and preprocessing unchanged.",
        "validation_objective": round(float(validation_objective), 6),
        "metrics": metrics,
        "duplicate_handling": "One WAV per actor/utterance group; the two video modality rows are not counted as independent voice recordings.",
        "caution": "The saved voice model was previously trained from paired video rows, so duplicated WAVs may have received extra training weight. This supplemental report deduplicates validation and test evaluation only; it does not retrain that model.",
    }
    if output_dir is None:
        RAVDESS_UNIQUE_VOICE_RUNS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
        target = RAVDESS_UNIQUE_VOICE_RUNS / stamp
        suffix = 1
        while target.exists():
            target = RAVDESS_UNIQUE_VOICE_RUNS / f"{stamp}_{suffix:02d}"
            suffix += 1
    else:
        target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=False)
    (target / "voice_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def latest_unique_voice_evaluation() -> Path | None:
    runs = sorted((path for path in RAVDESS_UNIQUE_VOICE_RUNS.glob("run_*")
                   if (path / "voice_metrics.json").is_file()),
                  key=lambda path: path.name)
    return runs[-1] if runs else None


def _limit_groups(records: list[dict], groups_per_actor: int | None) -> list[dict]:
    if groups_per_actor is None:
        return records
    groups_by_actor: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record["group_id"] not in groups_by_actor[record["person"]]:
            groups_by_actor[record["person"]].append(record["group_id"])
    selected = {group for actor_groups in groups_by_actor.values()
                for group in sorted(actor_groups)[:groups_per_actor]}
    return [record for record in records if record["group_id"] in selected]


def run_ravdess_experiment(*, audio_root: str | Path = AUDIO_ROOT,
                           video_root: str | Path = VIDEO_ROOT,
                           artifact_dir: str | Path | None = None,
                           groups_per_actor: int | None = None,
                           max_frames: int = 8) -> tuple[dict, dict]:
    """Pair local files, extract features, and train; optional group limit is for smoke runs."""
    records = pair_ravdess_files(audio_root, video_root)
    scanned_video_count = len(records)
    records = _limit_groups(records, groups_per_actor)
    features, rejected = extract_ravdess_features(records, max_frames=max_frames)
    run_metadata = {
        "scanned_video_files": scanned_video_count,
        "selected_video_files": len(records),
        "accepted_video_files": len(features),
        "rejected_video_files": rejected,
        "face_frame_sampling": {"max_frames_per_video": max_frames,
                                 "method": "Evenly spaced frame indices; sharpest exactly-one-face frame selected."},
        "actor_labels": sorted({record["person"] for record in records}),
    }
    bundle, report = train_ravdess_features(
        features, artifact_dir=artifact_dir, run_metadata=run_metadata
    )
    target = Path(artifact_dir) if artifact_dir is not None else RAVDESS_ARTIFACTS
    return bundle, report
