"""Locally isolated traditional-ML speech command *demonstration*.

The folder and model family here are deliberately distinct from protected command
samples. An identity chosen in this UI is an unverified label, not proof of speaker.
No function in this module issues an authenticated session or privileged action.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from .command_enrollment import validate_isolated_word_audio
from .commands import _isolated_split, ISOLATED_COMMAND_CONFIDENCE_THRESHOLD, PERMISSIONS
from .features import voice_features
from .command_features import command_features, BASELINE_FEATURES, TEMPORAL_FEATURES, SUPPORTED_FEATURES
from .store import DATA, ARTIFACTS, ISOLATED_COMMAND_WORDS, list_users
from .trainer import build_classifier

DEMO_DATA = DATA / "commands_demo"
DEMO_ARTIFACTS = ARTIFACTS / "simple_command_demo_runs"
DEMO_BACKUPS = DATA.parent / "backups"
REQUIRED_PER_WORD = 5


def _extract_demo_features(source: bytes | Path, feature_kind: str) -> np.ndarray:
    """Single train/predict preprocessing boundary; preserve old model format."""
    if feature_kind == BASELINE_FEATURES:
        return voice_features(source)
    return command_features(source, feature_kind=feature_kind)


def _require_demo():
    if os.environ.get("IDENTITYGUARD_LOCAL_DEMO") != "1":
        raise PermissionError("Local classroom command demo is disabled; launch run_simple_demo.cmd.")


def _valid_recording(path: Path, identity: str, command: str) -> dict | None:
    """Return validated metadata or None. Never adopt protected command samples."""
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (not isinstance(meta, dict)
                or meta.get("origin") != "unverified_local_command_demo"
                or meta.get("identity_id") != identity
                or meta.get("command") != command
                or meta.get("consent_confirmed") is not True
                or meta.get("word_confirmed") is not True
                or not meta.get("recording_round")
                or sha256(path.read_bytes()).hexdigest() != meta.get("sha256")):
            return None
        return meta
    except (OSError, ValueError, TypeError, KeyError):
        return None


def demo_command_records(users: dict | None = None) -> dict[str, list[tuple[str, Path, dict]]]:
    users = list_users() if users is None else users
    output = {identity: [] for identity in users}
    for identity in users:
        for command in ISOLATED_COMMAND_WORDS:
            folder = DEMO_DATA / command / identity
            for path in sorted(folder.glob("*.wav")):
                meta = _valid_recording(path, identity, command)
                if meta is not None:
                    output[identity].append((command, path, meta))
    return output


def next_demo_recording_round(identity: str, command: str, *, records=None) -> tuple[str, int]:
    """Choose the next group for this word, even if other words are unfinished.

    This lets the operator record dashboard five times in succession and
    report/lock afterwards. The same ordinal groups are reused for all words,
    preserving the disjoint-group training/evaluation split.
    """
    records = demo_command_records() if records is None else records
    if identity not in records:
        raise ValueError("Select an existing registered person.")
    if command not in ISOLATED_COMMAND_WORDS:
        raise ValueError("Choose a known command word.")
    groups: dict[str, set[str]] = {}
    for saved_command, _path, meta in sorted(
        records[identity], key=lambda item: (item[2].get("saved_at_utc", ""), str(item[1]))
    ):
        group = meta["recording_round"]
        groups.setdefault(group, set()).add(saved_command)
    for number, (group, completed_words) in enumerate(groups.items(), start=1):
        if command not in completed_words:
            return group, number
    number = len(groups) + 1
    digest = sha256(identity.encode("utf-8")).hexdigest()[:12]
    while True:
        group = f"demo-round-{number:03d}-{digest}"
        if group not in groups:
            return group, number
        number += 1


def save_demo_command_sample(identity: str, command: str, audio_bytes: bytes, *,
                             consent_confirmed: bool, recording_round: str,
                             word_confirmed: bool = True) -> dict:
    """Store one new self-labelled WAV for demo training, never for protected auth."""
    _require_demo()
    if identity not in list_users():
        raise ValueError("Select an existing registered person.")
    if command not in ISOLATED_COMMAND_WORDS:
        raise ValueError("Choose a known command word.")
    if not consent_confirmed or not word_confirmed:
        raise ValueError("Recording consent and correct word confirmation are required.")
    if not isinstance(recording_round, str) or len(recording_round) > 64 or not recording_round.strip():
        raise ValueError("Choose a valid recording round.")
    quality = validate_isolated_word_audio(audio_bytes)
    voice_features(audio_bytes)  # Reject unprocessable WAV before saving anything.
    digest = sha256(audio_bytes).hexdigest()
    records = demo_command_records()
    for rows in records.values():
        for existing_command, path, meta in rows:
            if meta["sha256"] == digest:
                raise ValueError("Identical audio was already saved; record a NEW spoken word.")
            if (path.parent.name == identity and existing_command == command
                    and meta["recording_round"] == recording_round):
                raise ValueError("This word is already saved for the current round. Start the next round.")
    folder = DEMO_DATA / command / identity
    folder.mkdir(parents=True, exist_ok=True)
    sample_id = uuid4().hex[:16]
    path = folder / f"{sample_id}.wav"
    meta = {
        "origin": "unverified_local_command_demo",
        "identity_id": identity,
        "command": command,
        "recording_round": recording_round,
        "consent_confirmed": True,
        "word_confirmed": True,
        "speaker_verified": False,
        "sha256": digest,
        "quality": quality,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        path.write_bytes(audio_bytes)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        raise
    return {"sample_id": sample_id, "identity": identity, "command": command,
            "round": recording_round, "quality": quality}


def demo_command_readiness(users: dict | None = None) -> dict:
    users = list_users() if users is None else users
    records = demo_command_records(users)
    ready = []
    missing = {}
    for identity, rows in records.items():
        counts = Counter(command for command, _, _ in rows)
        gaps = {command: max(0, REQUIRED_PER_WORD - counts[command])
                for command in ISOLATED_COMMAND_WORDS}
        if any(gaps.values()):
            missing[identity] = gaps
            continue
        labels = np.array([command for command, _, _ in rows])
        rounds = np.array([meta["recording_round"] for _, _, meta in rows])
        try:
            _isolated_split(labels, rounds)
        except ValueError as exc:
            missing[identity] = {"rounds": str(exc)}
        else:
            ready.append(identity)
    return {"ready": ready, "missing": missing,
            "counts": {identity: dict(Counter(command for command, _, _ in rows))
                       for identity, rows in records.items()}}



def reset_demo_command_training(*, confirmed: bool = False) -> dict:
    """Archive *only* classroom command samples and models, never protected data.

    The reset is disabled outside the explicit local demo and requires a separate
    confirmation from the UI. Old recordings/runs remain recoverable in backups.
    """
    _require_demo()
    if confirmed is not True:
        raise ValueError("Confirm the classroom demo reset before proceeding.")
    sources = (
        (DEMO_DATA, "commands_demo"),
        (DEMO_ARTIFACTS, "simple_command_demo_runs"),
    )
    sources = [(source, name) for source, name in sources if source.exists()]
    if not sources:
        return {"reset": True, "archived": False, "backup_dir": None,
                "recordings": 0, "model_runs": 0}
    counts = {
        "recordings": sum(1 for f in DEMO_DATA.rglob("*.wav") if f.is_file())
            if DEMO_DATA.is_dir() else 0,
        "model_runs": len(demo_command_runs()),
    }
    backup_root = DEMO_BACKUPS
    backup_root.mkdir(parents=True, exist_ok=True)
    archive = backup_root / (
        "commands_demo_reset_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_" + uuid4().hex[:6]
    )
    archive.mkdir(exist_ok=False)
    moved = []
    try:
        for source, name in sources:
            target = archive / name
            shutil.move(str(source), str(target))
            moved.append((source, target))
    except Exception:
        # Never silently lose the only copy if the second move fails.
        for source, target in reversed(moved):
            if target.exists() and not source.exists():
                shutil.move(str(target), str(source))
        raise
    return {"reset": True, "archived": True, "backup_dir": str(archive), **counts}


def demo_command_runs() -> list[Path]:
    return sorted((p for p in DEMO_ARTIFACTS.glob("run_*")
                   if (p / "demo_command_models.joblib").is_file()), key=lambda p: p.name)


def load_demo_command_model(path: Path | None = None) -> dict | None:
    if path is None:
        runs = demo_command_runs()
        if not runs:
            return None
        path = runs[-1]
    return joblib.load(Path(path) / "demo_command_models.joblib")


def train_demo_command_models(*, output_dir: Path | None = None) -> dict:
    """Train only eligible identities. Group-independent results are diagnostic."""
    _require_demo()
    users = list_users()
    readiness = demo_command_readiness(users)
    eligible = readiness["ready"]
    if not eligible:
        raise ValueError("First record five new examples of EACH word in five separate rounds for one person.")
    records = demo_command_records(users)
    per_identity = {}
    bundle = {"type": "unverified_command_demo_only", "identities": {},
              "command_words": dict(ISOLATED_COMMAND_WORDS)}
    for identity in eligible:
        rows = records[identity]
        vectors_by_kind = {kind: np.stack([_extract_demo_features(path, kind) for _, path, _ in rows])
                           for kind in SUPPORTED_FEATURES}
        labels = np.array([command for command, _, _ in rows])
        groups = np.array([meta["recording_round"] for _, _, meta in rows])
        train_idx, val_idx, test_idx = _isolated_split(labels, groups)
        scores = {}
        results = []
        for kind, vectors in vectors_by_kind.items():
            for name in ("SVM", "Random Forest"):
                model = build_classifier(name, "voice", len(train_idx), vectors.shape[1])
                model.fit(vectors[train_idx], labels[train_idx])
                key = (kind, name)
                scores[key] = float(accuracy_score(labels[val_idx], model.predict(vectors[val_idx])))
                predicted = model.predict(vectors[test_idx])
                results.append({"model": name, "feature_kind": kind,
                                "validation_accuracy": round(scores[key], 4),
                                "test_accuracy": round(float(accuracy_score(labels[test_idx], predicted)), 4),
                                "test_confusion_matrix": confusion_matrix(
                                    labels[test_idx], predicted, labels=list(ISOLATED_COMMAND_WORDS)
                                ).tolist(),
                                "test_samples": int(len(test_idx))})
        # Select on validation only. Never use held-out test accuracy for choice.
        selected_kind, selected = max(scores, key=lambda k: (
            scores[k], k[0] == BASELINE_FEATURES, k[1] == "SVM"
        ))
        selected_vectors = vectors_by_kind[selected_kind]
        final = build_classifier(selected, "voice", len(labels), selected_vectors.shape[1])
        final.fit(selected_vectors, labels)
        bundle["identities"][identity] = {"model": final, "selected": selected,
                                          "feature_kind": selected_kind,
                                          "confidence_threshold": ISOLATED_COMMAND_CONFIDENCE_THRESHOLD}
        per_identity[identity] = {"selected": selected, "selected_feature_kind": selected_kind,
                                  "results": results,
                                  "counts": dict(Counter(labels)),
                                  "round_counts": {"train": len(set(groups[train_idx])),
                                                   "validation": len(set(groups[val_idx])),
                                                   "test": len(set(groups[test_idx]))}}
    report = {"type": "unverified_command_demo_only", "identities_trained": eligible,
              "per_identity": per_identity, "not_ready": readiness["missing"],
              "note": "Local unverified speaker-label demonstration. No biometric authentication, privileged execution or protected training. Very small grouped test sets; confidence is experimental.",
              "trained_at_utc": datetime.now(timezone.utc).isoformat()}
    if output_dir is None:
        DEMO_ARTIFACTS.mkdir(parents=True, exist_ok=True)
        output_dir = DEMO_ARTIFACTS / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, output_dir / "demo_command_models.joblib")
    (output_dir / "demo_command_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def preview_demo_command(identity: str, audio_bytes: bytes, *, bundle: dict | None = None) -> dict:
    """Preview a word and role rule; does not authenticate the speaker or execute anything."""
    _require_demo()
    if identity not in list_users():
        raise ValueError("Identity is not registered.")
    bundle = load_demo_command_model() if bundle is None else bundle
    if bundle is None or bundle.get("type") != "unverified_command_demo_only":
        raise ValueError("Train the demonstration command model first.")
    if identity not in bundle["identities"]:
        raise ValueError("Selected person does not have a trained command demo model yet.")
    quality = validate_isolated_word_audio(audio_bytes)
    model_cfg = bundle["identities"][identity]
    model = model_cfg["model"]
    # Old saved bundles lack a feature_kind; their 30-value descriptor still works.
    kind = model_cfg.get("feature_kind", BASELINE_FEATURES)
    features = _extract_demo_features(audio_bytes, kind)
    prob = model.predict_proba(features.reshape(1, -1))[0]
    best = int(np.argmax(prob))
    command = str(model.classes_[best])
    confidence = float(prob[best])
    recognized = (command in ISOLATED_COMMAND_WORDS
                  and confidence >= float(model_cfg["confidence_threshold"]))
    role = list_users()[identity].get("role", "Guest")
    allowed = bool(recognized and command in PERMISSIONS.get(role, set()))
    return {"identity_claim": identity, "speaker_verified": False,
            "command": command, "spoken_word": ISOLATED_COMMAND_WORDS.get(command),
            "confidence": round(confidence, 4), "recognized": recognized,
            "threshold": float(model_cfg["confidence_threshold"]),
            "model": model_cfg["selected"], "feature_kind": kind, "role": role,
            "role_would_allow_if_verified": allowed,
            "actual_authorization": False, "executed": False,
            "audio_quality": quality}
