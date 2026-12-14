"""Staged face/speaker embedding templates; never grants access by itself."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from typing import Protocol
from uuid import uuid4

import numpy as np

from .store import ARTIFACTS


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models" / "embedding"
ASSET_MANIFEST = MODEL_ROOT / "asset_manifest.json"
CANDIDATE_ROOT = ARTIFACTS / "embedding_candidates"
ASSET_FORMAT = "identityguard-embedding-assets-v1"
CANDIDATE_FORMAT = "identityguard-embedding-candidate-v1"
TEMPLATE_FORMAT = "identityguard-embedding-templates-v1"
SPEAKER_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
FACE_MODEL_ID = "opencv_zoo/SFace+YuNet"
MIN_TRAIN_PER_IDENTITY = 4
MIN_VALIDATION_PER_IDENTITY = 3


class EmbeddingError(ValueError):
    """A staged embedding operation could not safely complete."""


class Encoder(Protocol):
    model_id: str

    def encode(self, source: bytes | str | Path) -> np.ndarray: ...


class BlobProtector(Protocol):
    def protect(self, value: bytes) -> bytes: ...

    def unprotect(self, value: bytes) -> bytes: ...


class WindowsDpapiProtector:
    """Protect template payloads for the current Windows account using DPAPI."""

    def _crypt(self, value: bytes, *, protect: bool) -> bytes:
        if sys.platform != "win32":
            raise EmbeddingError("Template persistence requires Windows DPAPI; refusing plaintext storage.")
        import ctypes
        from ctypes import wintypes

        class DataBlob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD),
                        ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

        if not value:
            raise EmbeddingError("An empty template payload cannot be protected.")
        source_buffer = ctypes.create_string_buffer(value, len(value))
        source = DataBlob(len(value), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_ubyte)))
        destination = DataBlob()
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if protect:
            ok = crypt32.CryptProtectData(
                ctypes.byref(source), "IdentityGuard embedding templates", None, None,
                None, 0x1, ctypes.byref(destination),
            )
        else:
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(source), None, None, None, None, 0x1,
                ctypes.byref(destination),
            )
        if not ok:
            raise EmbeddingError(f"Windows DPAPI failed (Windows error {ctypes.get_last_error()}).")
        try:
            return ctypes.string_at(destination.pbData, destination.cbData)
        finally:
            kernel32.LocalFree(destination.pbData)

    def protect(self, value: bytes) -> bytes:
        return self._crypt(value, protect=True)

    def unprotect(self, value: bytes) -> bytes:
        return self._crypt(value, protect=False)


def _unit_vector(value) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if not vector.size or not np.isfinite(vector).all():
        raise EmbeddingError("Encoder returned an empty or non-finite embedding.")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise EmbeddingError("Encoder returned a zero-length embedding.")
    return vector / norm


def cosine_similarity(left, right) -> float:
    left_vector = _unit_vector(left)
    right_vector = _unit_vector(right)
    if left_vector.shape != right_vector.shape:
        raise EmbeddingError("Embedding dimensions do not match the staged model version.")
    return float(np.clip(np.dot(left_vector, right_vector), -1.0, 1.0))


def _read_asset_manifest(path: Path = ASSET_MANIFEST) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EmbeddingError(
            "Pretrained embedding weights are unavailable. Run tools/prepare_embedding_models.py "
            "in the isolated embedding environment."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise EmbeddingError(f"Pretrained model manifest is unreadable: {exc}") from exc
    if payload.get("format") != ASSET_FORMAT or not isinstance(payload.get("models"), dict):
        raise EmbeddingError("Pretrained model manifest has an unsupported format.")
    model_root = Path(path).resolve().parent
    for model in payload["models"].values():
        files = model.get("files", []) if isinstance(model, dict) else []
        if not files:
            raise EmbeddingError("Pretrained model manifest is missing verified file hashes.")
        for item in files:
            relative = Path(item.get("path", ""))
            target = (model_root / relative).resolve()
            if not target.is_relative_to(model_root) or not target.is_file():
                raise EmbeddingError("A pretrained model file is missing or outside the model directory.")
            digest = sha256(target.read_bytes()).hexdigest()
            if digest != item.get("sha256"):
                raise EmbeddingError(f"Pretrained model integrity check failed: {relative.name}.")
    return payload


class SFaceEncoder:
    """CPU SFace embeddings using the pinned OpenCV Zoo YuNet/SFace ONNX pair."""

    model_id = FACE_MODEL_ID

    def __init__(self, manifest: dict | None = None, *, manifest_path: Path = ASSET_MANIFEST):
        try:
            import cv2
        except ImportError as exc:
            raise EmbeddingError("OpenCV 4.10+ with FaceDetectorYN and FaceRecognizerSF is required.") from exc
        manifest = manifest or _read_asset_manifest(manifest_path)
        root = Path(manifest_path).resolve().parent
        models = manifest["models"]
        try:
            detector_path = root / models["face_detector"]["path"]
            recognizer_path = root / models["face_recognizer"]["path"]
            self.detector = cv2.FaceDetectorYN_create(
                str(detector_path), "", (320, 320), 0.8, 0.3, 5000,
            )
            self.recognizer = cv2.FaceRecognizerSF_create(str(recognizer_path), "")
        except Exception as exc:
            raise EmbeddingError(f"SFace/YuNet could not load its verified local ONNX models: {exc}") from exc
        self._cv2 = cv2

    def encode(self, source: bytes | str | Path) -> np.ndarray:
        if isinstance(source, (str, Path)):
            raw = Path(source).read_bytes()
        else:
            raw = bytes(source)
        image = self._cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), self._cv2.IMREAD_COLOR)
        if image is None:
            raise EmbeddingError("Face input is not a readable image.")
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) != 1:
            raise EmbeddingError("Face enrollment and verification require exactly one detected face.")
        aligned = self.recognizer.alignCrop(image, faces[0])
        return _unit_vector(self.recognizer.feature(aligned))


class EcapaSpeakerEncoder:
    """CPU ECAPA-TDNN speaker embeddings from a locally cached SpeechBrain model."""

    model_id = SPEAKER_MODEL_ID

    def __init__(self, manifest: dict | None = None, *, manifest_path: Path = ASSET_MANIFEST):
        manifest = manifest or _read_asset_manifest(manifest_path)
        model = manifest.get("models", {}).get("speaker_encoder", {})
        local_model = (Path(manifest_path).resolve().parent / model.get("path", "")).resolve()
        if not local_model.is_dir():
            raise EmbeddingError("Local ECAPA-TDNN weights are missing; online loading is disabled at runtime.")
        try:
            import torch
            from speechbrain.inference.classifiers import EncoderClassifier
            self.classifier = EncoderClassifier.from_hparams(
                source=str(local_model), savedir=str(local_model), run_opts={"device": "cpu"},
            )
            self._torch = torch
        except Exception as exc:
            raise EmbeddingError(f"Local ECAPA-TDNN model could not load on CPU: {exc}") from exc

    def encode(self, source: bytes | str | Path) -> np.ndarray:
        try:
            import librosa
            import soundfile as sf
            if isinstance(source, (str, Path)):
                waveform, sample_rate = sf.read(str(source), dtype="float32", always_2d=False)
            else:
                waveform, sample_rate = sf.read(BytesIO(bytes(source)), dtype="float32", always_2d=False)
            waveform = np.asarray(waveform, dtype=np.float32)
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1)
            if waveform.ndim != 1 or waveform.size < int(sample_rate * 0.5):
                raise EmbeddingError("Voice input must contain at least 0.5 seconds of audio.")
            if not np.isfinite(waveform).all() or float(np.sqrt(np.mean(waveform ** 2))) < 0.001:
                raise EmbeddingError("Voice input is silent or contains invalid samples.")
            if int(sample_rate) != 16000:
                waveform = librosa.resample(
                    waveform, orig_sr=int(sample_rate), target_sr=16000,
                )
            signal = self._torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0)
            with self._torch.inference_mode():
                embedding = self.classifier.encode_batch(signal)
            return _unit_vector(embedding.detach().cpu().numpy())
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"ECAPA-TDNN could not extract a speaker embedding: {exc}") from exc


def _template_score(query, templates: list[list[float]]) -> float:
    scores = sorted((cosine_similarity(query, template) for template in templates), reverse=True)
    if not scores:
        raise EmbeddingError("The claimed identity has no approved templates for this modality.")
    return float(np.mean(scores[: min(3, len(scores))]))


def _scores_by_identity(query, templates: dict[str, list[list[float]]]) -> dict[str, float]:
    if not templates:
        raise EmbeddingError("The staged candidate has no identity templates.")
    return {identity: _template_score(query, rows) for identity, rows in templates.items()}


def _calibrate_threshold(validation: list[tuple[str, np.ndarray]],
                         templates: dict[str, list[list[float]]], *,
                         minimum_per_identity: int) -> dict:
    counts = {identity: 0 for identity in templates}
    genuine, impostor = [], []
    for identity, vector in validation:
        if identity not in templates:
            raise EmbeddingError("Validation input refers to an unregistered template identity.")
        counts[identity] += 1
        scores = _scores_by_identity(vector, templates)
        genuine.append(scores[identity])
        impostor.append(max(score for other, score in scores.items() if other != identity))
    if min(counts.values(), default=0) < minimum_per_identity:
        return {"status": "INSUFFICIENT_VALIDATION", "counts": counts,
                "threshold": None, "genuine_trials": len(genuine),
                "impostor_trials": len(impostor)}
    genuine_floor = min(genuine)
    impostor_ceiling = max(impostor)
    if genuine_floor <= impostor_ceiling:
        return {"status": "NO_VALIDATION_SEPARATION", "counts": counts,
                "threshold": None, "genuine_floor": genuine_floor,
                "impostor_ceiling": impostor_ceiling,
                "genuine_trials": len(genuine), "impostor_trials": len(impostor)}
    threshold = (genuine_floor + impostor_ceiling) / 2.0
    return {"status": "PRELIMINARY_VALIDATION_ONLY", "counts": counts,
            "threshold": float(threshold), "genuine_floor": genuine_floor,
            "impostor_ceiling": impostor_ceiling,
            "genuine_trials": len(genuine), "impostor_trials": len(impostor),
            "validation_far": 0.0, "validation_frr": 0.0}


def _default_protector() -> BlobProtector:
    return WindowsDpapiProtector()


def load_embedding_encoders(*, manifest_path: Path = ASSET_MANIFEST):
    """Load only local, hash-verified models; runtime inference never downloads weights."""
    manifest = _read_asset_manifest(manifest_path)
    return manifest, SFaceEncoder(manifest, manifest_path=manifest_path), EcapaSpeakerEncoder(
        manifest, manifest_path=manifest_path,
    )


def build_candidate_from_approved_intake(*, manifest_path: Path = ASSET_MANIFEST,
                                         output_root: str | Path = CANDIDATE_ROOT,
                                         protector: BlobProtector | None = None) -> Path:
    """Read only approved train/validation media after validating model assets."""
    manifest, face_encoder, voice_encoder = load_embedding_encoders(manifest_path=manifest_path)
    # Do not read or deserialize holdout media in the template builder.
    from .store import list_users
    from .training_intake import load_approved_training_intake
    records = load_approved_training_intake(partitions={"train", "validation"})
    if not records:
        raise EmbeddingError("No approved training or validation intake samples are available.")
    return build_embedding_candidate(
        records, list_users(), face_encoder, voice_encoder,
        output_root=output_root, protector=protector,
        model_asset_manifest=manifest,
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_embedding_candidate(records: list[dict], registered_identities,
                              face_encoder: Encoder, voice_encoder: Encoder, *,
                              output_root: str | Path = CANDIDATE_ROOT,
                              protector: BlobProtector | None = None,
                              min_train_per_identity: int = MIN_TRAIN_PER_IDENTITY,
                              min_validation_per_identity: int = MIN_VALIDATION_PER_IDENTITY,
                              model_asset_manifest: dict | None = None) -> Path:
    """Build immutable, encrypted templates from approved train rows; calibrate on validation only."""
    identities = sorted(set(map(str, registered_identities)))
    if len(identities) < 2 or any(not identity for identity in identities):
        raise EmbeddingError("At least two registered identities are required for a candidate.")
    train_rows, validation_rows = [], []
    seen = set()
    for row in records:
        sample_id = str(row.get("id", ""))
        identity = str(row.get("person", ""))
        partition = row.get("training_partition")
        if not sample_id or sample_id in seen:
            raise EmbeddingError("Approved intake has a missing or duplicate sample ID.")
        seen.add(sample_id)
        if identity not in identities:
            raise EmbeddingError(f"Sample {sample_id} belongs to an unregistered identity.")
        eligibility = row.get("training_intake", {})
        if eligibility.get("training_eligible") is not True:
            raise EmbeddingError(f"Sample {sample_id} has no approved training eligibility evidence.")
        if partition == "train":
            train_rows.append(row)
        elif partition == "validation":
            validation_rows.append(row)
        elif partition == "holdout":
            # Holdout records are not opened, encoded, or inspected by this builder.
            continue
        else:
            raise EmbeddingError(f"Sample {sample_id} has an unsupported partition.")
    for partition_name, rows, minimum in (
        ("train", train_rows, min_train_per_identity),
        ("validation", validation_rows, min_validation_per_identity),
    ):
        counts = {identity: sum(str(row["person"]) == identity for row in rows)
                  for identity in identities}
        missing = {identity: count for identity, count in counts.items() if count < minimum}
        if missing:
            raise EmbeddingError(
                f"Need at least {minimum} approved {partition_name} samples per identity; "
                f"current counts are {counts}."
            )

    face_templates = {identity: [] for identity in identities}
    voice_templates = {identity: [] for identity in identities}
    sample_ids = {identity: [] for identity in identities}
    for row in train_rows:
        identity = str(row["person"])
        face_templates[identity].append(_unit_vector(face_encoder.encode(row["face"])).tolist())
        voice_templates[identity].append(_unit_vector(voice_encoder.encode(row["voice"])).tolist())
        sample_ids[identity].append(str(row["id"]))

    face_validation, voice_validation = [], []
    for row in validation_rows:
        identity = str(row["person"])
        face_validation.append((identity, _unit_vector(face_encoder.encode(row["face"]))))
        voice_validation.append((identity, _unit_vector(voice_encoder.encode(row["voice"]))))
    face_calibration = _calibrate_threshold(
        face_validation, face_templates, minimum_per_identity=min_validation_per_identity,
    )
    voice_calibration = _calibrate_threshold(
        voice_validation, voice_templates, minimum_per_identity=min_validation_per_identity,
    )
    now = datetime.now(timezone.utc).isoformat()
    candidate_id = f"candidate_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
    payload = {
        "format": TEMPLATE_FORMAT,
        "candidate_id": candidate_id,
        "created_at_utc": now,
        "identities": {
            identity: {"face": face_templates[identity], "voice": voice_templates[identity],
                       "training_sample_ids": sample_ids[identity]}
            for identity in identities
        },
    }
    plaintext = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    encrypted = (_default_protector() if protector is None else protector).protect(plaintext)
    candidate_dir = Path(output_root).resolve() / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=False)
    templates_path = candidate_dir / "templates.dpapi"
    _atomic_write(templates_path, encrypted)
    manifest = model_asset_manifest or {}
    report = {
        "format": CANDIDATE_FORMAT,
        "candidate_id": candidate_id,
        "status": "STAGED",
        "activation_eligible": False,
        "created_at_utc": now,
        "identities": identities,
        "training_samples_per_identity": {key: len(value) for key, value in sample_ids.items()},
        "validation": {"face": face_calibration, "voice": voice_calibration},
        "calibration_status": (
            "PRELIMINARY_VALIDATION_ONLY"
            if face_calibration["threshold"] is not None and voice_calibration["threshold"] is not None
            else "INSUFFICIENT_OR_OVERLAPPING_VALIDATION"
        ),
        "partition_policy": {"templates": "train", "calibration": "validation",
                             "holdout": "not read or used"},
        "encoders": {
            "face": getattr(face_encoder, "model_id", "unknown"),
            "voice": getattr(voice_encoder, "model_id", "unknown"),
        },
        "model_asset_manifest_sha256": (
            sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
            if manifest else None
        ),
        "encrypted_templates_sha256": sha256(encrypted).hexdigest(),
        "authenticated_session_created": False,
        "permissions_granted": False,
        "commands_authorized": False,
    }
    _atomic_write(candidate_dir / "candidate.json",
                  json.dumps(report, indent=2, sort_keys=True).encode("utf-8"))
    return candidate_dir


def load_candidate(candidate_dir: str | Path, *, protector: BlobProtector | None = None,
                   candidate_root: str | Path = CANDIDATE_ROOT) -> tuple[dict, dict]:
    candidate_dir = Path(candidate_dir).resolve()
    candidate_root = Path(candidate_root).resolve()
    if not candidate_dir.is_relative_to(candidate_root) or candidate_dir == candidate_root:
        raise EmbeddingError("Candidate path is outside the staged embedding candidate directory.")
    try:
        report = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
        encrypted = (candidate_dir / "templates.dpapi").read_bytes()
    except (OSError, json.JSONDecodeError) as exc:
        raise EmbeddingError(f"Staged embedding candidate is unreadable: {exc}") from exc
    if (report.get("format") != CANDIDATE_FORMAT or report.get("status") != "STAGED"
            or report.get("activation_eligible") is not False
            or sha256(encrypted).hexdigest() != report.get("encrypted_templates_sha256")):
        raise EmbeddingError("Staged candidate metadata or encrypted-template integrity check failed.")
    try:
        plaintext = (_default_protector() if protector is None else protector).unprotect(encrypted)
        templates = json.loads(plaintext.decode("utf-8"))
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(f"Encrypted template payload could not be opened: {exc}") from exc
    if (templates.get("format") != TEMPLATE_FORMAT
            or templates.get("candidate_id") != report.get("candidate_id")):
        raise EmbeddingError("Template payload does not match its staged candidate.")
    return report, templates


def verify_embedding_candidate(candidate_dir: str | Path, claimed_identity: str, *,
                               face_bytes: bytes, voice_bytes: bytes,
                               face_encoder: Encoder, voice_encoder: Encoder,
                               protector: BlobProtector | None = None,
                               model_asset_manifest: dict | None = None,
                               candidate_root: str | Path = CANDIDATE_ROOT) -> dict:
    """Return an ephemeral diagnostic only; deliberately has no session-store dependency."""
    report, templates = load_candidate(
        candidate_dir, protector=protector, candidate_root=candidate_root,
    )
    if not model_asset_manifest:
        raise EmbeddingError("Verified model provenance is required for staged verification.")
    manifest_hash = sha256(json.dumps(model_asset_manifest, sort_keys=True).encode("utf-8")).hexdigest()
    if manifest_hash != report.get("model_asset_manifest_sha256"):
        raise EmbeddingError("Staged candidate was built with different or unverified model assets.")
    if (getattr(face_encoder, "model_id", None) != report.get("encoders", {}).get("face")
            or getattr(voice_encoder, "model_id", None) != report.get("encoders", {}).get("voice")):
        raise EmbeddingError("Loaded encoder versions do not match this staged candidate.")
    identities = templates.get("identities", {})
    if claimed_identity not in identities:
        return {"claimed_identity": claimed_identity, "status": "UNKNOWN_IDENTITY",
                "verified": False, "authenticated_session_created": False}
    face_threshold = report["validation"]["face"].get("threshold")
    voice_threshold = report["validation"]["voice"].get("threshold")
    if face_threshold is None or voice_threshold is None:
        raise EmbeddingError("This candidate lacks separated validation thresholds; no comparison was run.")
    results = {}
    for modality, encoder, raw, threshold in (
        ("face", face_encoder, face_bytes, face_threshold),
        ("voice", voice_encoder, voice_bytes, voice_threshold),
    ):
        query = _unit_vector(encoder.encode(raw))
        template_map = {identity: values[modality] for identity, values in identities.items()}
        scores = _scores_by_identity(query, template_map)
        predicted = max(scores, key=scores.get)
        claimed_score = scores[claimed_identity]
        accepted = predicted == claimed_identity and claimed_score >= float(threshold)
        results[modality] = {
            "predicted_identity": predicted,
            "claimed_score": float(claimed_score),
            "threshold": float(threshold),
            "accepted": bool(accepted),
            "status": ("ACCEPTED" if accepted else
                       "IDENTITY_MISMATCH" if predicted != claimed_identity else "LOW_CONFIDENCE"),
        }
    verified = results["face"]["accepted"] and results["voice"]["accepted"]
    return {
        "candidate_id": report["candidate_id"],
        "claimed_identity": claimed_identity,
        "face": results["face"],
        "voice": results["voice"],
        "verified": bool(verified),
        "status": "ACCEPTED" if verified else "REJECTED",
        "authenticated_session_created": False,
        "permissions_granted": False,
        "commands_authorized": False,
    }


def list_staged_embedding_candidates(root: str | Path = CANDIDATE_ROOT) -> list[Path]:
    """Metadata-only enumeration; never loads protected biometric templates."""
    root = Path(root)
    output = []
    if not root.is_dir():
        return output
    for candidate_dir in sorted(root.glob("candidate_*")):
        try:
            report = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (report.get("format") == CANDIDATE_FORMAT and report.get("status") == "STAGED"
                and report.get("activation_eligible") is False):
            output.append(candidate_dir)
    return output
