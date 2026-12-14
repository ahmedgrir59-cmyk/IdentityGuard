"""Fetch pinned face and speaker weights, verify hashes, and smoke-test CPU inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_ROOT = PROJECT_ROOT / "models" / "embedding"
FACE_COMMIT = "69ad7923970cb4bf340f9b632d5efcc3243fb6e8"
FACE_MODELS = {
    "face_detector": (
        "face/yunet_2023mar.onnx",
        f"https://raw.githubusercontent.com/opencv/opencv_zoo/{FACE_COMMIT}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    "face_recognizer": (
        "face/sface_2021dec.onnx",
        f"https://raw.githubusercontent.com/opencv/opencv_zoo/{FACE_COMMIT}/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
}
SPEAKER_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "IdentityGuard-ModelSetup/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if not temporary.stat().st_size:
            raise RuntimeError(f"Downloaded model is empty: {url}")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_face_models() -> dict:
    models = {}
    for name, (relative, url) in FACE_MODELS.items():
        destination = MODEL_ROOT / relative
        if not destination.is_file():
            _download(url, destination)
        models[name] = {
            "path": relative,
            "files": [{"path": relative, "sha256": _hash_file(destination)}],
            "source_url": url,
            "source_revision": FACE_COMMIT,
            "license": "Apache-2.0 (OpenCV Zoo model directory)",
        }
    return models


def _ensure_speaker_model() -> tuple[dict, str]:
    try:
        from huggingface_hub import HfApi, snapshot_download
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements-embedding.txt in .venv-embedding before fetching ECAPA weights."
        ) from exc
    model_dir = MODEL_ROOT / "speechbrain" / "spkrec-ecapa-voxceleb"
    model_dir.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info(SPEAKER_MODEL_ID).sha
    snapshot_download(
        repo_id=SPEAKER_MODEL_ID, revision=revision, local_dir=str(model_dir),
    )
    # Load only the local snapshot after the pinned download; runtime never reaches the network.
    classifier = EncoderClassifier.from_hparams(
        source=str(model_dir), savedir=str(model_dir), run_opts={"device": "cpu"},
    )
    files = [
        {"path": str(path.relative_to(MODEL_ROOT)).replace("\\", "/"),
         "sha256": _hash_file(path)}
        for path in sorted(model_dir.rglob("*"))
        if path.is_file() and ".cache" not in path.parts
    ]
    if not files:
        raise RuntimeError("The local ECAPA model snapshot contains no files.")
    # A deterministic synthetic tone validates actual CPU model inference, not identity accuracy.
    import numpy as np
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = (0.2 * np.sin(2 * np.pi * 180 * time)
                + 0.05 * np.sin(2 * np.pi * 360 * time)).astype(np.float32)
    signal = torch.from_numpy(waveform).unsqueeze(0)
    with torch.inference_mode():
        embedding = classifier.encode_batch(signal)
    if embedding.ndim != 3 or embedding.shape[0] != 1 or embedding.shape[-1] < 64:
        raise RuntimeError(f"ECAPA returned an unexpected embedding shape: {tuple(embedding.shape)}")
    model = {
        "path": str(model_dir.relative_to(MODEL_ROOT)).replace("\\", "/"),
        "files": files,
        "model_id": SPEAKER_MODEL_ID,
        "source_revision": revision,
        "license": "Apache-2.0 (Hugging Face model card)",
        "smoke_test": {"device": "cpu", "input": "synthetic 1-second tone",
                       "embedding_shape": list(embedding.shape),
                       "identity_accuracy_claimed": False},
    }
    return model, revision


def prepare_models(*, verify_only: bool = False) -> dict:
    manifest_path = MODEL_ROOT / "asset_manifest.json"
    if verify_only:
        from biometric.embedding_verification import _read_asset_manifest
        return _read_asset_manifest(manifest_path)
    models = _ensure_face_models()
    speaker, revision = _ensure_speaker_model()
    models["speaker_encoder"] = speaker
    manifest = {
        "format": "identityguard-embedding-assets-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "CPU",
        "source_revisions": {"opencv_zoo": FACE_COMMIT,
                             "speechbrain_model": revision},
        "models": models,
        "activation_eligible": False,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="verify cached file hashes without network access")
    args = parser.parse_args(argv)
    try:
        result = prepare_models(verify_only=args.verify_only)
    except Exception as exc:
        parser.error(str(exc))
    print(json.dumps({"format": result.get("format"),
                      "models": sorted(result.get("models", {})),
                      "activation_eligible": result.get("activation_eligible", False)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
