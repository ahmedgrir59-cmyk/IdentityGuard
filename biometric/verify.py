"""Four verification modes with fail-closed identity consistency checks."""
from __future__ import annotations

import numpy as np

from .features import face_features, fingerprint_features, voice_features
from .trainer import probabilities_in_order


class VerificationError(ValueError):
    """A rejected verification request with a machine-readable failure status."""

    def __init__(self, message: str, status: str = "INVALID_INPUT"):
        super().__init__(message)
        self.status = status


def _single_probability_vector(model, features, classes):
    """Return validated probabilities in bundle order; reject ambiguous labels."""
    try:
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("model does not expose predict_proba")
        model_classes = [str(value) for value in model.classes_]
        if (len(model_classes) != len(classes) or len(set(model_classes)) != len(model_classes)
                or set(model_classes) != set(classes)):
            raise ValueError("model class labels do not match the enrolled identities")
        raw = np.asarray(probabilities_in_order(model, features, classes), dtype=np.float64)
        if raw.shape != (1, len(classes)):
            raise ValueError("model returned an invalid probability shape")
        if (not np.isfinite(raw).all() or (raw < 0).any() or (raw > 1).any()
                or not np.isclose(float(raw.sum()), 1.0, atol=1e-5)):
            raise ValueError("model returned invalid identity scores")
        return raw[0]
    except Exception as exc:
        if isinstance(exc, VerificationError):
            raise
        raise VerificationError(f"Verification model output is unavailable or invalid: {exc}",
                                "MODEL_UNAVAILABLE") from exc


def _evaluate_stage(bundle, stage, claimed_identity, feature):
    try:
        model_name = bundle["selected"][stage]
        branch = bundle[stage][model_name]
        model = branch["model"]
        threshold = float(branch["threshold"])
        if not np.isfinite(threshold):
            raise ValueError("verification threshold is not finite")
    except Exception as exc:
        raise VerificationError(f"The {stage} verification model is unavailable: {exc}",
                                "MODEL_UNAVAILABLE") from exc

    classes = bundle["classes"]
    scores = _single_probability_vector(model, feature, classes)
    predicted_identity = str(classes[int(np.argmax(scores))])
    claimed_score = float(scores[classes.index(claimed_identity)])
    highest_score = float(np.max(scores))
    mismatch = predicted_identity != claimed_identity
    accepted = not mismatch and claimed_score >= threshold
    status = ("IDENTITY_MISMATCH" if mismatch else
              "VERIFICATION_SUCCESS" if accepted else "LOW_CONFIDENCE")
    return {
        "stage": stage,
        "model": model_name,
        "score": round(claimed_score, 4),  # Keep the existing field for callers.
        "claimed_score": round(claimed_score, 4),
        "highest_score": round(highest_score, 4),
        "claimed_identity": claimed_identity,
        "predicted_identity": predicted_identity,
        "threshold": threshold,
        "accepted": bool(accepted),
        "identity_mismatch": bool(mismatch),
        "status": status,
        "rejection_reason": None if accepted else status,
    }


def verify(bundle: dict, claimed_identity: str, *, face_bytes=None,
           voice_bytes=None, fingerprint_bytes=None, mode="Hierarchical",
           require_fingerprint=False) -> dict:
    classes = bundle.get("classes", [])
    if not isinstance(claimed_identity, str) or claimed_identity not in classes:
        raise VerificationError("Claimed identity was not in the trained model", "INVALID_INPUT")
    supported = ("Face Only", "Voice Only", "Early Fusion", "Hierarchical")
    if mode not in supported:
        raise VerificationError(f"Unknown verification mode: {mode}", "INVALID_INPUT")
    if require_fingerprint and mode != "Hierarchical":
        raise VerificationError("Fingerprint confirmation is only used in Hierarchical mode",
                                "INVALID_INPUT")
    if require_fingerprint and not bundle.get("has_fingerprints", False):
        raise VerificationError(
            "Fingerprint models are not ready. Enroll prints in every session and retrain.",
            "MODEL_UNAVAILABLE",
        )

    face_vector = voice_vector = None

    def features_for(modality):
        nonlocal face_vector, voice_vector
        try:
            if modality == "face":
                if face_bytes is None:
                    raise VerificationError("Face image is required", "INVALID_INPUT")
                if face_vector is None:
                    face_vector = np.asarray(face_features(face_bytes), dtype=np.float64).reshape(1, -1)
                vector = face_vector
            elif modality == "voice":
                if voice_bytes is None:
                    raise VerificationError("WAV voice recording is required", "INVALID_INPUT")
                if voice_vector is None:
                    voice_vector = np.asarray(voice_features(voice_bytes), dtype=np.float64).reshape(1, -1)
                vector = voice_vector
            elif modality == "fusion":
                try:
                    vector = bundle["fusion_encoder"].transform(
                        features_for("face"), features_for("voice")
                    )
                except VerificationError:
                    raise
                except Exception as exc:
                    raise VerificationError(f"Early fusion features are unavailable: {exc}",
                                            "MODEL_UNAVAILABLE") from exc
            elif modality == "fingerprint":
                if fingerprint_bytes is None:
                    raise VerificationError("Fingerprint image is required", "INVALID_INPUT")
                vector = np.asarray(fingerprint_features(fingerprint_bytes),
                                    dtype=np.float64).reshape(1, -1)
            else:
                raise VerificationError("Invalid modality", "INVALID_INPUT")
            if vector.ndim != 2 or vector.shape[0] != 1 or not vector.shape[1] \
                    or not np.isfinite(vector).all():
                raise VerificationError(f"{modality} features are invalid", "INVALID_INPUT")
            return vector
        except VerificationError:
            raise
        except Exception as exc:
            raise VerificationError(f"{modality} input could not be processed: {exc}",
                                    "INVALID_INPUT") from exc

    stages = ( {"Face Only": ["face"], "Voice Only": ["voice"],
                "Early Fusion": ["fusion"],
                "Hierarchical": ["face", "voice", "fusion"]}[mode] )
    if require_fingerprint:
        stages = stages + ["fingerprint"]

    result = {"claim": claimed_identity, "mode": mode, "verified": False,
              "status": None, "rejection_reason": None,
              "stages": [], "rejected_at": None}
    for stage in stages:
        stage_result = _evaluate_stage(bundle, stage, claimed_identity, features_for(stage))
        result["stages"].append(stage_result)
        if not stage_result["accepted"]:  # Preserve sequential early rejection.
            result["rejected_at"] = stage
            result["status"] = stage_result["status"]
            result["rejection_reason"] = stage_result["rejection_reason"]
            return result
    result["verified"] = True
    result["status"] = "VERIFICATION_SUCCESS"
    return result


def verify_fingerprint_claim(bundle: dict, claimed_identity: str,
                             fingerprint_bytes: bytes | None) -> dict:
    """Run the Team image fingerprint model; this is separate from live WinBio."""
    if not bundle.get("has_fingerprints", False):
        raise VerificationError(
            "Fingerprint model is not ready for this enrolled Team dataset.", "MODEL_UNAVAILABLE"
        )
    classes = bundle.get("classes", [])
    if not isinstance(claimed_identity, str) or claimed_identity not in classes:
        raise VerificationError(
            "The claimed identity is not in the trained fingerprint model.", "INVALID_INPUT"
        )
    if not fingerprint_bytes:
        raise VerificationError("A fingerprint image is required.", "INVALID_INPUT")
    try:
        selected = bundle.get("selected", {}).get("fingerprint")
        if not selected or selected not in bundle.get("fingerprint", {}):
            raise VerificationError("The trained fingerprint model is unavailable.",
                                    "MODEL_UNAVAILABLE")
        feature = np.asarray(fingerprint_features(fingerprint_bytes),
                             dtype=np.float64).reshape(1, -1)
        if not np.isfinite(feature).all():
            raise VerificationError("Fingerprint features are invalid.", "INVALID_INPUT")
        stage = _evaluate_stage(bundle, "fingerprint", claimed_identity, feature)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(f"Fingerprint input could not be processed: {exc}",
                                "INVALID_INPUT") from exc
    return {"claim": claimed_identity, "mode": "Fingerprint Only",
            "verified": stage["accepted"], "status": stage["status"],
            "rejection_reason": stage["rejection_reason"],
            "score": stage["claimed_score"], "threshold": stage["threshold"],
            "stages": [stage],
            "rejected_at": None if stage["accepted"] else "fingerprint"}


def verify_selected_factors(bundle: dict, claimed_identity: str, *,
                            selected_factors, face_bytes=None, voice_bytes=None,
                            fingerprint_bytes=None) -> dict:
    """Verify selected modalities independently; this decision never creates a session."""
    classes = bundle.get("classes", [])
    if not isinstance(claimed_identity, str) or claimed_identity not in classes:
        raise VerificationError("Claimed identity was not in the trained model", "INVALID_INPUT")
    allowed = ("face", "voice", "fingerprint")
    factors = tuple(selected_factors or ())
    if not factors or len(set(factors)) != len(factors) or any(f not in allowed for f in factors):
        raise VerificationError("Select one or more distinct supported verification factors",
                                "INVALID_INPUT")

    results = []
    for factor in factors:
        if factor == "fingerprint":
            if not bundle.get("has_fingerprints", False):
                results.append({
                    "factor": factor, "claimed_identity": claimed_identity,
                    "predicted_identity": None, "verification_score": None,
                    "score": None, "threshold": None, "accepted": False,
                    "status": "NOT ENROLLED", "identity_mismatch": False,
                    "rejection_reason": "No identity-linked Team fingerprint model is enrolled.",
                })
                continue
            if (not bundle.get("selected", {}).get("fingerprint")
                    or not bundle.get("fingerprint")):
                results.append({
                    "factor": factor, "claimed_identity": claimed_identity,
                    "predicted_identity": None, "verification_score": None,
                    "score": None, "threshold": None, "accepted": False,
                    "status": "NOT AVAILABLE", "identity_mismatch": False,
                    "rejection_reason": "Identity-linked fingerprint model is unavailable.",
                })
                continue
            try:
                outcome = verify_fingerprint_claim(bundle, claimed_identity, fingerprint_bytes)
                stage = outcome["stages"][0]
                results.append({
                    "factor": factor, "claimed_identity": claimed_identity,
                    "predicted_identity": stage["predicted_identity"],
                    "verification_score": stage["claimed_score"],
                    "score": stage["claimed_score"], "threshold": stage["threshold"],
                    "accepted": stage["accepted"], "status": stage["status"],
                    "identity_mismatch": stage["identity_mismatch"],
                    "rejection_reason": stage["rejection_reason"],
                })
            except VerificationError as exc:
                failure_status = ("NOT AVAILABLE" if exc.status == "MODEL_UNAVAILABLE"
                                  else exc.status)
                results.append({
                    "factor": factor, "claimed_identity": claimed_identity,
                    "predicted_identity": None, "verification_score": None,
                    "score": None, "threshold": None, "accepted": False,
                    "status": failure_status, "identity_mismatch": False,
                    "rejection_reason": str(exc),
                })
            continue

        mode = "Face Only" if factor == "face" else "Voice Only"
        try:
            outcome = verify(
                bundle, claimed_identity, mode=mode,
                face_bytes=face_bytes if factor == "face" else None,
                voice_bytes=voice_bytes if factor == "voice" else None,
            )
            stage = outcome["stages"][0]
            results.append({
                "factor": factor, "claimed_identity": claimed_identity,
                "predicted_identity": stage["predicted_identity"],
                "verification_score": stage["claimed_score"],
                "score": stage["claimed_score"], "threshold": stage["threshold"],
                "accepted": stage["accepted"], "status": stage["status"],
                "identity_mismatch": stage["identity_mismatch"],
                "rejection_reason": stage["rejection_reason"],
            })
        except VerificationError as exc:
            results.append({
                "factor": factor, "claimed_identity": claimed_identity,
                "predicted_identity": None, "verification_score": None,
                "score": None, "threshold": None, "accepted": False,
                "status": exc.status, "identity_mismatch": False,
                "rejection_reason": str(exc),
            })

    accepted = all(row["accepted"] for row in results)
    status = ("VERIFICATION_SUCCESS" if accepted else
              next(row["status"] for row in results if not row["accepted"]))
    return {
        "claim": claimed_identity,
        "mode": "Flexible Factors",
        "selected_factors": list(factors),
        "factors": results,
        "accepted": bool(accepted),
        "verified": bool(accepted),
        "status": status,
        "rejection_reason": None if accepted else next(
            row["rejection_reason"] for row in results if not row["accepted"]
        ),
    }
