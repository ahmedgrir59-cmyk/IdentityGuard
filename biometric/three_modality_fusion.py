"""In-memory Traditional ML early fusion for face, voice, and fingerprint vectors."""
from __future__ import annotations

from math import sqrt

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .features import face_features, fingerprint_features, voice_features
from .trainer import OFFICIAL_TEAM_IDENTITIES, build_classifier


_GROUP_FIELDS = (
    "face_voice_session_ids",
    "face_voice_sitting_ids",
    "fingerprint_source_subject_ids",
    "fingerprint_image_ids",
)


def extract_three_modality_features(face_source, voice_source,
                                    fingerprint_source) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse the existing handcrafted extractors and return vectors in modality order."""
    vectors = []
    for name, extractor, source in (
        ("face", face_features, face_source),
        ("voice", voice_features, voice_source),
        ("fingerprint", fingerprint_features, fingerprint_source),
    ):
        try:
            vector = np.asarray(extractor(source), dtype=np.float32).reshape(-1)
        except Exception as exc:
            raise ValueError(f"{name} feature extraction failed.") from exc
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"{name} extractor returned an invalid feature vector.")
        vectors.append(vector)
    return tuple(vectors)


def validate_group_partitions(partitions: dict) -> dict[str, dict[str, list[str]]]:
    """Validate a three-way split without separating related biometric sources.

    Session IDs keep face/voice pairs together, sitting IDs keep capture events
    together, and SOCOFing subject/image IDs keep all fingers and derivatives
    in one partition. This checks a supplied manifest; it does not create a
    statistically valid split or verify the provenance of its group labels.
    """
    split_names = ("train", "validation", "test")
    if not isinstance(partitions, dict) or set(partitions) != set(split_names):
        raise ValueError("Partitions must contain exactly train, validation, and test.")

    normalized = {}
    owners = {field: {} for field in _GROUP_FIELDS}
    for split in split_names:
        rows = partitions[split]
        if not isinstance(rows, dict):
            raise ValueError(f"{split} group manifest must be a mapping.")
        normalized[split] = {}
        for field in _GROUP_FIELDS:
            values = rows.get(field)
            if (not isinstance(values, (list, tuple, set, frozenset)) or not values
                    or any(not isinstance(value, str) or not value.strip()
                           for value in values)):
                raise ValueError(f"{split}.{field} must contain nonempty string group IDs.")
            group_ids = sorted(set(values))
            normalized[split][field] = group_ids
            for group_id in group_ids:
                previous = owners[field].get(group_id)
                if previous is not None and previous != split:
                    raise ValueError(
                        f"Detected cross-partition group leakage for {field}: {group_id}."
                    )
                owners[field][group_id] = split
    return normalized


class ThreeModalityFusionEncoder:
    """Fit per-modality scaling/reduction on training arrays, then concatenate blocks.

    This API accepts numeric handcrafted features only. Callers must create
    group-disjoint partitions before fitting; this class never reads media,
    selects partitions, writes artifacts, or modifies the existing Face+Voice
    FusionEncoder.
    """

    def __init__(self, *, max_components: int = 16):
        if not isinstance(max_components, int) or max_components < 1:
            raise ValueError("max_components must be a positive integer.")
        self.max_components = max_components
        self.face_scaler = StandardScaler()
        self.face_pca = None
        self.face_low_scaler = StandardScaler()
        self.voice_scaler = StandardScaler()
        self.fingerprint_scaler = StandardScaler()
        self.fingerprint_pca = None
        self.fingerprint_low_scaler = StandardScaler()
        self.fitted = False

    @staticmethod
    def _matrices(faces, voices, fingerprints):
        values = []
        for name, source in (("face", faces), ("voice", voices),
                             ("fingerprint", fingerprints)):
            try:
                matrix = np.asarray(source, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} features must be finite numeric matrices.") from exc
            if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
                raise ValueError(f"{name} features must be finite numeric matrices.")
            values.append(matrix)
        row_counts = {len(matrix) for matrix in values}
        if len(row_counts) != 1 or not next(iter(row_counts), 0):
            raise ValueError("All modalities must have the same nonzero number of rows.")
        return values

    def fit(self, faces, voices, fingerprints):
        faces, voices, fingerprints = self._matrices(faces, voices, fingerprints)
        if len(faces) < 2:
            raise ValueError("At least two training rows are required to fit three-modality fusion.")

        face_standardized = self.face_scaler.fit_transform(faces)
        face_components = min(self.max_components, len(faces) - 1, faces.shape[1])
        self.face_pca = PCA(n_components=face_components, random_state=42)
        face_reduced = self.face_pca.fit_transform(face_standardized)
        self.face_low_scaler.fit(face_reduced)

        self.voice_scaler.fit(voices)

        fingerprint_standardized = self.fingerprint_scaler.fit_transform(fingerprints)
        fingerprint_components = min(
            self.max_components, len(fingerprints) - 1, fingerprints.shape[1]
        )
        self.fingerprint_pca = PCA(n_components=fingerprint_components, random_state=42)
        fingerprint_reduced = self.fingerprint_pca.fit_transform(fingerprint_standardized)
        self.fingerprint_low_scaler.fit(fingerprint_reduced)

        self.modality_dimensions_ = {
            "face": face_components,
            "voice": voices.shape[1],
            "fingerprint": fingerprint_components,
        }
        self.output_dimensions_ = sum(self.modality_dimensions_.values())
        self.fitted = True
        return self

    def transform(self, faces, voices, fingerprints) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Three-modality fusion encoder has not been fitted.")
        faces, voices, fingerprints = self._matrices(faces, voices, fingerprints)
        face = self.face_low_scaler.transform(
            self.face_pca.transform(self.face_scaler.transform(faces))
        )
        voice = self.voice_scaler.transform(voices)
        fingerprint = self.fingerprint_low_scaler.transform(
            self.fingerprint_pca.transform(self.fingerprint_scaler.transform(fingerprints))
        )
        return np.hstack((
            face / sqrt(face.shape[1]),
            voice / sqrt(voice.shape[1]),
            fingerprint / sqrt(fingerprint.shape[1]),
        )).astype(np.float32)


class ThreeModalityEarlyFusionClassifier:
    """Fit an in-memory SVM/RF three-class model without artifact persistence."""

    def __init__(self, *, algorithm: str = "SVM", max_components: int = 16):
        if algorithm not in ("SVM", "Random Forest"):
            raise ValueError("algorithm must be 'SVM' or 'Random Forest'.")
        self.algorithm = algorithm
        self.encoder = ThreeModalityFusionEncoder(max_components=max_components)
        self.classifier = None
        self.classes_ = None

    def fit(self, faces, voices, fingerprints, labels):
        faces, voices, fingerprints = self.encoder._matrices(faces, voices, fingerprints)
        labels = np.asarray(labels).astype(str)
        if len(labels) != len(faces):
            raise ValueError("Feature rows and identity labels must have the same length.")
        if set(labels) != set(OFFICIAL_TEAM_IDENTITIES):
            raise ValueError("Training labels must contain exactly the official three identities.")

        self.encoder.fit(faces, voices, fingerprints)
        fused = self.encoder.transform(faces, voices, fingerprints)
        self.classifier = build_classifier(
            self.algorithm, "three_modality", len(labels), fused.shape[1]
        )
        self.classifier.fit(fused, labels)
        self.classes_ = np.asarray(self.classifier.classes_).astype(str)
        return self

    def _require_fitted(self):
        if self.classifier is None or self.classes_ is None:
            raise ValueError("Three-modality classifier has not been fitted.")

    def predict(self, faces, voices, fingerprints) -> np.ndarray:
        self._require_fitted()
        fused = self.encoder.transform(faces, voices, fingerprints)
        return np.asarray(self.classifier.predict(fused)).astype(str)

    def verify_claim(self, claimed_identity: str, faces, voices, fingerprints) -> dict:
        self._require_fitted()
        if claimed_identity not in OFFICIAL_TEAM_IDENTITIES:
            return {
                "claimed_identity": claimed_identity,
                "predicted_identity": None,
                "accepted": False,
                "status": "INVALID_IDENTITY",
            }
        predicted = str(self.predict(faces, voices, fingerprints)[0])
        accepted = predicted == claimed_identity
        return {
            "claimed_identity": claimed_identity,
            "predicted_identity": predicted,
            "accepted": accepted,
            "status": "CLAIM_VERIFIED" if accepted else "IDENTITY_MISMATCH",
        }
