"""Synthetic score fixtures for staged-candidate verification behavior."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore
from biometric.verify import verify


IDENTITIES = ("person_a_01", "person_d_02", "person_e_01")
IDENTITY_INDEX = {identity: index for index, identity in enumerate(IDENTITIES)}


class SyntheticProbabilityModel:
    def __init__(self, classes, *, low_confidence_person_a_voice=False):
        self.classes_ = np.asarray(classes)
        self.low_confidence_person_a_voice = low_confidence_person_a_voice

    def predict_proba(self, features):
        identity_index = int(round(float(features[0][0])))
        if self.low_confidence_person_a_voice and identity_index == IDENTITY_INDEX["person_a_01"]:
            return np.asarray([[0.4062, 0.3000, 0.2938]])
        scores = np.full(len(self.classes_), 0.05, dtype=float)
        model_index = list(self.classes_).index(IDENTITIES[identity_index])
        scores[model_index] = 0.90
        scores /= scores.sum()
        return scores.reshape(1, -1)


class SyntheticFusionEncoder:
    def transform(self, face_features, voice_features):
        return np.concatenate((face_features, voice_features), axis=1)


def synthetic_bundle():
    return {
        "classes": list(IDENTITIES),
        "selected": {stage: "fixture" for stage in ("face", "voice", "fusion")},
        "face": {"fixture": {"model": SyntheticProbabilityModel(IDENTITIES), "threshold": 0.4}},
        "voice": {"fixture": {"model": SyntheticProbabilityModel(
            IDENTITIES, low_confidence_person_a_voice=True), "threshold": 0.4625}},
        "fusion": {"fixture": {"model": SyntheticProbabilityModel(IDENTITIES), "threshold": 0.4}},
        "fusion_encoder": SyntheticFusionEncoder(),
    }


def synthetic_face_features(raw):
    return np.asarray([IDENTITY_INDEX[raw.decode("ascii")]], dtype=float)


def synthetic_voice_features(raw):
    return np.asarray([IDENTITY_INDEX[raw.decode("ascii")]], dtype=float)


class StagedCandidateSyntheticBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.bundle = synthetic_bundle()
        self.feature_patches = (
            patch("biometric.verify.face_features", side_effect=synthetic_face_features),
            patch("biometric.verify.voice_features", side_effect=synthetic_voice_features),
        )
        for patcher in self.feature_patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_genuine_face_voice_fusion_and_hierarchical_results_per_identity(self):
        summary = {}
        for identity in IDENTITIES:
            sample = identity.encode("ascii")
            summary[identity] = {}
            for mode in ("Face Only", "Voice Only", "Early Fusion", "Hierarchical"):
                result = verify(
                    self.bundle, identity, mode=mode,
                    face_bytes=sample, voice_bytes=sample,
                )
                summary[identity][mode] = result

        for identity in IDENTITIES:
            self.assertTrue(summary[identity]["Face Only"]["verified"], identity)
            self.assertTrue(summary[identity]["Early Fusion"]["verified"], identity)
        self.assertFalse(summary["person_a_01"]["Voice Only"]["verified"])
        self.assertEqual(summary["person_a_01"]["Voice Only"]["status"], "LOW_CONFIDENCE")
        self.assertTrue(summary["person_d_02"]["Voice Only"]["verified"])
        self.assertTrue(summary["person_e_01"]["Voice Only"]["verified"])
        self.assertFalse(summary["person_a_01"]["Hierarchical"]["verified"])
        self.assertEqual(summary["person_a_01"]["Hierarchical"]["rejected_at"], "voice")
        self.assertTrue(summary["person_d_02"]["Hierarchical"]["verified"])
        self.assertTrue(summary["person_e_01"]["Hierarchical"]["verified"])

    def test_voice_only_and_hierarchical_share_person_a_voice_decision_and_stop_before_fusion(self):
        sample = b"person_a_01"
        voice_only = verify(self.bundle, "person_a_01", mode="Voice Only", voice_bytes=sample)
        hierarchical = verify(
            self.bundle, "person_a_01", mode="Hierarchical",
            face_bytes=sample, voice_bytes=sample,
        )
        voice_stage = voice_only["stages"][0]
        hierarchical_voice = hierarchical["stages"][1]
        for field in ("score", "claimed_score", "threshold", "predicted_identity", "status", "accepted"):
            self.assertEqual(voice_stage[field], hierarchical_voice[field], field)
        self.assertEqual(voice_stage["predicted_identity"], "person_a_01")
        self.assertEqual(voice_stage["score"], 0.4062)
        self.assertEqual(voice_stage["threshold"], 0.4625)
        self.assertEqual(hierarchical["rejected_at"], "voice")
        self.assertEqual([row["stage"] for row in hierarchical["stages"]], ["face", "voice"])

    def test_wrong_identity_claims_and_mismatched_face_voice_trials_reject(self):
        impostor_trials = 0
        mismatched_trials = 0
        for actual in IDENTITIES:
            actual_sample = actual.encode("ascii")
            for claim in IDENTITIES:
                if claim == actual:
                    continue
                impostor_trials += 1
                for mode, kwargs in (
                    ("Face Only", {"face_bytes": actual_sample}),
                    ("Voice Only", {"voice_bytes": actual_sample}),
                    ("Hierarchical", {"face_bytes": actual_sample, "voice_bytes": actual_sample}),
                ):
                    result = verify(self.bundle, claim, mode=mode, **kwargs)
                    self.assertFalse(result["verified"], (actual, claim, mode))
                    self.assertEqual(result["status"], "IDENTITY_MISMATCH")

            other = next(identity for identity in IDENTITIES if identity != actual)
            mismatch = verify(
                self.bundle, actual, mode="Hierarchical",
                face_bytes=actual_sample, voice_bytes=other.encode("ascii"),
            )
            mismatched_trials += 1
            self.assertFalse(mismatch["verified"])
            self.assertEqual(mismatch["rejected_at"], "voice")
            self.assertEqual(mismatch["status"], "IDENTITY_MISMATCH")
            self.assertEqual([row["stage"] for row in mismatch["stages"]], ["face", "voice"])

        self.assertEqual(impostor_trials, 6)
        self.assertEqual(mismatched_trials, 3)

    def test_low_confidence_hierarchical_rejection_never_issues_session(self):
        with tempfile.TemporaryDirectory() as directory:
            session_store = VerifiedSessionStore(clock=lambda: 1000.0)
            pipeline = BiometricCommandPipeline(
                session_store=session_store, clock=lambda: 1000.0,
                audit_path=Path(directory) / "audit.jsonl",
            )
            result = pipeline.verify_identity(
                self.bundle, "person_a_01", dataset_source="Team Custom Dataset",
                model_revision="synthetic-staged-candidate", mode="Hierarchical",
                face_bytes=b"person_a_01", voice_bytes=b"person_a_01",
            )
        self.assertEqual(result["verdict"]["rejected_at"], "voice")
        self.assertIsNone(result["token"])
        self.assertIsNone(result["session"])
        self.assertEqual(session_store._records, {})


if __name__ == "__main__":
    unittest.main()
