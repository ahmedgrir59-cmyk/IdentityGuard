"""Regression tests for claimed-identity versus top-score consistency."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore
from biometric.verify import VerificationError, verify


class FixedProbabilityModel:
    """Small deterministic classifier fixture with real class-label mapping."""

    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, values):
        return np.tile(self.probabilities, (len(values), 1))


class IdentityMismatchTests(unittest.TestCase):
    classes = ["person_a_01", "person_d_02", "person_e_01"]

    def branch(self, model, threshold):
        return {"SVM": {"model": model, "threshold": threshold}}

    def bundle(self, *, face=None, voice=None, fusion=None):
        return {
            "classes": self.classes,
            "has_fingerprints": False,
            "selected": {"face": "SVM", "voice": "SVM", "fusion": "SVM"},
            "face": self.branch(face or FixedProbabilityModel(
                self.classes, [0.80, 0.10, 0.10]), 0.50),
            "voice": self.branch(voice or FixedProbabilityModel(
                self.classes, [0.80, 0.10, 0.10]), 0.50),
            "fusion": self.branch(fusion or FixedProbabilityModel(
                self.classes, [0.80, 0.10, 0.10]), 0.50),
            "fusion_encoder": FixedFusionEncoder(),
        }

    def test_claim_is_accepted_only_when_top_identity_and_threshold_both_match(self):
        model = FixedProbabilityModel(
            ["person_e_01", "person_d_02", "person_a_01"], [0.10, 0.10, 0.80]
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            result = verify(self.bundle(face=model), "person_a_01", face_bytes=b"face",
                            mode="Face Only")

        self.assertTrue(result["verified"])
        self.assertEqual(result["status"], "VERIFICATION_SUCCESS")
        self.assertEqual(result["stages"][0]["predicted_identity"], "person_a_01")
        self.assertEqual(result["stages"][0]["claimed_score"], 0.8)
        self.assertEqual(result["stages"][0]["highest_score"], 0.8)

    def test_above_threshold_claim_is_rejected_when_another_identity_scores_higher(self):
        model = FixedProbabilityModel(
            ["person_a_01", "person_d_02", "person_e_01"], [0.35, 0.60, 0.05]
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            result = verify(self.bundle(face=model), "person_a_01", face_bytes=b"face",
                            mode="Face Only")

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "IDENTITY_MISMATCH")
        self.assertEqual(result["rejection_reason"], "IDENTITY_MISMATCH")
        self.assertEqual(result["stages"][0]["predicted_identity"], "person_d_02")
        self.assertTrue(result["stages"][0]["identity_mismatch"])
        self.assertFalse(result["stages"][0]["accepted"])

    def test_top_identity_below_threshold_is_rejected_as_low_confidence(self):
        model = FixedProbabilityModel(
            self.classes, [0.60, 0.30, 0.10]
        )
        bundle = self.bundle(face=model)
        bundle["face"]["SVM"]["threshold"] = 0.70
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            result = verify(bundle, "person_a_01", face_bytes=b"face", mode="Face Only")

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "LOW_CONFIDENCE")
        self.assertEqual(result["stages"][0]["predicted_identity"], "person_a_01")
        self.assertFalse(result["stages"][0]["identity_mismatch"])

    def test_voice_only_and_hierarchical_share_candidate_low_confidence_decision(self):
        voice = FixedProbabilityModel(
            self.classes, [0.4062, 0.3500, 0.2438]
        )
        bundle = self.bundle(voice=voice)
        bundle["voice"]["SVM"]["threshold"] = 0.4625

        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([2.0])):
            voice_only = verify(bundle, "person_a_01", voice_bytes=b"same-voice",
                                mode="Voice Only")
            hierarchical = verify(bundle, "person_a_01", face_bytes=b"same-face",
                                  voice_bytes=b"same-voice", mode="Hierarchical")

        voice_stage = voice_only["stages"][0]
        hierarchical_voice_stage = hierarchical["stages"][1]
        for field in ("score", "claimed_score", "highest_score", "threshold",
                      "predicted_identity", "status", "rejection_reason", "accepted"):
            self.assertEqual(voice_stage[field], hierarchical_voice_stage[field], field)
        self.assertEqual(voice_stage["score"], 0.4062)
        self.assertEqual(voice_stage["threshold"], 0.4625)
        self.assertEqual(voice_stage["predicted_identity"], "person_a_01")
        self.assertEqual(voice_stage["rejection_reason"], "LOW_CONFIDENCE")
        self.assertEqual([stage["stage"] for stage in hierarchical["stages"]],
                         ["face", "voice"])
        self.assertEqual(hierarchical["rejected_at"], "voice")

    def test_hierarchy_rejects_conflicting_face_and_voice_before_fusion(self):
        voice = FixedProbabilityModel(
            self.classes, [0.05, 0.90, 0.05]
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([1.0])):
            result = verify(self.bundle(voice=voice), "person_a_01",
                            face_bytes=b"face", voice_bytes=b"voice",
                            mode="Hierarchical")

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "IDENTITY_MISMATCH")
        self.assertEqual(result["rejected_at"], "voice")
        self.assertEqual([stage["stage"] for stage in result["stages"]], ["face", "voice"])
        self.assertEqual(result["stages"][0]["predicted_identity"], "person_a_01")
        self.assertEqual(result["stages"][1]["predicted_identity"], "person_d_02")

    def test_hierarchy_rejects_when_early_fusion_disagrees_after_unimodal_acceptance(self):
        fusion = FixedProbabilityModel(
            self.classes, [0.05, 0.90, 0.05]
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([1.0])):
            result = verify(self.bundle(fusion=fusion), "person_a_01",
                            face_bytes=b"face", voice_bytes=b"voice",
                            mode="Hierarchical")

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "IDENTITY_MISMATCH")
        self.assertEqual(result["rejected_at"], "fusion")
        self.assertEqual([stage["stage"] for stage in result["stages"]],
                         ["face", "voice", "fusion"])

    def test_missing_required_input_is_reported_as_invalid_input(self):
        with self.assertRaises(VerificationError) as caught:
            verify(self.bundle(), "person_a_01", mode="Voice Only")

        self.assertEqual(caught.exception.status, "INVALID_INPUT")

    def test_unknown_claim_is_reported_as_invalid_input(self):
        with self.assertRaises(VerificationError) as caught:
            verify(self.bundle(), "unknown_99", face_bytes=b"face", mode="Face Only")

        self.assertEqual(caught.exception.status, "INVALID_INPUT")

    def test_unusable_model_output_fails_as_model_unavailable(self):
        class NoProbabilityModel:
            classes_ = np.asarray(self.classes)

        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            with self.assertRaises(VerificationError) as caught:
                verify(self.bundle(face=NoProbabilityModel()), "person_a_01",
                       face_bytes=b"face", mode="Face Only")

        self.assertEqual(caught.exception.status, "MODEL_UNAVAILABLE")

    def test_nonfinite_model_scores_fail_closed(self):
        model = FixedProbabilityModel(
            self.classes, [float("nan"), 0.5, 0.5]
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            with self.assertRaises(VerificationError) as caught:
                verify(self.bundle(face=model), "person_a_01",
                       face_bytes=b"face", mode="Face Only")

        self.assertEqual(caught.exception.status, "MODEL_UNAVAILABLE")

    def test_mismatch_never_issues_session_or_reaches_command_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = BiometricCommandPipeline(
                session_store=VerifiedSessionStore(ttl_seconds=30, clock=lambda: 100.0),
                clock=lambda: 100.0,
                audit_path=Path(tmp) / "decisions.jsonl",
            )
            model = FixedProbabilityModel(
                self.classes, [0.35, 0.60, 0.05]
            )
            bundle = self.bundle(face=model)
            with patch("biometric.verify.face_features", return_value=np.array([1.0])):
                result = pipeline.verify_identity(
                    bundle, "person_a_01", dataset_source="Team Custom Dataset",
                    model_revision="fixture", mode="Face Only", face_bytes=b"face",
                )

            self.assertIsNone(result["token"])
            self.assertEqual(result["verdict"]["status"], "IDENTITY_MISMATCH")
            with patch("biometric.pipeline.recognize_isolated_command") as recognize:
                denied = pipeline.execute_command(
                    result["token"], bundle=bundle, model_revision="fixture",
                    dataset_source="Team Custom Dataset", command_bundle={"identities": {}},
                    audio_bytes=b"command", users={"person_a_01": {"role": "Admin"}},
                )
            self.assertEqual(denied["action_status"], "DENIED")
            self.assertEqual(denied["permission_status"], "NOT CHECKED")
            recognize.assert_not_called()

    def test_low_confidence_hierarchy_never_issues_admin_session_or_runs_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = VerifiedSessionStore(ttl_seconds=30, clock=lambda: 100.0)
            pipeline = BiometricCommandPipeline(
                session_store=store, clock=lambda: 100.0,
                audit_path=Path(tmp) / "decisions.jsonl",
            )
            voice = FixedProbabilityModel(
                self.classes, [0.4062, 0.3500, 0.2438]
            )
            bundle = self.bundle(voice=voice)
            bundle["voice"]["SVM"]["threshold"] = 0.4625
            with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                    patch("biometric.verify.voice_features", return_value=np.array([2.0])):
                result = pipeline.verify_identity(
                    bundle, "person_a_01", dataset_source="Team Custom Dataset",
                    model_revision="candidate-fixture", mode="Hierarchical",
                    face_bytes=b"face", voice_bytes=b"voice",
                )

            self.assertIsNone(result["token"])
            self.assertIsNone(result["session"])
            self.assertEqual(result["verdict"]["status"], "LOW_CONFIDENCE")
            self.assertEqual(result["verdict"]["rejected_at"], "voice")
            self.assertIsNone(store.get_valid(
                result["token"], dataset_source="Team Custom Dataset",
                model_revision="candidate-fixture",
            ))
            with patch("biometric.pipeline.recognize_isolated_command") as recognize:
                denied = pipeline.execute_command(
                    result["token"], bundle=bundle, model_revision="candidate-fixture",
                    dataset_source="Team Custom Dataset",
                    command_bundle={"identities": {"person_a_01": {}}},
                    audio_bytes=b"command", users={"person_a_01": {"role": "Admin"}},
                )
            self.assertEqual(denied["action_status"], "DENIED")
            self.assertEqual(denied["permission_status"], "NOT CHECKED")
            recognize.assert_not_called()


class FixedFusionEncoder:
    def transform(self, face, voice):
        return np.concatenate([face, voice], axis=1)


if __name__ == "__main__":
    unittest.main()
