"""Tests for independent, non-session flexible biometric checks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biometric import pipeline as pipeline_module
from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore
from biometric.verify import verify, verify_selected_factors


class ProbabilityModel:
    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, values):
        return np.tile(self.probabilities, (len(values), 1))


class FusionEncoder:
    def transform(self, face, voice):
        return np.concatenate([face, voice], axis=1)


class FlexibleVerificationTests(unittest.TestCase):
    identities = ["person_a_01", "person_d_02", "person_e_01"]

    def bundle(self, *, fingerprint=True, face_prob=None, voice_prob=None,
               fingerprint_prob=None):
        def branch(prob):
            return {"SVM": {"model": ProbabilityModel(self.identities, prob),
                            "threshold": 0.5}}

        result = {
            "classes": self.identities,
            "selected": {name: "SVM" for name in ("face", "voice", "fusion", "fingerprint")},
            "face": branch(face_prob or [0.8, 0.1, 0.1]),
            "voice": branch(voice_prob or [0.8, 0.1, 0.1]),
            "fusion": branch([0.8, 0.1, 0.1]),
            "fusion_encoder": FusionEncoder(),
            "has_fingerprints": fingerprint,
        }
        if fingerprint:
            result["fingerprint"] = branch(fingerprint_prob or [0.8, 0.1, 0.1])
        return result

    def test_stale_cached_pipeline_is_rebuilt_when_flexible_api_is_missing(self):
        class LegacyCachedPipeline:
            pass

        current = BiometricCommandPipeline(audit_path=Path(tempfile.gettempdir()) / "unused-audit.jsonl")
        rebuild_calls = []

        def rebuild():
            rebuild_calls.append(True)
            return current

        compatible = pipeline_module.ensure_flexible_verification_api(
            LegacyCachedPipeline(), rebuild,
        )

        self.assertIs(compatible, current)
        self.assertTrue(callable(getattr(compatible, "verify_factors", None)))
        self.assertEqual(rebuild_calls, [True])

    def test_all_seven_nonempty_factor_combinations_accept_when_every_factor_matches(self):
        combinations = (
            ("face",), ("voice",), ("fingerprint",),
            ("face", "voice"), ("face", "fingerprint"),
            ("voice", "fingerprint"), ("face", "voice", "fingerprint"),
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([2.0])), \
                patch("biometric.verify.fingerprint_features", return_value=np.array([3.0])):
            for factors in combinations:
                with self.subTest(factors=factors):
                    result = verify_selected_factors(
                        self.bundle(), "person_a_01", selected_factors=factors,
                        face_bytes=b"face", voice_bytes=b"voice",
                        fingerprint_bytes=b"fingerprint",
                    )
                    self.assertTrue(result["accepted"])
                    self.assertEqual(result["status"], "VERIFICATION_SUCCESS")
                    self.assertEqual(tuple(row["factor"] for row in result["factors"]), factors)
                    self.assertTrue(all(row["accepted"] for row in result["factors"]))

    def test_all_seven_combinations_respect_unenrolled_fingerprint_availability(self):
        combinations = (
            (("face",), True), (("voice",), True), (("fingerprint",), False),
            (("face", "voice"), True), (("face", "fingerprint"), False),
            (("voice", "fingerprint"), False),
            (("face", "voice", "fingerprint"), False),
        )
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([2.0])):
            for factors, should_accept in combinations:
                with self.subTest(factors=factors):
                    result = verify_selected_factors(
                        self.bundle(fingerprint=False), "person_a_01",
                        selected_factors=factors, face_bytes=b"face", voice_bytes=b"voice",
                    )
                    self.assertEqual(result["accepted"], should_accept)
                    if "fingerprint" in factors:
                        self.assertEqual(
                            next(row["status"] for row in result["factors"]
                                 if row["factor"] == "fingerprint"),
                            "NOT ENROLLED",
                        )

    def test_any_selected_factor_failure_rejects_the_combination(self):
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([2.0])):
            result = verify_selected_factors(
                self.bundle(voice_prob=[0.1, 0.8, 0.1]), "person_a_01",
                selected_factors=("face", "voice"), face_bytes=b"face", voice_bytes=b"voice",
            )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "IDENTITY_MISMATCH")
        self.assertEqual(result["factors"][1]["predicted_identity"], "person_d_02")

    def test_unenrolled_fingerprint_is_reported_and_rejects_selection(self):
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            result = verify_selected_factors(
                self.bundle(fingerprint=False), "person_a_01",
                selected_factors=("face", "fingerprint"), face_bytes=b"face",
            )
        fingerprint = result["factors"][1]
        self.assertFalse(result["accepted"])
        self.assertEqual(fingerprint["status"], "NOT ENROLLED")
        self.assertIsNone(fingerprint["predicted_identity"])
        self.assertIsNone(fingerprint["score"])

    def test_missing_selected_input_is_not_skipped(self):
        with patch("biometric.verify.face_features", return_value=np.array([1.0])):
            result = verify_selected_factors(
                self.bundle(), "person_a_01", selected_factors=("face", "voice"),
                face_bytes=b"face",
            )
        self.assertFalse(result["accepted"])
        self.assertTrue(result["factors"][0]["accepted"])
        self.assertEqual(result["factors"][1]["status"], "INVALID_INPUT")
        self.assertFalse(result["factors"][1]["accepted"])

    def test_empty_factor_selection_is_invalid(self):
        with self.assertRaises(ValueError):
            verify_selected_factors(self.bundle(), "person_a_01", selected_factors=())

    def test_flexible_check_invalidates_old_session_and_never_issues_a_new_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = VerifiedSessionStore(ttl_seconds=30, clock=lambda: 100.0)
            pipeline = BiometricCommandPipeline(
                session_store=store, clock=lambda: 100.0,
                audit_path=Path(tmp) / "decisions.jsonl",
            )
            old_token = store.issue(
                person="person_a_01", mode="Hierarchical", dataset_source="Team Custom Dataset",
                model_revision="fixture", fingerprint_status="NOT ENROLLED",
            )
            with patch("biometric.verify.face_features", return_value=np.array([1.0])):
                result = pipeline.verify_factors(
                    self.bundle(fingerprint=False), "person_a_01",
                    selected_factors=("face",), face_bytes=b"face",
                    dataset_source="Team Custom Dataset", model_revision="fixture",
                    invalidate_token=old_token,
                )
            self.assertIsNone(result["token"])
            self.assertIsNone(result["session"])
            self.assertIsNone(pipeline.get_session(
                old_token, dataset_source="Team Custom Dataset", model_revision="fixture",
            ))
            with patch("biometric.pipeline.recognize_isolated_command") as recognize:
                denied = pipeline.execute_command(
                    result["token"], bundle=self.bundle(), model_revision="fixture",
                    dataset_source="Team Custom Dataset", command_bundle={"identities": {}},
                    audio_bytes=b"dashboard", users={"person_a_01": {"role": "Admin"}},
                )
            self.assertEqual(denied["action_status"], "DENIED")
            recognize.assert_not_called()

    def test_early_fusion_remains_feature_level(self):
        bundle = self.bundle()
        with patch("biometric.verify.face_features", return_value=np.array([1.0])), \
                patch("biometric.verify.voice_features", return_value=np.array([2.0])), \
                patch.object(bundle["fusion_encoder"], "transform",
                             wraps=bundle["fusion_encoder"].transform) as fusion:
            result = verify(
                bundle, "person_a_01", mode="Early Fusion",
                face_bytes=b"face", voice_bytes=b"voice",
            )
        self.assertTrue(result["verified"])
        self.assertEqual([row["stage"] for row in result["stages"]], ["fusion"])
        fusion.assert_called_once()


if __name__ == "__main__":
    unittest.main()
