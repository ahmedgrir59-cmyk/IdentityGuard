"""Admin management may collect training samples without biometric verification.

No real faces, voices or user files are loaded by these tests.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore


class AdminSupervisedCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.time = 100.0
        self.sessions = VerifiedSessionStore(clock=lambda: self.time, ttl_seconds=60)
        self.pipeline = BiometricCommandPipeline(
            session_store=self.sessions, clock=lambda: self.time,
            audit_path=Path(temp.name) / "audit.jsonl",
        )
        self.users = {
            "person_a_01": {"name": "Person_A", "role": "Admin"},
            "person_e_01": {"name": "Ashley", "role": "Guest"},
            "new_04": {"name": "Fourth Person", "role": "Guest"},
        }
        self.admin = self.sessions.issue(
            person="person_a_01", mode="Hierarchical", dataset_source="Team Custom Dataset",
            model_revision="original-model", fingerprint_status="NOT ENROLLED",
        )

    def capture(self, *, token=None, person="person_e_01", **changes):
        args = dict(
            admin_token=self.admin if token is None else token,
            model_revision="original-model", face_bytes=b"synthetic-face",
            voice_bytes=b"synthetic-voice", dataset_source="Team Custom Dataset",
            partition="train", consent_confirmed=True,
            consent_evidence_reference="consent-ref", owner_present_confirmed=True,
            identity_authorization_method="in_person_institution_id_checked",
            identity_authorization_reference="witnessed-owner-ref",
            collector_id="collector-1",
        )
        args.update(changes)
        return self.pipeline.collect_training_sample(person, **args)

    def test_existing_person_capture_never_calls_biometric_verifier(self):
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.verify", side_effect=AssertionError("should not verify")), \
                patch("biometric.pipeline.collect_training_intake_sample", return_value="pending-1") as store:
            result = self.capture()
        self.assertEqual(result["identity"], "person_e_01")
        self.assertEqual(result["status"], "PENDING_REVIEW")
        self.assertFalse(result["training_eligible"])
        self.assertIsNone(result["token"])
        self.assertIsNone(result["session"])
        self.assertEqual(store.call_args.kwargs["partition"], "train")

    def test_newly_registered_fourth_person_is_supported_without_code_changes(self):
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.verify", side_effect=AssertionError("should not verify")), \
                patch("biometric.pipeline.collect_training_intake_sample", return_value="pending-4"):
            result = self.capture(person="new_04", partition="validation")
        self.assertEqual(result["identity"], "new_04")
        self.assertEqual(result["partition"], "validation")
        self.assertEqual(result["status"], "PENDING_REVIEW")

    def test_recovery_admin_can_capture_without_hierarchical_verification(self):
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch.object(self.pipeline.admin_recovery, "get_valid", return_value={
                    "person": "person_a_01", "mode": "Admin Recovery", "session_ref": "rec-session",
                    "management_only": True,
                }), \
                patch("biometric.pipeline.verify", side_effect=AssertionError("should not verify")), \
                patch("biometric.pipeline.collect_training_intake_sample", return_value="pending-r"):
            result = self.capture(token="management-recovery-token")
        self.assertEqual(result["status"], "PENDING_REVIEW")
        self.assertFalse(result["training_eligible"])

    def test_guest_and_unknown_token_cannot_collect_as_admin(self):
        guest_token = self.sessions.issue(
            person="person_e_01", mode="Hierarchical", dataset_source="Team Custom Dataset",
            model_revision="original-model", fingerprint_status="NOT ENROLLED",
        )
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.collect_training_intake_sample") as store:
            for token in (guest_token, "bogus-token"):
                with self.subTest(token=token), self.assertRaisesRegex(ValueError, "Admin"):
                    self.capture(token=token)
        store.assert_not_called()

    def test_ui_routes_admin_capture_to_quarantine_not_direct_enrollment(self):
        app = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
        capture_section = app.split('with right:', 1)[1].split('Collect evaluation-only sample', 1)[0]
        self.assertIn("enrollment_pipeline.collect_training_sample(", capture_section)
        self.assertNotIn("enrollment_pipeline.enroll_paired_session(", capture_section)
        self.assertIn("Prior biometric VERIFY is not required", app)


if __name__ == "__main__":
    unittest.main()
