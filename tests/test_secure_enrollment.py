"""Secure team enrollment tests; no personal biometric data is loaded."""
import tempfile
import unittest
import json
import base64
import re
import zipfile
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore
from biometric import store


class SecureEnrollmentPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.now = 1000.0
        self.sessions = VerifiedSessionStore(ttl_seconds=120, clock=lambda: self.now)
        self.pipeline = BiometricCommandPipeline(
            session_store=self.sessions,
            clock=lambda: self.now,
            audit_path=Path(self.temp_dir.name) / "audit.jsonl",
        )
        self.revision = "team-model-test-revision"
        self.users = {
            "person_a_01": {"name": "person_a", "role": "Admin"},
            "person_e_01": {"name": "person_e", "role": "Guest"},
        }
        self.bundle = {"classes": ["person_a_01", "person_e_01"]}
        self.accepted = {"claim": "person_e_01", "mode": "Hierarchical",
                         "verified": True,
                         "stages": [{"stage": "face", "accepted": True},
                                    {"stage": "voice", "accepted": True},
                                    {"stage": "fusion", "accepted": True}]}

    def issue(self, identity="person_e_01", mode="Hierarchical"):
        return self.sessions.issue(
            person=identity, mode=mode,
            dataset_source="Team Custom Dataset",
            model_revision=self.revision,
            fingerprint_status="NOT ENROLLED",
        )

    def enroll(self, token, **kwargs):
        values = {
            "face_bytes": b"face-capture",
            "voice_bytes": b"voice-capture",
            "bundle": self.bundle,
            "dataset_source": "Team Custom Dataset",
            "model_revision": self.revision,
            "consent_confirmed": True,
        }
        values.update(kwargs)
        return self.pipeline.enroll_paired_session(token, "person_e_01", **values)

    def test_existing_identity_requires_verified_face_and_voice_before_saving(self):
        token = self.issue()
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.verify", return_value=self.accepted) as verify, \
                patch("biometric.pipeline.add_session", return_value="sample-1") as save:
            result = self.enroll(token)

        self.assertEqual(result["identity"], "person_e_01")
        self.assertEqual(result["saved_session_id"], "sample-1")
        verify.assert_called_once()
        self.assertEqual(verify.call_args.kwargs["mode"], "Hierarchical")
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0], "person_e_01")

    def test_mixed_identity_sample_is_rejected_without_saving(self):
        token = self.issue()
        rejected = {**self.accepted, "verified": False, "rejected_at": "voice"}
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.verify", return_value=rejected), \
                patch("biometric.pipeline.add_session") as save:
            with self.assertRaisesRegex(ValueError, "did not verify"):
                self.enroll(token)
        save.assert_not_called()


    def test_missing_consent_or_expired_session_is_rejected(self):
        token = self.issue()
        with patch("biometric.pipeline.list_users", return_value=self.users):
            with self.assertRaisesRegex(ValueError, "consent"):
                self.enroll(token, consent_confirmed=False)
            self.now += 121
            with self.assertRaisesRegex(ValueError, "current hierarchical"):
                self.enroll(token)

    def test_new_identity_enrollment_requires_verified_admin_and_present_owner(self):
        token = self.issue("person_a_01")
        users = {**self.users, "new_member": {"name": "New", "role": "Guest"}}
        bundle = {"classes": ["person_a_01", "person_e_01"]}
        with patch("biometric.pipeline.list_users", return_value=users), \
                patch("biometric.pipeline.add_session", return_value="sample-new") as save:
            with self.assertRaisesRegex(ValueError, "owner is present"):
                self.pipeline.enroll_paired_session(
                    token, "new_member", face_bytes=b"f", voice_bytes=b"v",
                    bundle=bundle, dataset_source="Team Custom Dataset",
                    model_revision=self.revision, consent_confirmed=True,
                )
            result = self.pipeline.enroll_paired_session(
                token, "new_member", face_bytes=b"f", voice_bytes=b"v",
                bundle=bundle, dataset_source="Team Custom Dataset",
                model_revision=self.revision, consent_confirmed=True,
                owner_present_confirmed=True,
            )
        self.assertEqual(result["enrollment_type"], "admin_supervised_initial")
        self.assertEqual(save.call_args.kwargs["metadata"]["authorized_by"], "person_a_01")

    def test_non_admin_cannot_register_future_identity(self):
        token = self.issue("person_e_01")
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.save_user") as save:
            with self.assertRaisesRegex(ValueError, "registered Admin"):
                self.pipeline.register_identity(
                    token, "new_member", "New Member", "Guest",
                    dataset_source="Team Custom Dataset",
                    model_revision=self.revision, consent_confirmed=True,
                )
        save.assert_not_called()

    def test_admin_registration_creates_only_new_consented_identity(self):
        token = self.issue("person_a_01")
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.save_user") as save:
            result = self.pipeline.register_identity(
                token, "new_member", "New Member", "Guest",
                dataset_source="Team Custom Dataset",
                model_revision=self.revision, consent_confirmed=True,
            )
        self.assertEqual(result, {"identity": "new_member", "authorized_by": "person_a_01"})
        save.assert_called_once_with("new_member", "New Member", "Guest")

    def test_new_identity_fingerprint_assignment_requires_admin_and_only_updates_simulation(self):
        token = self.issue("person_a_01")
        users = {**self.users, "new_member": {"name": "New", "role": "Guest"}}
        registry = Mock()
        registry.assign_next_registered_identity.return_value = {
            "identityguard_identity_id": "new_member", "source_subject_id": "12",
        }
        with patch("biometric.pipeline.list_users", return_value=users):
            result = self.pipeline.assign_identity_fingerprint_simulation(
                token, "new_member", dataset_source="Team Custom Dataset",
                model_revision=self.revision, explicit_confirmation=True,
                registry=registry,
            )

        self.assertEqual(result["source_subject_id"], "12")
        registry.assign_next_registered_identity.assert_called_once_with(
            "new_member", administrator_id="person_a_01", explicit_confirmation=True,
        )
        self.assertEqual(len(self.sessions._records), 1)

        guest_token = self.issue("person_e_01")
        registry.assign_next_registered_identity.reset_mock()
        with patch("biometric.pipeline.list_users", return_value=users):
            with self.assertRaisesRegex(ValueError, "registered Admin"):
                self.pipeline.assign_identity_fingerprint_simulation(
                    guest_token, "new_member", dataset_source="Team Custom Dataset",
                    model_revision=self.revision, explicit_confirmation=True,
                    registry=registry,
                )
        registry.assign_next_registered_identity.assert_not_called()

    def test_remote_invite_review_registers_guest_without_issuing_authentication(self):
        from biometric import remote_registration, training_intake

        data = Path(self.temp_dir.name) / "remote-data"
        registered = {}
        def current_users():
            return {**self.users, **registered}
        with patch("biometric.pipeline.list_users", side_effect=current_users), \
                patch("biometric.training_intake.list_users", side_effect=current_users), \
                patch("biometric.pipeline.save_user",
                      side_effect=lambda identity, name, role: registered.update(
                          {identity: {"name": name, "role": role}})), \
                patch.object(remote_registration, "DATA", data), \
                patch.object(remote_registration, "REGISTRY_PATH", data / "invites.json"), \
                patch.object(training_intake, "DATA", data), \
                patch.object(self.pipeline, "assign_identity_fingerprint_simulation",
                             return_value={"source_subject_id": "synthetic-99"}) as assign_simulated:
            token = self.issue("person_a_01")
            package, details = self.pipeline.issue_remote_identity_invitation(
                token, "person_c_01", "Person_C", role="Guest", partition="train",
                dataset_source="Team Custom Dataset", model_revision=self.revision,
            )
            invitation_row = json.loads((data / "invites.json").read_text())["invitations"][0]
            consent_timestamp = (
                datetime.fromisoformat(invitation_row["issued_at_utc"]) + timedelta(seconds=1)
            ).isoformat()
            with zipfile.ZipFile(BytesIO(package)) as archive:
                html = archive.read("index.html").decode("utf-8")
            start = html.index("const invite=") + len("const invite=")
            end = html.index(";\nconst consent", start)
            invite = json.loads(html[start:end])
            payload = json.dumps({
                "format": remote_registration.SUBMISSION_FORMAT,
                "invitation_id": invite["invitation_id"], "token": invite["token"],
                "identity_id": "person_c_01", "display_name": "Person_C",
                "consent_confirmed": True, "consent_timestamp_utc": consent_timestamp,
                "face": {"data_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nremote-face").decode()},
                "voice": {"data_base64": base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEremote-voice").decode()},
            }).encode()
            pending = self.pipeline.quarantine_remote_identity_response(
                token, payload, dataset_source="Team Custom Dataset",
                model_revision=self.revision,
            )
            result = self.pipeline.finalize_remote_identity_registration(
                token, pending["submission_id"],
                dataset_source="Team Custom Dataset", model_revision=self.revision,
                identity_decision="APPROVED", quality_decision="APPROVED",
                identity_reviewer_id="identity-reviewer-remote",
                quality_reviewer_id="quality-reviewer-remote",
                identity_evidence_reference="independent-id-check-22",
                quality_review_notes="Synthetic remote face and voice are clear.",
                identity_authorization_reference="institution-proof-22",
            )
            approved = training_intake.load_approved_training_intake()

        self.assertEqual(details["identity_id"], "person_c_01")
        self.assertEqual(registered["person_c_01"]["role"], "Guest")
        self.assertEqual(result["status"], "REGISTERED_PENDING_MODEL_EVALUATION")
        self.assertIsNone(result["token"])
        self.assertIsNone(result["session"])
        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0]["person"], "person_c_01")
        self.assertEqual(approved[0]["training_partition"], "train")
        self.assertEqual(len(self.sessions._records), 1)
        assign_simulated.assert_called_once_with(
            token, "person_c_01", dataset_source="Team Custom Dataset",
            model_revision=self.revision, explicit_confirmation=True,
        )

    def test_registration_cannot_overwrite_an_existing_identity_record(self):
        token = self.issue("person_a_01")
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.pipeline.save_user") as save:
            with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
                self.pipeline.register_identity(
                    token, "person_e_01", "Person_E", "Admin",
                    dataset_source="Team Custom Dataset",
                    model_revision=self.revision, consent_confirmed=True,
                )
        save.assert_not_called()


class EvaluationQuarantineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.data_root = Path(self.temp_dir.name) / "data"
        self.pipeline = BiometricCommandPipeline(
            session_store=VerifiedSessionStore(clock=lambda: 1000.0),
            clock=lambda: 1000.0,
            audit_path=Path(self.temp_dir.name) / "audit.jsonl",
        )
        self.users = {
            "person_a_01": {"name": "Person_A", "role": "Admin"},
            "person_d_02": {"name": "Person_D", "role": "Guest"},
            "person_e_01": {"name": "Ashley", "role": "Guest"},
        }
        self.face_bytes = b"\x89PNG\r\n\x1a\nsynthetic-face"
        self.voice_bytes = b"RIFF\x00\x00\x00\x00WAVEsynthetic-voice"

    def collect(self, **overrides):
        values = {
            "face_bytes": self.face_bytes,
            "voice_bytes": self.voice_bytes,
            "dataset_source": "Team Custom Dataset",
            "consent_confirmed": True,
            "owner_present_confirmed": True,
            "collector_id": "operator-test-1",
        }
        values.update(overrides)
        return self.pipeline.collect_evaluation_sample("person_a_01", **values)

    def test_capture_is_quarantined_without_auth_session_or_training_enrollment(self):
        with patch("biometric.pipeline.list_users", return_value=self.users), \
                patch("biometric.store.list_users", return_value=self.users), \
                patch.object(store, "DATA", self.data_root), \
                patch("biometric.store.face_features", side_effect=AssertionError("feature extraction")), \
                patch("biometric.store.voice_features", side_effect=AssertionError("feature extraction")):
            result = self.collect()
            self.assertEqual(store.sessions(), [])
        sample_dir = self.data_root / "evaluation_quarantine" / "person_a_01" / result["sample_id"]
        metadata = json.loads((sample_dir / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual((sample_dir / "face.png").read_bytes(), self.face_bytes)
        self.assertEqual((sample_dir / "voice.wav").read_bytes(), self.voice_bytes)
        self.assertEqual(metadata["identity_review_status"], "PENDING_REVIEW")
        self.assertEqual(metadata["quality_review_status"], "PENDING_HUMAN_REVIEW")
        self.assertFalse(metadata["eligible_for_training"])
        self.assertEqual(metadata["consent_scope"], "evaluation_only")
        self.assertEqual(metadata["collector_id"], "operator-test-1")
        self.assertIsNone(result["token"])
        self.assertIsNone(result["session"])
        self.assertEqual(len(self.pipeline.sessions._records), 0)

    def test_quarantine_capture_requires_consent_owner_presence_and_collector(self):
        with patch("biometric.pipeline.list_users", return_value=self.users):
            for kwargs, message in (
                ({"consent_confirmed": False}, "consent"),
                ({"owner_present_confirmed": False}, "present"),
                ({"collector_id": ""}, "collector"),
                ({"dataset_source": "RAVDESS"}, "Team Custom Dataset"),
            ):
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        self.collect(**kwargs)

    def test_quarantine_capture_rejects_unknown_identity_and_invalid_media_headers(self):
        with patch("biometric.pipeline.list_users", return_value=self.users):
            with self.assertRaisesRegex(ValueError, "registered identity"):
                self.pipeline.collect_evaluation_sample(
                    "duplicate_person_a", face_bytes=self.face_bytes,
                    voice_bytes=self.voice_bytes, dataset_source="Team Custom Dataset",
                    consent_confirmed=True, owner_present_confirmed=True,
                    collector_id="operator-test-1",
                )
            with self.assertRaisesRegex(ValueError, "face image"):
                self.collect(face_bytes=b"not-an-image")
            with self.assertRaisesRegex(ValueError, "WAV"):
                self.collect(voice_bytes=b"not-a-wave-file")


class DuplicatePairedSampleTests(unittest.TestCase):
    def test_duplicate_face_or_voice_sample_is_rejected_before_a_second_session_is_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(store, "DATA", root / "data"), \
                    patch.object(store, "ARTIFACTS", root / "artifacts"), \
                    patch("biometric.store.face_features"), \
                    patch("biometric.store.voice_features"):
                store.save_user("person_01", "Person One", "Guest")
                store.add_session("person_01", b"face-1", b"voice-1")
                with self.assertRaisesRegex(ValueError, "already been enrolled"):
                    store.add_session("person_01", b"face-1", b"voice-2")
                with self.assertRaisesRegex(ValueError, "voice sample has already been enrolled"):
                    store.add_session("person_01", b"face-2", b"voice-1")


if __name__ == "__main__":
    unittest.main()
