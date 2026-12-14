import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore


class UnifiedPipelineTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.store = VerifiedSessionStore(ttl_seconds=10, clock=lambda: self.now)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.pipeline = BiometricCommandPipeline(
            session_store=self.store, clock=lambda: self.now,
            audit_path=Path(self.temp_dir.name) / "decisions.jsonl",
        )
        self.bundle = {"classes": ["admin_01", "guest_02"], "has_fingerprints": False}
        self.revision = "team-model-sha256:abc"

    def _verified(self, *, identity="admin_01", fingerprint=False):
        verdict = {"claim": identity, "mode": "Hierarchical", "verified": True,
                   "stages": [{"stage": "face", "accepted": True},
                              {"stage": "voice", "accepted": True},
                              {"stage": "fusion", "accepted": True}]}
        with patch("biometric.pipeline.verify", return_value=verdict):
            return self.pipeline.verify_identity(
                self.bundle, identity, dataset_source="Team Custom Dataset",
                model_revision=self.revision, mode="Hierarchical",
                face_bytes=b"face", voice_bytes=b"voice",
                require_fingerprint=fingerprint,
            )

    def test_only_a_verified_identity_receives_an_opaque_short_lived_token(self):
        accepted = self._verified()
        self.assertTrue(accepted["verdict"]["verified"])
        self.assertTrue(accepted["token"])
        self.assertNotEqual(accepted["token"], "admin_01")
        self.assertEqual(accepted["session"]["person"], "admin_01")
        rejected_verdict = {"claim": "admin_01", "mode": "Hierarchical",
                            "verified": False, "stages": []}
        with patch("biometric.pipeline.verify", return_value=rejected_verdict):
            rejected = self.pipeline.verify_identity(
                self.bundle, "admin_01", dataset_source="Team Custom Dataset",
                model_revision=self.revision, mode="Hierarchical",
                face_bytes=b"wrong", voice_bytes=b"wrong",
            )
        self.assertIsNone(rejected["token"])

    def test_expired_or_model_mismatched_token_is_rejected(self):
        token = self._verified()["token"]
        self.now += 11
        expired = self.store.get_valid(token, dataset_source="Team Custom Dataset",
                                       model_revision=self.revision)
        self.assertIsNone(expired)

        self.now = 2000.0
        token = self._verified()["token"]
        stale = self.store.get_valid(token, dataset_source="Team Custom Dataset",
                                     model_revision="team-model-sha256:changed")
        self.assertIsNone(stale)

    def test_a_required_missing_fingerprint_never_issues_a_token(self):
        with self.assertRaisesRegex(ValueError, "Fingerprint models are not ready"):
            self.pipeline.verify_identity(
                self.bundle, "admin_01", dataset_source="Team Custom Dataset",
                model_revision=self.revision, mode="Hierarchical",
                face_bytes=b"face", voice_bytes=b"voice", require_fingerprint=True,
            )

    def test_a_required_fingerprint_without_an_accepted_stage_never_issues_a_token(self):
        verdict = {"claim": "admin_01", "mode": "Hierarchical", "verified": True,
                   "stages": [{"stage": "face", "accepted": True},
                              {"stage": "voice", "accepted": True},
                              {"stage": "fusion", "accepted": True}]}
        with patch("biometric.pipeline.verify", return_value=verdict):
            result = self.pipeline.verify_identity(
                self.bundle, "admin_01", dataset_source="Team Custom Dataset",
                model_revision=self.revision, mode="Hierarchical",
                face_bytes=b"face", voice_bytes=b"voice", fingerprint_bytes=b"print",
                require_fingerprint=True,
            )
        self.assertIsNone(result["token"])
        self.assertEqual(result["fingerprint_status"], "REJECTED")

    def test_fingerprint_acceptance_and_rejection_control_token_issue(self):
        fingerprint_bundle = {**self.bundle, "has_fingerprints": True}
        for accepted, expected_token in ((True, True), (False, False)):
            verdict = {"claim": "admin_01", "mode": "Hierarchical",
                       "verified": accepted,
                       "rejected_at": None if accepted else "fingerprint",
                       "stages": [{"stage": "face", "accepted": True},
                                  {"stage": "voice", "accepted": True},
                                  {"stage": "fusion", "accepted": True},
                                  {"stage": "fingerprint", "accepted": accepted}]}
            with patch("biometric.pipeline.verify", return_value=verdict):
                result = self.pipeline.verify_identity(
                    fingerprint_bundle, "admin_01",
                    dataset_source="Team Custom Dataset", model_revision=self.revision,
                    mode="Hierarchical", face_bytes=b"face", voice_bytes=b"voice",
                    fingerprint_bytes=b"fingerprint", require_fingerprint=True,
                )
            self.assertEqual(bool(result["token"]), expected_token)
            self.assertEqual(result["fingerprint_status"],
                             "VERIFIED" if accepted else "REJECTED")

    def test_command_without_hierarchical_team_session_is_denied_before_recognition(self):
        with patch("biometric.pipeline.recognize_isolated_command") as recognize:
            result = self.pipeline.execute_command(
                "forged-token", bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset", command_bundle={},
                audio_bytes=b"spoken command", users={"admin_01": {"role": "Admin"}},
            )
        self.assertEqual(result["action_status"], "DENIED")
        recognize.assert_not_called()

    def test_wrong_command_speaker_is_denied_before_command_recognition(self):
        token = self._verified()["token"]
        rejected_voice = {"claim": "admin_01", "mode": "Voice Only", "verified": False,
                          "stages": [{"stage": "voice", "accepted": False}]}
        with patch("biometric.pipeline.verify", return_value=rejected_voice), \
                patch("biometric.pipeline.recognize_isolated_command") as recognize:
            result = self.pipeline.execute_command(
                token, bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset",
                command_bundle={"identities": {"admin_01": {}}},
                audio_bytes=b"other speaker", users={"admin_01": {"role": "Admin"}},
            )
        self.assertEqual(result["identity_status"], "REJECTED")
        self.assertEqual(result["action_status"], "DENIED")
        recognize.assert_not_called()

    def test_face_only_session_cannot_unlock_commands(self):
        verdict = {"claim": "admin_01", "mode": "Face Only", "verified": True,
                   "stages": [{"stage": "face", "accepted": True}]}
        with patch("biometric.pipeline.verify", return_value=verdict):
            token = self.pipeline.verify_identity(
                self.bundle, "admin_01", dataset_source="Team Custom Dataset",
                model_revision=self.revision, mode="Face Only", face_bytes=b"face",
            )["token"]
        with patch("biometric.pipeline.recognize_isolated_command") as recognize:
            result = self.pipeline.execute_command(
                token, bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset",
                command_bundle={"identities": {"admin_01": {}}},
                audio_bytes=b"audio", users={"admin_01": {"role": "Admin"}},
            )
        self.assertEqual(result["action_status"], "DENIED")
        recognize.assert_not_called()

    def test_authorized_word_executes_only_after_identity_and_permission(self):
        token = self._verified()["token"]
        accepted_voice = {"claim": "admin_01", "mode": "Voice Only", "verified": True,
                          "stages": [{"stage": "voice", "accepted": True}]}
        recognized = {"command": "OPEN_DASHBOARD", "spoken_word": "dashboard",
                      "confidence": 0.93, "accepted": True}
        with patch("biometric.pipeline.verify", return_value=accepted_voice), \
                patch("biometric.pipeline.recognize_isolated_command", return_value=recognized) as recognize:
            result = self.pipeline.execute_command(
                token, bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset", command_bundle={"identities": {"admin_01": {}}},
                audio_bytes=b"owner speaking dashboard",
                users={"admin_01": {"role": "Admin"}},
            )
        self.assertEqual(result["action_status"], "EXECUTED")
        self.assertEqual(result["permission_status"], "AUTHORIZED")
        self.assertEqual(result["verified_identity"], "admin_01")
        recognize.assert_called_once()

    def test_successful_lock_action_revokes_the_short_lived_session(self):
        token = self._verified()["token"]
        accepted_voice = {"claim": "admin_01", "mode": "Voice Only", "verified": True,
                          "stages": [{"stage": "voice", "accepted": True}]}
        recognized = {"command": "LOCK_SESSION", "spoken_word": "lock",
                      "confidence": 0.95, "accepted": True}
        with patch("biometric.pipeline.verify", return_value=accepted_voice), \
                patch("biometric.pipeline.recognize_isolated_command", return_value=recognized):
            result = self.pipeline.execute_command(
                token, bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset",
                command_bundle={"identities": {"admin_01": {}}},
                audio_bytes=b"owner says lock", users={"admin_01": {"role": "Admin"}},
            )
        self.assertEqual(result["action_status"], "EXECUTED")
        self.assertIsNone(self.store.get_valid(token, dataset_source="Team Custom Dataset",
                                               model_revision=self.revision))

    def test_command_enrollment_uses_verified_identity_and_rejects_other_speaker(self):
        token = self._verified()["token"]
        rejected_voice = {"claim": "admin_01", "mode": "Voice Only", "verified": False,
                          "stages": [{"stage": "voice", "accepted": False}]}
        with patch("biometric.pipeline.verify", return_value=rejected_voice), \
                patch("biometric.pipeline.validate_isolated_word_audio", return_value={}), \
                patch("biometric.pipeline.add_isolated_command_audio") as save_sample:
            with self.assertRaisesRegex(ValueError, "speaker did not match"):
                self.pipeline.enroll_isolated_command(
                    token, "OPEN_DASHBOARD", b"other speaker", bundle=self.bundle,
                    dataset_source="Team Custom Dataset", model_revision=self.revision,
                    word_reviewed=True, consent_confirmed=True,
                )
        save_sample.assert_not_called()

        accepted_voice = {"claim": "admin_01", "mode": "Voice Only", "verified": True,
                          "stages": [{"stage": "voice", "accepted": True}]}
        with patch("biometric.pipeline.verify", return_value=accepted_voice), \
                patch("biometric.pipeline.validate_isolated_word_audio", return_value={}), \
                patch("biometric.pipeline.add_isolated_command_audio",
                      return_value="data/commands_isolated/OPEN_DASHBOARD/admin_01/sample.wav") as save_sample:
            saved = self.pipeline.enroll_isolated_command(
                token, "OPEN_DASHBOARD", b"owner speaker", bundle=self.bundle,
                dataset_source="Team Custom Dataset", model_revision=self.revision,
                    word_reviewed=True, consent_confirmed=True,
            )
        self.assertEqual(saved["identity"], "admin_01")
        save_sample.assert_called_once()

    def test_local_command_enrollment_requires_explicit_recording_consent(self):
        token = self._verified()
        with patch("biometric.pipeline.add_isolated_command_audio") as save_sample:
            with self.assertRaisesRegex(ValueError, "explicit.*consent"):
                self.pipeline.enroll_isolated_command(
                    token["token"], "OPEN_DASHBOARD", b"owner speaker",
                    bundle=self.bundle, dataset_source="Team Custom Dataset",
                    model_revision=self.revision, word_reviewed=True,
                    consent_confirmed=False,
                )
        save_sample.assert_not_called()

    def test_admin_command_enrollment_requires_target_consent(self):
        token = self.store.issue(
            person="person_a_01", mode="Hierarchical", dataset_source="Team Custom Dataset",
            model_revision=self.revision, fingerprint_status="NOT ENROLLED",
        )
        with patch("biometric.pipeline.add_isolated_command_audio") as save_sample:
            with self.assertRaisesRegex(ValueError, "explicit.*consent"):
                self.pipeline.enroll_isolated_command_admin(
                    token, "person_d_02", "VIEW_REPORT", b"target voice",
                    bundle=self.bundle, dataset_source="Team Custom Dataset",
                    model_revision=self.revision, word_reviewed=True,
                    consent_confirmed=False,
                )
        save_sample.assert_not_called()

    def test_admin_enrollment_requires_admin_session_review_and_target_voice(self):
        token = self.store.issue(person="admin_01", mode="Hierarchical",
                                 dataset_source="Team Custom Dataset",
                                 model_revision=self.revision,
                                 fingerprint_status="NOT ENROLLED")
        roles = {"admin_01": {"role": "Admin"}, "guest_02": {"role": "Guest"}}
        valid_voice = {"verified": True, "stages": [{"stage": "voice", "accepted": True}]}
        with patch("biometric.pipeline.list_users", return_value=roles), \
                patch("biometric.pipeline.validate_isolated_word_audio", return_value={"duration_seconds": 1}), \
                patch("biometric.pipeline.verify", return_value=valid_voice), \
                patch("biometric.pipeline.add_isolated_command_audio", return_value="clip.wav") as save:
            result = self.pipeline.enroll_isolated_command_admin(
                token, "guest_02", "VIEW_REPORT", b"audio", bundle=self.bundle,
                dataset_source="Team Custom Dataset", model_revision=self.revision,
                word_reviewed=True, consent_confirmed=True,
            )
        self.assertEqual(result["identity"], "guest_02")
        self.assertEqual(result["enrollment_admin"], "admin_01")
        save.assert_called_once()

        with patch("biometric.pipeline.list_users", return_value=roles), \
                patch("biometric.pipeline.validate_isolated_word_audio", return_value={}), \
                patch("biometric.pipeline.verify", return_value={"verified": False}), \
                patch("biometric.pipeline.add_isolated_command_audio") as save:
            with self.assertRaisesRegex(ValueError, "voice did not match"):
                self.pipeline.enroll_isolated_command_admin(
                    token, "guest_02", "VIEW_REPORT", b"another speaker", bundle=self.bundle,
                    dataset_source="Team Custom Dataset", model_revision=self.revision,
                    word_reviewed=True, consent_confirmed=True,
                )
        save.assert_not_called()

        guest_token = self.store.issue(person="guest_02", mode="Hierarchical",
                                      dataset_source="Team Custom Dataset",
                                      model_revision=self.revision,
                                      fingerprint_status="NOT ENROLLED")
        with patch("biometric.pipeline.list_users", return_value=roles):
            with self.assertRaisesRegex(ValueError, "registered Admin"):
                self.pipeline.create_offline_command_package(
                    guest_token, "admin_01", dataset_source="Team Custom Dataset",
                    model_revision=self.revision,
                )

    def test_offline_package_and_import_are_bound_to_verified_admin_and_reviewed_clips(self):
        token = self.store.issue(person="admin_01", mode="Hierarchical",
                                 dataset_source="Team Custom Dataset",
                                 model_revision=self.revision,
                                 fingerprint_status="NOT ENROLLED")
        roles = {"admin_01": {"role": "Admin"}, "guest_02": {"role": "Guest"}}
        with patch("biometric.pipeline.list_users", return_value=roles), \
                patch("biometric.pipeline.issue_offline_package", return_value=(b"private zip", {"package_id": "x"})) as issue:
            package, _ = self.pipeline.create_offline_command_package(
                token, "guest_02", dataset_source="Team Custom Dataset",
                model_revision=self.revision,
            )
        self.assertEqual(package, b"private zip")
        issue.assert_called_once_with("admin_01", "guest_02")

        row = {"invitation_id": "invite-1", "identity_id": "guest_02",
               "command": "VIEW_REPORT", "recording_session_id": "session-1",
               "sample_index": 1, "audio_bytes": b"real wav", "sha256": "abc",
               "token_sha256": "hashed", "consent_confirmed": True}
        valid_voice = {"verified": True, "stages": [{"stage": "voice", "accepted": True}]}
        with patch("biometric.pipeline.list_users", return_value=roles), \
                patch("biometric.pipeline.validate_isolated_word_audio", return_value={"duration_seconds": 1}), \
                patch("biometric.pipeline.verify", return_value=valid_voice) as voice_check, \
                patch("biometric.pipeline.add_isolated_command_audio", return_value="saved.wav") as save, \
                patch("biometric.pipeline.redeem_submission") as redeem:
            no_consent = {**row, "consent_confirmed": False}
            with self.assertRaisesRegex(ValueError, "consent"):
                self.pipeline.import_offline_command_submission(
                    token, [no_consent], reviewed_ids={"invite-1"}, bundle=self.bundle,
                    dataset_source="Team Custom Dataset", model_revision=self.revision,
                )
            self.assertFalse(save.called)
            with self.assertRaisesRegex(ValueError, "confirm that it contains its exact isolated word"):
                self.pipeline.import_offline_command_submission(
                    token, [row], reviewed_ids=set(), bundle=self.bundle,
                    dataset_source="Team Custom Dataset", model_revision=self.revision,
                )
            self.assertFalse(voice_check.called)
            self.assertFalse(save.called)
            results = self.pipeline.import_offline_command_submission(
                token, [row], reviewed_ids={"invite-1"}, bundle=self.bundle,
                dataset_source="Team Custom Dataset", model_revision=self.revision,
            )
        self.assertEqual(results[0]["identity"], "guest_02")
        voice_check.assert_called_once_with(self.bundle, "guest_02", mode="Voice Only",
                                            voice_bytes=b"real wav")
        self.assertTrue(save.called)
        self.assertEqual(redeem.call_count, 2)
        self.assertFalse(redeem.call_args_list[0].kwargs.get("mark_redeemed", True))

    def test_guest_role_unknown_word_and_low_confidence_never_execute(self):
        token = self._verified(identity="guest_02")["token"]
        accepted_voice = {"claim": "guest_02", "mode": "Voice Only", "verified": True,
                          "stages": [{"stage": "voice", "accepted": True}]}
        for command_result, expected in [
            ({"command": "OPEN_DASHBOARD", "spoken_word": "dashboard",
              "confidence": 0.99, "accepted": True}, "UNAUTHORIZED"),
            ({"command": "UNKNOWN", "spoken_word": "unknown",
              "confidence": 0.99, "accepted": False}, "NOT CHECKED"),
            ({"command": "VIEW_REPORT", "spoken_word": "report",
              "confidence": 0.3, "accepted": False}, "NOT CHECKED"),
        ]:
            with patch("biometric.pipeline.verify", return_value=accepted_voice), \
                    patch("biometric.pipeline.recognize_isolated_command", return_value=command_result):
                result = self.pipeline.execute_command(
                    token, bundle=self.bundle, model_revision=self.revision,
                    dataset_source="Team Custom Dataset", command_bundle={"identities": {"guest_02": {}}},
                    audio_bytes=b"guest speech", users={"guest_02": {"role": "Guest"}},
                )
            self.assertEqual(result["permission_status"], expected)
            self.assertEqual(result["action_status"], "DENIED")

    def test_decisions_are_logged_without_audio_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            self.pipeline.audit_path = Path(temp) / "decisions.jsonl"
            self.pipeline.execute_command(
                "missing-token", bundle=self.bundle, model_revision=self.revision,
                dataset_source="Team Custom Dataset", command_bundle={},
                audio_bytes=b"private audio contents", users={},
            )
            decision = json.loads(self.pipeline.audit_path.read_text(encoding="utf-8"))
        self.assertEqual(decision["action_status"], "DENIED")
        self.assertNotIn("private audio contents", json.dumps(decision))


if __name__ == "__main__":
    unittest.main()
