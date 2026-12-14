import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class UnifiedPipelineAppTests(unittest.TestCase):
    def test_legacy_phrase_model_is_not_reported_as_protected_command_ready(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[2].label, "Team Custom Dataset models")
        self.assertEqual(app.metric[2].value, "Ready")
        self.assertEqual(app.metric[3].label, "Isolated-word command model")
        self.assertEqual(app.metric[3].value, "Unavailable")

    def test_secure_command_capture_has_no_user_identity_selector(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app.exception)
        selectbox_keys = {widget.key for widget in app.selectbox}
        self.assertNotIn("command_training_person", selectbox_keys)

    def test_hierarchical_admin_command_enrollment_branch_renders_without_name_error(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        verified_admin_session = {
            "person": "person_a_01",
            "mode": "Hierarchical",
            "expires_at": 4_102_444_800,
            "fingerprint_status": "NOT ENROLLED",
        }
        with tempfile.TemporaryDirectory() as tmp, \
                patch("biometric.pipeline.DATA", Path(tmp)), \
                patch("biometric.pipeline.BiometricCommandPipeline.get_session",
                      return_value=verified_admin_session):
            app = AppTest.from_file(str(app_path))
            app.session_state["verified_session_token"] = "test-hierarchical-admin-session"
            app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertIn("admin_command_target_identity", {widget.key for widget in app.selectbox})

    def test_flexible_factors_are_independent_and_unenrolled_fingerprint_fails_closed(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with tempfile.TemporaryDirectory() as tmp, \
                patch("biometric.pipeline.DATA", Path(tmp)), \
                patch("biometric.pipeline.BiometricCommandPipeline._log"):
            app = AppTest.from_file(str(app_path)).run(timeout=30)
            app.radio(key="verify_workflow").set_value("Flexible factors").run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn("flex_factor_face", {widget.key for widget in app.checkbox})
            self.assertIn("flex_factor_voice", {widget.key for widget in app.checkbox})
            self.assertIn("flex_factor_fingerprint", {widget.key for widget in app.checkbox})
            self_audio = app.audio_input(key="self_isolated_command_audio")
            self.assertTrue(self_audio.disabled)

            app.checkbox(key="flex_factor_fingerprint").check().run(timeout=30)
            self.assertTrue(app.button(key="verify_button").disabled is False)
            self.assertFalse(app.exception)
            self.assertTrue(any("NOT ENROLLED" in item.value for item in app.info))
            self.assertNotIn("verified_session_token", app.session_state)

    def test_flexible_voice_only_runs_through_pipeline_without_issuing_session(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with tempfile.TemporaryDirectory() as tmp, \
                patch("biometric.pipeline.DATA", Path(tmp)), \
                patch("biometric.pipeline.BiometricCommandPipeline._log"):
            app = AppTest.from_file(str(app_path)).run(timeout=30)
            app.radio(key="verify_workflow").set_value("Flexible factors").run(timeout=30)
            app.checkbox(key="flex_factor_voice").check().run(timeout=30)
            app.button(key="verify_button").click().run(timeout=30)

        self.assertFalse(app.exception)
        self.assertTrue(any("INVALID_INPUT" in item.value for item in app.error))
        self.assertNotIn("verified_session_token", app.session_state)

    def test_live_candidate_lab_is_ephemeral_and_disabled_without_fresh_consented_inputs(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)

        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="live_candidate_compare_button").disabled)
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertTrue(any("never creates an authenticated session" in item.value
                            for item in app.warning))

    def test_live_candidate_lab_will_not_run_inside_a_privileged_browser_session(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        verified_admin_session = {
            "person": "person_a_01", "mode": "Hierarchical",
            "expires_at": 4_102_444_800, "fingerprint_status": "NOT ENROLLED",
        }
        with patch("biometric.pipeline.BiometricCommandPipeline.get_session",
                   return_value=verified_admin_session):
            app = AppTest.from_file(str(app_path))
            app.session_state["verified_session_token"] = "existing-privileged-token"
            app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="live_candidate_compare_button").disabled)
        self.assertEqual(app.session_state["verified_session_token"], "existing-privileged-token")

    def test_verify_tab_exposes_ephemeral_before_after_candidate_comparison(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.selectbox(key="identity_dataset_source").set_value("Team Custom Dataset").run(timeout=30)
        app.radio(key="verify_workflow").set_value("Academic methods").run(timeout=30)

        verify_tab = app.tabs[2]
        self.assertTrue(any("Verify a CLAIMED identity" in item.value
                            for item in verify_tab.subheader))
        self.assertEqual(app.selectbox(key="identity_dataset_source").value,
                         "Team Custom Dataset")
        self.assertEqual(app.radio(key="verify_workflow").value, "Academic methods")
        self.assertIn("verify_correction_candidate",
                      {widget.key for widget in app.selectbox})
        self.assertIn("verify_correction_consent",
                      {widget.key for widget in app.checkbox})
        self.assertTrue(any("candidate_" in option
                            for option in app.selectbox(
                                key="verify_correction_candidate").options))
        self.assertTrue(app.button(key="verify_correction_compare_button").disabled)
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertFalse(app.exception)

    def test_verify_comparison_executes_and_renders_results_after_a_later_rerun(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        face_bytes = b"\xff\xd8test-face\xff\xd9"
        voice_bytes = b"RIFFtest-voice-WAVE"

        def comparison_result(_active, _candidate, claim, face, voice, *, consent_confirmed):
            self.assertTrue(set(_active["classes"]).issubset(set(_candidate["classes"])))
            self.assertEqual((claim, face, voice, consent_confirmed),
                             ("person_a_01", face_bytes, voice_bytes, True))
            def mode_results(corrected):
                result = {}
                for name, stage in (
                    ("Face Only", "face"), ("Voice Only", "voice"),
                    ("Early Fusion", "fusion"), ("Hierarchical", "face"),
                ):
                    accepted = corrected or name == "Voice Only"
                    status = "VERIFICATION_SUCCESS" if accepted else "IDENTITY_MISMATCH"
                    result[name] = {
                        "mode": name,
                        "claimed_identity": claim,
                        "verified": accepted,
                        "status": status,
                        "rejection_reason": None if accepted else status,
                        "stages": [{
                            "stage": stage, "execution_status": "RAN",
                            "claimed_identity": claim,
                            "predicted_identity": claim if accepted else "person_d_02",
                            "score": 0.91 if accepted else 0.22,
                            "threshold": 0.5,
                            "accepted": accepted,
                            "status": status,
                            "rejection_reason": None if accepted else status,
                        }],
                    }
                return result
            return {
                "claimed_identity": claim,
                "models": {
                    "production": {"modes": mode_results(False)},
                    "corrected_candidate": {"modes": mode_results(True)},
                },
                "samples_persisted": False,
                "authenticated_session_created": False,
                "protected_commands_enabled": False,
            }

        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.selectbox(key="identity_dataset_source").set_value("Team Custom Dataset").run(timeout=30)
        app.radio(key="verify_workflow").set_value("Academic methods").run(timeout=30)
        app.selectbox(key="verify_claim").set_value("person_a_01").run(timeout=30)
        app.camera_input(key="vcam").set_value(
            ("test.jpg", face_bytes, "image/jpeg")
        ).run(timeout=30)
        app.audio_input(key="vmic").set_value(
            ("test.wav", voice_bytes, "audio/wav")
        ).run(timeout=30)
        app.checkbox(key="verify_correction_consent").check().run(timeout=30)
        self.assertFalse(app.button(key="verify_correction_compare_button").disabled)

        with patch("biometric.live_evaluation.compare_live_inputs",
                   side_effect=comparison_result) as compare:
            app.button(key="verify_correction_compare_button").click().run(timeout=30)

        compare.assert_called_once()
        self.assertIn("Before Correction", "\n".join(item.value for item in app.markdown))
        self.assertIn("After Correction", "\n".join(item.value for item in app.markdown))
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertNotIn("verified_auth", app.session_state)

        app.selectbox(key="verify_mode").set_value("Early Fusion").run(timeout=30)

        markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn("Before Correction", markdown)
        self.assertIn("After Correction", markdown)
        verify_tab = app.tabs[2]
        self.assertGreaterEqual(len(verify_tab.dataframe), 2)
        before_rows = verify_tab.dataframe[-2].value
        after_rows = verify_tab.dataframe[-1].value
        self.assertIn("IDENTITY_MISMATCH", before_rows["Status"].tolist())
        self.assertTrue(all(after_rows["Outcome"] == "ACCEPTED"))
        saved = app.session_state["verify_correction_comparison"]
        self.assertEqual(saved["claimed_identity"], "person_a_01")
        self.assertNotIn("face_bytes", saved)
        self.assertNotIn("voice_bytes", saved)
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertNotIn("verified_auth", app.session_state)
        self.assertFalse(app.exception)

        with patch("biometric.live_evaluation.compare_live_inputs",
                   side_effect=RuntimeError("model runtime exploded")):
            app.button(key="verify_correction_compare_button").click().run(timeout=30)
        self.assertTrue(any("Comparison failed" in item.value and
                            "fresh, readable face image and WAV recording" in item.value and
                            "model runtime exploded" in item.value for item in app.error))
        self.assertNotIn("verify_correction_comparison", app.session_state)
        self.assertNotIn("verified_session_token", app.session_state)


    def test_socofing_simulation_is_visible_without_auth_and_stays_non_authorizing(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.selectbox(key="identity_dataset_source").set_value("Team Custom Dataset").run(timeout=30)
        app.radio(key="verify_workflow").set_value("Academic methods").run(timeout=30)

        self.assertFalse(app.exception)
        self.assertTrue(any(
            "Optional assigned SOCOFing fingerprint simulation" in item.label
            for item in app.expander
        ))
        self.assertTrue(any(
            "cannot override the face/voice result" in item.value
            for item in app.caption
        ))
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertNotIn("verified_auth", app.session_state)

    def test_submission_verify_ui_exposes_only_the_classical_biometric_pipeline(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.selectbox(key="identity_dataset_source").set_value("Team Custom Dataset").run(timeout=30)

        self.assertFalse(app.exception)
        self.assertFalse(any("embedding" in item.label.lower() for item in app.expander))
        self.assertFalse(any("embedding" in item.label.lower() for item in app.button))
        self.assertNotIn("verified_session_token", app.session_state)
        self.assertNotIn("verified_auth", app.session_state)


if __name__ == "__main__":
    unittest.main()
