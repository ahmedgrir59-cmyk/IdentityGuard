"""Streamlit integration test for switching identity dataset sources."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from biometric.ravdess import latest_ravdess_artifacts
from biometric.trainer import latest_team_artifacts, load_models


class DatasetSelectorAppTest(unittest.TestCase):
    def test_switches_identity_source_without_app_errors(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app.exception)
        source = app.selectbox(key="identity_dataset_source")
        self.assertEqual(source.value, "Team Custom Dataset")
        self.assertEqual(set(app.selectbox(key="verify_claim").options),
                         set(load_models(latest_team_artifacts())["classes"]))
        self.assertEqual(app.metric[2].value, "Ready")

        source.set_value("RAVDESS").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="identity_dataset_source").value, "RAVDESS")
        ravdess_dir = latest_ravdess_artifacts()
        self.assertIsNotNone(ravdess_dir)
        self.assertEqual(set(app.selectbox(key="verify_claim").options),
                         set(load_models(ravdess_dir)["classes"]))
        self.assertEqual(app.metric[2].label, "RAVDESS models")
        self.assertEqual(app.metric[2].value, "Ready")
        self.assertTrue(any("one WAV per actor/utterance group" in item.value for item in app.caption))
        self.assertTrue(any("supplementary unique-WAV speaker report" in item.value
                            for item in app.warning))

        app.selectbox(key="identity_dataset_source").set_value("Team Custom Dataset").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="identity_dataset_source").value, "Team Custom Dataset")
        self.assertEqual(set(app.selectbox(key="verify_claim").options),
                         set(load_models(latest_team_artifacts())["classes"]))

    def test_existing_person_e_profile_is_displayed_as_person_e_without_registry_warning(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app.exception)
        text = " ".join(str(item.value) for item in app.dataframe)
        self.assertIn("Person_E (Person_E)", text)
        self.assertFalse(any("Registry note: person_e_01" in item.value for item in app.warning))


if __name__ == "__main__":
    unittest.main()
