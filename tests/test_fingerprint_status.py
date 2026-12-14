import unittest
from unittest.mock import patch

import numpy as np

from streamlit.testing.v1 import AppTest

from biometric.store import sessions
from biometric.verify import verify
from biometric.verify import verify_fingerprint_claim


class FingerprintStatusTests(unittest.TestCase):
    def test_unenrolled_fingerprint_cannot_be_claimed_verified(self):
        self.assertEqual(sum(1 for item in sessions() if item.get("fingerprint")), 0)
        with self.assertRaisesRegex(ValueError, "Fingerprint models are not ready"):
            verify({"classes": ["person_01"], "has_fingerprints": False},
                   "person_01", mode="Hierarchical", require_fingerprint=True)

    def test_streamlit_reports_team_fingerprint_as_not_enrolled(self):
        from pathlib import Path

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("Fingerprint bonus: NOT ENROLLED" in warning.value
                            for warning in app.warning))

    def test_missing_team_fingerprint_model_never_accepts_a_claim(self):
        with self.assertRaisesRegex(ValueError, "not ready"):
            verify_fingerprint_claim({"classes": ["team_a"], "has_fingerprints": False},
                                     "team_a", b"upload")

    def test_team_fingerprint_score_checks_claim_and_input(self):
        class FixedModel:
            classes_ = np.asarray(["team_a", "team_b"])

            def predict_proba(self, values):
                return np.tile([0.9, 0.1], (len(values), 1))

        bundle = {"classes": ["team_a", "team_b"], "has_fingerprints": True,
                  "selected": {"fingerprint": "SVM"},
                  "fingerprint": {"SVM": {"model": FixedModel(), "threshold": 0.75}}}
        with patch("biometric.verify.fingerprint_features", return_value=np.asarray([0.2, 0.8])):
            accepted = verify_fingerprint_claim(bundle, "team_a", b"fingerprint upload")
            rejected = verify_fingerprint_claim(bundle, "team_b", b"fingerprint upload")
        self.assertTrue(accepted["verified"])
        self.assertFalse(rejected["verified"])
        self.assertEqual(accepted["score"], 0.9)
        self.assertEqual(accepted["threshold"], 0.75)
        with self.assertRaisesRegex(ValueError, "claimed identity"):
            verify_fingerprint_claim(bundle, "unknown", b"fingerprint upload")
        with self.assertRaisesRegex(ValueError, "required"):
            verify_fingerprint_claim(bundle, "team_a", None)


if __name__ == "__main__":
    unittest.main()
