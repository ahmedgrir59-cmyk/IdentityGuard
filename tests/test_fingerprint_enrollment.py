import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biometric import store


class FingerprintEnrollmentLabelTests(unittest.TestCase):
    def test_fingerprint_capture_requires_explicit_stable_finger_label(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"team_01": {"role": "Admin"}}), \
                patch.object(store, "face_features"), \
                patch.object(store, "voice_features"), \
                patch.object(store, "fingerprint_features"):
            with self.assertRaisesRegex(ValueError, "finger label"):
                store.add_session("team_01", b"face", b"voice", b"fingerprint")

    def test_enrolled_fingerprint_metadata_is_bound_to_same_team_identity_and_finger(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"team_01": {"role": "Admin"}}), \
                patch.object(store, "face_features"), \
                patch.object(store, "voice_features"), \
                patch.object(store, "fingerprint_features"):
            store.add_session("team_01", b"face", b"voice", b"fingerprint",
                              fingerprint_label="right_index")
            rows = store.sessions()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["person"], "team_01")
            self.assertEqual(rows[0]["fingerprint_label"], "right_index")

    def test_one_team_identity_cannot_mix_declared_fingers(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"team_01": {"role": "Admin"}}), \
                patch.object(store, "face_features"), \
                patch.object(store, "voice_features"), \
                patch.object(store, "fingerprint_features"):
            store.add_session("team_01", b"face", b"voice", b"print-1",
                              fingerprint_label="right_index")
            with self.assertRaisesRegex(ValueError, "same enrolled finger label"):
                store.add_session("team_01", b"face", b"voice", b"print-2",
                                  fingerprint_label="left_middle")
            self.assertEqual(len(store.sessions()), 1)


if __name__ == "__main__":
    unittest.main()
