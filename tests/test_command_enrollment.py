import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from biometric.command_enrollment import (
    issue_offline_package, inspect_submission, redeem_submission,
    validate_isolated_word_audio,
)


def wav_bytes(seconds=1.0, amplitude=0.12):
    t = np.arange(int(16000 * seconds), dtype=np.float32) / 16000
    signal = amplitude * np.sin(2 * np.pi * 180 * t)
    out = io.BytesIO()
    sf.write(out, signal, 16000, format="WAV", subtype="PCM_16")
    return out.getvalue()


class CommandAudioValidationTests(unittest.TestCase):
    def test_valid_isolated_wav_has_quality_metadata(self):
        result = validate_isolated_word_audio(wav_bytes())
        self.assertEqual(result["sample_rate"], 16000)
        self.assertAlmostEqual(result["duration_seconds"], 1.0, places=2)

    def test_silent_short_wrong_type_and_oversized_recordings_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_isolated_word_audio(b"not audio")
        with self.assertRaises(ValueError):
            validate_isolated_word_audio(wav_bytes(0.1))
        with self.assertRaises(ValueError):
            validate_isolated_word_audio(wav_bytes(1, 0.0))
        with self.assertRaises(ValueError):
            validate_isolated_word_audio(b"0" * (6 * 1024 * 1024))


class OfflineEnrollmentPackageTests(unittest.TestCase):
    def test_admin_package_has_scoped_one_time_tokens_and_recorder(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            package, summary = issue_offline_package(
                "person_a_01", "person_d_02", registry_path=registry,
                now=1000, expires_in_seconds=3600,
            )
            self.assertEqual(summary["recordings"], 15)
            self.assertEqual(summary["sessions"], 5)
            with zipfile.ZipFile(io.BytesIO(package)) as zf:
                self.assertIn("offline_recorder.html", zf.namelist())
                self.assertIn("invites.json", zf.namelist())
                html = zf.read("offline_recorder.html").decode()
                self.assertIn("MediaRecorder", html)
                self.assertIn("I consent to record and submit", html)
                self.assertIn('<button id="start" disabled>', html)
                self.assertNotIn("__EMBEDDED_INVITES__", html)
                self.assertNotIn("fetch(", html)
                invites = json.loads(zf.read("invites.json"))
            self.assertEqual({x["identity_id"] for x in invites["invitations"]}, {"person_d_02"})
            self.assertEqual(len({x["recording_session_id"] for x in invites["invitations"]}), 5)
            persisted = json.loads(registry.read_text(encoding="utf-8"))
            self.assertNotIn(invites["invitations"][0]["token"], registry.read_text(encoding="utf-8"))
            self.assertEqual(len(persisted["invitations"]), 15)

    def test_import_requires_review_valid_identity_scoped_unredeemed_invites(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            package, _ = issue_offline_package(
                "person_a_01", "person_e_01", registry_path=registry,
                now=1000, expires_in_seconds=3600,
            )
            with zipfile.ZipFile(io.BytesIO(package)) as zf:
                invites = json.loads(zf.read("invites.json"))["invitations"]
            invite = invites[0]
            manifest = {"version": 1, "consent_confirmed": True, "recordings": [{
                "invitation_id": invite["invitation_id"], "token": invite["token"],
                "identity_id": invite["identity_id"], "command": invite["command"],
                "recording_session_id": invite["recording_session_id"],
                "sample_index": invite["sample_index"], "file": "clips/sample.wav",
            }]}
            submission = io.BytesIO()
            with zipfile.ZipFile(submission, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                zf.writestr("clips/sample.wav", wav_bytes())
            rows = inspect_submission(submission.getvalue(), registry_path=registry, now=1001)
            self.assertEqual(rows[0]["command"], invite["command"])
            with self.assertRaises(ValueError):
                redeem_submission(rows, reviewed_ids=set(), registry_path=registry, now=1001)
            redeemed = redeem_submission(rows, reviewed_ids={invite["invitation_id"]},
                                           registry_path=registry, now=1001)
            self.assertEqual(len(redeemed), 1)
            with self.assertRaises(ValueError):
                redeem_submission(rows, reviewed_ids={invite["invitation_id"]},
                                   registry_path=registry, now=1001)

    def test_submission_rejects_traversal_and_identity_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            package, _ = issue_offline_package("person_a_01", "person_d_02",
                                                registry_path=registry, now=1000)
            with zipfile.ZipFile(io.BytesIO(package)) as zf:
                invite = json.loads(zf.read("invites.json"))["invitations"][0]
            manifest = {"version": 1, "consent_confirmed": True, "recordings": [{
                "invitation_id": invite["invitation_id"], "token": invite["token"],
                "identity_id": "person_a_01", "command": invite["command"],
                "recording_session_id": invite["recording_session_id"],
                "sample_index": invite["sample_index"], "file": "../bad.wav",
            }]}
            submission = io.BytesIO()
            with zipfile.ZipFile(submission, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                zf.writestr("../bad.wav", wav_bytes())
            with self.assertRaises(ValueError):
                inspect_submission(submission.getvalue(), registry_path=registry, now=1001)

    def test_offline_submission_without_explicit_consent_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            package, _ = issue_offline_package(
                "person_a_01", "person_e_01", registry_path=registry, now=1000,
            )
            with zipfile.ZipFile(io.BytesIO(package)) as zf:
                invite = json.loads(zf.read("invites.json"))["invitations"][0]
            manifest = {"version": 1, "consent_confirmed": False, "recordings": [{
                "invitation_id": invite["invitation_id"], "token": invite["token"],
                "identity_id": invite["identity_id"], "command": invite["command"],
                "recording_session_id": invite["recording_session_id"],
                "sample_index": invite["sample_index"], "file": "clip.wav",
            }]}
            submission = io.BytesIO()
            with zipfile.ZipFile(submission, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                zf.writestr("clip.wav", wav_bytes())
            with self.assertRaisesRegex(ValueError, "consent"):
                inspect_submission(submission.getvalue(), registry_path=registry, now=1001)

    def test_duplicate_audio_is_not_counted_as_independent_recordings(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            package, _ = issue_offline_package("person_a_01", "person_d_02",
                                                registry_path=registry, now=1000)
            with zipfile.ZipFile(io.BytesIO(package)) as zf:
                invites = json.loads(zf.read("invites.json"))["invitations"][:2]
            clips = wav_bytes()
            manifest = {"version": 1, "consent_confirmed": True, "recordings": [{
                "invitation_id": invite["invitation_id"], "token": invite["token"],
                "identity_id": invite["identity_id"], "command": invite["command"],
                "recording_session_id": invite["recording_session_id"],
                "sample_index": invite["sample_index"], "file": f"clips/{i}.wav",
            } for i, invite in enumerate(invites)]}
            submission = io.BytesIO()
            with zipfile.ZipFile(submission, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                zf.writestr("clips/0.wav", clips)
                zf.writestr("clips/1.wav", clips)
            with self.assertRaisesRegex(ValueError, "Duplicate audio bytes"):
                inspect_submission(submission.getvalue(), registry_path=registry, now=1001)

    def test_expired_and_superseded_invites_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "invitations.json"
            expired, _ = issue_offline_package("person_a_01", "person_d_02",
                                                registry_path=registry, now=1000,
                                                expires_in_seconds=60)
            with zipfile.ZipFile(io.BytesIO(expired)) as zf:
                expired_invite = json.loads(zf.read("invites.json"))["invitations"][0]
            def submission_for(invite):
                manifest = {"version": 1, "consent_confirmed": True, "recordings": [{
                    "invitation_id": invite["invitation_id"], "token": invite["token"],
                    "identity_id": invite["identity_id"], "command": invite["command"],
                    "recording_session_id": invite["recording_session_id"],
                    "sample_index": invite["sample_index"], "file": "sample.wav",
                }]}
                out = io.BytesIO()
                with zipfile.ZipFile(out, "w") as zf:
                    zf.writestr("manifest.json", json.dumps(manifest))
                    zf.writestr("sample.wav", wav_bytes())
                return out.getvalue()
            with self.assertRaisesRegex(ValueError, "expired"):
                inspect_submission(submission_for(expired_invite), registry_path=registry, now=1061)
            first, _ = issue_offline_package("person_a_01", "person_d_02",
                                              registry_path=registry, now=1001,
                                              expires_in_seconds=3600)
            with zipfile.ZipFile(io.BytesIO(first)) as zf:
                first_invite = json.loads(zf.read("invites.json"))["invitations"][0]
            issue_offline_package("person_a_01", "person_d_02", registry_path=registry,
                                  now=1002, expires_in_seconds=3600)
            with self.assertRaisesRegex(ValueError, "revoked"):
                inspect_submission(submission_for(first_invite), registry_path=registry, now=1002)


if __name__ == "__main__":
    unittest.main()
