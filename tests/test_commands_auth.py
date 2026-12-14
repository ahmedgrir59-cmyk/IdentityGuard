import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from biometric import commands


class CommandAuthorizationTests(unittest.TestCase):
    def test_admin_can_request_known_commands_after_verification(self):
        for command in ("OPEN_DASHBOARD", "VIEW_REPORT", "LOCK_SESSION"):
            with self.subTest(command=command):
                result = commands.authorize_command(command, "Admin", identity_verified=True)
                self.assertTrue(result["accepted"])

    def test_guest_and_staff_permissions_are_enforced(self):
        self.assertTrue(commands.authorize_command("VIEW_REPORT", "Guest", identity_verified=True)["accepted"])
        self.assertFalse(commands.authorize_command("OPEN_DASHBOARD", "Guest", identity_verified=True)["accepted"])
        self.assertTrue(commands.authorize_command("LOCK_SESSION", "Staff", identity_verified=True)["accepted"])
        self.assertFalse(commands.authorize_command("OPEN_DASHBOARD", "Staff", identity_verified=True)["accepted"])

    def test_commands_are_denied_without_active_identity_verification(self):
        result = commands.authorize_command("OPEN_DASHBOARD", "Admin", identity_verified=False)
        self.assertFalse(result["accepted"])
        self.assertIn("verification", result["reason"].lower())

    def test_unknown_command_and_role_are_denied(self):
        self.assertFalse(commands.authorize_command("DELETE_EVERYTHING", "Admin", identity_verified=True)["accepted"])
        self.assertFalse(commands.authorize_command("VIEW_REPORT", "Owner", identity_verified=True)["accepted"])


class CommandPersistenceTests(unittest.TestCase):
    def test_trained_command_artifacts_are_versioned_and_reloadable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = [(command, f"{command}-{index}")
                       for command in ("VIEW_REPORT", "LOCK_SESSION") for index in range(4)]
            vectors = {
                path: np.asarray([float(index), float(index % 2), float(index + 1)])
                for index, (_, path) in enumerate(records)
            }
            with patch.object(commands, "ARTIFACTS", root), \
                    patch.object(commands, "command_samples", return_value=records), \
                    patch.object(commands, "voice_features", side_effect=lambda value: vectors[value]):
                report = commands.train_commands()
                newest = commands.latest_command_artifacts()
                loaded = commands.load_command_model()
                self.assertEqual(set(loaded.classes_), {"VIEW_REPORT", "LOCK_SESSION"})
                self.assertEqual(report["counts"], {"VIEW_REPORT": 4, "LOCK_SESSION": 4})
                self.assertTrue((newest / "command_model.joblib").is_file())
                self.assertTrue((newest / "command_metrics.json").is_file())
                second = commands.train_commands()
                self.assertNotEqual(newest, commands.latest_command_artifacts())
                self.assertEqual(second["counts"], report["counts"])


if __name__ == "__main__":
    unittest.main()
