"""Read-only smoke checks against the project's persisted Team and RAVDESS runs."""
import unittest

from biometric.ravdess import latest_ravdess_artifacts, pair_ravdess_files, select_clear_face_frame
from biometric.store import sessions
from biometric.trainer import latest_team_artifacts, load_metrics, load_models
from biometric.verify import verify


class StoredWorkflowTests(unittest.TestCase):
    def test_team_saved_models_are_reloadable_and_reject_wrong_or_mixed_claims(self):
        artifact_dir = latest_team_artifacts()
        report = load_metrics(artifact_dir)
        bundle = load_models(artifact_dir)
        if not report or not bundle:
            self.skipTest("No persisted Team model/report is available in this checkout")
        test_ids = set(report["partition_session_ids"]["test"])
        records = sessions()
        sample = next(row for row in records if row["id"] in test_ids)
        other = next(row for row in records if row["person"] != sample["person"])
        face, voice = sample["face"].read_bytes(), sample["voice"].read_bytes()
        for mode in ("Face Only", "Voice Only", "Early Fusion", "Hierarchical"):
            result = verify(bundle, sample["person"], mode=mode,
                            face_bytes=face, voice_bytes=voice)
            self.assertIn("verified", result)
        self.assertFalse(verify(bundle, other["person"], mode="Hierarchical",
                                face_bytes=face, voice_bytes=voice)["verified"])
        self.assertFalse(verify(bundle, sample["person"], mode="Hierarchical",
                                face_bytes=face, voice_bytes=other["voice"].read_bytes())["verified"])

    def test_ravdess_saved_models_are_reloadable_and_reject_wrong_or_mixed_claims(self):
        artifact_dir = latest_ravdess_artifacts()
        report = load_metrics(artifact_dir) if artifact_dir else None
        bundle = load_models(artifact_dir) if artifact_dir else None
        if not report or not bundle:
            self.skipTest("No persisted RAVDESS model/report is available in this checkout")
        test_groups = set(report["partition_group_ids"]["test"])
        records = pair_ravdess_files()
        sample = next(row for row in records if row["group_id"] in test_groups)
        other = next(row for row in records if row["person"] != sample["person"])
        face, _ = select_clear_face_frame(sample["video"])
        voice = sample["voice"].read_bytes()
        for mode in ("Face Only", "Voice Only", "Early Fusion", "Hierarchical"):
            result = verify(bundle, sample["person"], mode=mode,
                            face_bytes=face, voice_bytes=voice)
            self.assertIn("verified", result)
        self.assertFalse(verify(bundle, other["person"], mode="Hierarchical",
                                face_bytes=face, voice_bytes=voice)["verified"])
        self.assertFalse(verify(bundle, sample["person"], mode="Hierarchical",
                                face_bytes=face, voice_bytes=other["voice"].read_bytes())["verified"])


if __name__ == "__main__":
    unittest.main()
