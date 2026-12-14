"""RAVDESS filename, pairing, splitting, and artifact isolation tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from unittest.mock import patch

from biometric import trainer
from biometric import verify as verification
from biometric.ravdess import (
    pair_ravdess_files,
    parse_ravdess_filename,
    select_clear_face_frame,
    split_grouped_indices,
    evaluate_unique_ravdess_voice,
    train_ravdess_features,
)


class RavdessImportTests(unittest.TestCase):
    def test_filename_metadata_uses_actor_as_identity(self):
        item = parse_ravdess_filename("03-01-05-02-01-02-01.wav")
        self.assertEqual(item.actor_id, "01")
        self.assertEqual(item.identity, "actor_01")
        self.assertEqual(item.modality, "03")
        self.assertEqual(item.emotion, "05")
        self.assertEqual(item.statement, "01")

    def test_rejects_non_official_or_invalid_filename_fields(self):
        for filename in (
            "03-01-05-02-01-02.wav",
            "03-01-09-02-01-02-01.wav",
            "03-01-05-02-01-02-25.wav",
        ):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                parse_ravdess_filename(filename)

    def test_both_video_modalities_pair_to_same_actor_utterance_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            video = root / "video"
            (audio / "Actor_01").mkdir(parents=True)
            (video / "Actor_01").mkdir(parents=True)
            wav = audio / "Actor_01" / "03-01-05-02-01-02-01.wav"
            wav.touch()
            (video / "Actor_01" / "01-01-05-02-01-02-01.mp4").touch()
            (video / "Actor_01" / "02-01-05-02-01-02-01.mp4").touch()

            rows = pair_ravdess_files(audio, video)

        self.assertEqual(len(rows), 2)
        self.assertEqual({r["person"] for r in rows}, {"actor_01"})
        self.assertEqual({r["voice"] for r in rows}, {wav})
        self.assertEqual(len({r["group_id"] for r in rows}), 1)
        self.assertEqual({r["video_modality"] for r in rows}, {"01", "02"})

    def test_video_without_matching_actor_utterance_wav_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            video = root / "video"
            (audio / "Actor_01").mkdir(parents=True)
            (video / "Actor_01").mkdir(parents=True)
            (video / "Actor_01" / "01-01-05-02-01-02-01.mp4").touch()
            with self.assertRaisesRegex(ValueError, "No same-actor, same-utterance WAV"):
                pair_ravdess_files(audio, video)

    def test_duplicate_video_modality_is_rejected_as_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            video = root / "video"
            (audio / "Actor_01").mkdir(parents=True)
            (video / "Actor_01").mkdir(parents=True)
            (video / "nested" / "Actor_01").mkdir(parents=True)
            (audio / "Actor_01" / "03-01-05-02-01-02-01.wav").touch()
            filename = "01-01-05-02-01-02-01.mp4"
            (video / "Actor_01" / filename).touch()
            (video / "nested" / "Actor_01" / filename).touch()
            with self.assertRaisesRegex(ValueError, "Duplicate video modality"):
                pair_ravdess_files(audio, video)

    def test_invalid_video_is_rejected_without_a_face_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Cannot open video"):
                select_clear_face_frame(Path(tmp) / "missing.mp4")

    def test_grouped_splits_keep_actors_in_each_partition_without_utterance_leakage(self):
        labels, groups = [], []
        for actor in range(1, 5):
            for utterance in range(12):
                for modality in ("01", "02"):
                    labels.append(f"actor_{actor:02d}")
                    groups.append(f"actor_{actor:02d}-utterance_{utterance:02d}")

        split = split_grouped_indices(np.asarray(labels), np.asarray(groups))

        self.assertEqual(set(split), {"train", "validation", "test"})
        group_sets = {name: set(groups[i] for i in indices) for name, indices in split.items()}
        self.assertFalse(group_sets["train"] & group_sets["validation"])
        self.assertFalse(group_sets["train"] & group_sets["test"])
        self.assertFalse(group_sets["validation"] & group_sets["test"])
        for indices in split.values():
            self.assertEqual(set(labels[i] for i in indices), {f"actor_{i:02d}" for i in range(1, 5)})

    def test_ravdess_training_saves_reloadable_models_only_to_separate_artifacts(self):
        rng = np.random.default_rng(912)
        records = []
        for actor in range(1, 5):
            for utterance in range(12):
                for modality in ("01", "02"):
                    records.append({
                        "person": f"actor_{actor:02d}",
                        "group_id": f"actor_{actor:02d}-{utterance:02d}",
                        "face_feature": (np.ones(36) * actor * 8 + rng.normal(0, .3, 36)).astype(np.float32),
                        "voice_feature": (np.ones(30) * actor * 5 + rng.normal(0, .3, 30)).astype(np.float32),
                    })

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "ravdess"
            bundle, report = train_ravdess_features(records, artifact_dir=target)
            reloaded = trainer.load_models(target)
            metrics = trainer.load_metrics(target)
            self.assertEqual(reloaded["classes"], [f"actor_{i:02d}" for i in range(1, 5)])
            self.assertEqual(metrics["dataset_source"], "RAVDESS")
            self.assertEqual(report["unique_utterance_groups"], 48)
            self.assertEqual(report["identity_label_source"], "actor_id")
            self.assertFalse(report["emotion_used_as_identity"])
            self.assertEqual(len(report["metrics"]), 7)
            self.assertTrue(all({"accuracy", "precision", "recall", "f1", "far", "frr", "tar", "tnr", "confusion_matrix"}.issubset(row) for row in report["metrics"]))
            self.assertEqual(bundle["selected"].keys(), {"face", "voice", "fusion"})
            self.assertTrue((target / "models.joblib").is_file())
            self.assertTrue((target / "metrics.json").is_file())
            self.assertFalse((Path(tmp) / "models.joblib").exists())
            model_bytes = (target / "models.joblib").read_bytes()
            with self.assertRaises(FileExistsError):
                train_ravdess_features(records, artifact_dir=target)
            self.assertEqual((target / "models.joblib").read_bytes(), model_bytes)
            test_group = report["partition_group_ids"]["test"][0]
            sample = next(record for record in records if record["group_id"] == test_group)
            with patch.object(verification, "face_features", return_value=sample["face_feature"]), \
                 patch.object(verification, "voice_features", return_value=sample["voice_feature"]):
                result = verification.verify(
                    reloaded, sample["person"], mode="Hierarchical",
                    face_bytes=b"test-frame", voice_bytes=b"test-audio",
                )
            self.assertEqual([stage["stage"] for stage in result["stages"]], ["face", "voice", "fusion"])

    def test_unique_voice_evaluation_counts_one_wav_per_actor_utterance(self):
        class IdentityProbabilityModel:
            classes_ = [f"actor_{i:02d}" for i in range(1, 5)]

            def predict_proba(self, values):
                output = np.full((len(values), 4), 0.025)
                for row, vector in enumerate(values):
                    output[row, int(vector[0])] = 0.925
                return output

        records, split_ids, vectors = [], {"train": [], "validation": [], "test": []}, {}
        for actor_idx in range(4):
            actor = f"actor_{actor_idx + 1:02d}"
            for split_idx, split in enumerate(("train", "validation", "test")):
                group = f"{actor}-utterance_{split_idx:02d}"
                split_ids[split].append(group)
                voice = f"{group}.wav"
                vectors[voice] = np.asarray([actor_idx, split_idx], dtype=np.float32)
                for modality in ("01", "02"):
                    records.append({"person": actor, "group_id": group,
                                    "voice": voice, "id": f"{group}-{modality}"})
        source_report = {"partition_group_ids": split_ids}
        bundle = {"classes": IdentityProbabilityModel.classes_,
                  "selected": {"voice": "SVM"},
                  "voice": {"SVM": {"model": IdentityProbabilityModel(), "threshold": 0.5}}}

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "unique_voice"
            with patch("biometric.trainer.load_models", return_value=bundle), \
                 patch("biometric.trainer.load_metrics", return_value=source_report), \
                 patch("biometric.ravdess.pair_ravdess_files", return_value=records), \
                 patch("biometric.ravdess.voice_features", side_effect=vectors.__getitem__):
                result = evaluate_unique_ravdess_voice(artifact_dir=Path(tmp) / "source",
                                                       output_dir=target)
            self.assertEqual(result["unique_wav_groups"], 12)
            self.assertEqual(result["partition_unique_wav_groups"]["validation"], 4)
            self.assertEqual(result["partition_unique_wav_groups"]["test"], 4)
            self.assertEqual(result["metrics"]["genuine_trials"], 4)
            self.assertEqual(result["metrics"]["impostor_trials"], 12)
            self.assertIn("validation groups only", result["threshold_source"])
            self.assertTrue((target / "voice_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
