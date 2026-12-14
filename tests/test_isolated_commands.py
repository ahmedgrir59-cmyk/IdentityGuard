import unittest
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from biometric import commands, store


def valid_wav():
    stream = BytesIO()
    sf.write(stream, np.sin(np.arange(16000) * 0.03).astype(np.float32) * 0.1,
             16000, format="WAV", subtype="PCM_16")
    return stream.getvalue()


class IsolatedCommandDataTests(unittest.TestCase):
    def test_split_keeps_all_same_session_recordings_together(self):
        labels = np.asarray(list(store.ISOLATED_COMMAND_WORDS) * 5)
        groups = np.repeat(np.arange(5), 3)
        train, validation, test = commands._isolated_split(labels, groups)
        partitions = [set(groups[idx]) for idx in (train, validation, test)]
        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        for indexes in (train, validation, test):
            self.assertEqual(set(labels[indexes]), set(store.ISOLATED_COMMAND_WORDS))

    def test_group_split_blocks_fewer_than_three_recording_sessions(self):
        labels = np.asarray(list(store.ISOLATED_COMMAND_WORDS) * 2)
        groups = np.repeat(np.arange(2), 3)
        with self.assertRaisesRegex(ValueError, "at least three independent"):
            commands._isolated_split(labels, groups)

    def test_empty_real_dataset_reports_exact_missing_samples_and_not_ready(self):
        people = {"person_a_01": {}, "person_d_02": {}, "person_e_01": {}}
        status = commands.isolated_command_training_readiness(users=people, records=[])
        self.assertFalse(status["ready"])
        self.assertEqual(status["missing"], {
            person: {command: 5 for command in store.ISOLATED_COMMAND_WORDS}
            for person in people
        })

    def test_isolated_words_have_separate_paths_and_preserve_phrase_data(self):
        self.assertEqual(set(store.ISOLATED_COMMAND_WORDS.values()),
                         {"dashboard", "report", "lock"})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / "commands" / "OPEN_DASHBOARD" / "person_a_01" / "old.wav"
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(b"legacy phrase")
            with patch.object(store, "DATA", root), \
                    patch.object(store, "list_users", return_value={"person_a_01": {"role": "Admin"}}), \
                    patch.object(store, "voice_features", return_value=np.ones(30, dtype=np.float32)):
                saved = Path(store.add_isolated_command_audio(
                    "person_a_01", "OPEN_DASHBOARD", valid_wav(),
                    metadata={"consent_confirmed": True},
                ))
                samples = store.isolated_command_samples()
            self.assertEqual(saved.parent.parts[-3:],
                             ("commands_isolated", "OPEN_DASHBOARD", "person_a_01"))
            self.assertEqual([(label, path) for label, path in samples],
                             [("OPEN_DASHBOARD", saved)])
            self.assertEqual(legacy.read_bytes(), b"legacy phrase")

    def test_isolated_recording_cannot_be_labeled_as_another_or_unknown_user(self):
        with TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"person_a_01": {"role": "Admin"}}), \
                patch.object(store, "voice_features", return_value=np.ones(30, dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, "registered"):
                store.add_isolated_command_audio("not_registered", "OPEN_DASHBOARD", b"audio")
            with self.assertRaisesRegex(ValueError, "Unknown isolated"):
                store.add_isolated_command_audio("person_a_01", "DELETE_DATA", b"audio")

    def test_same_audio_cannot_be_enrolled_twice_for_the_same_speaker(self):
        with TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"person_a_01": {"role": "Admin"}}), \
                patch.object(store, "voice_features", return_value=np.ones(30, dtype=np.float32)):
            audio = valid_wav()
            store.add_isolated_command_audio(
                "person_a_01", "OPEN_DASHBOARD", audio,
                metadata={"consent_confirmed": True},
            )
            with self.assertRaisesRegex(ValueError, "Duplicate recording"):
                store.add_isolated_command_audio(
                    "person_a_01", "OPEN_DASHBOARD", audio,
                    metadata={"consent_confirmed": True},
                )

    def test_low_level_storage_rejects_recording_without_explicit_consent(self):
        with TemporaryDirectory() as temp, \
                patch.object(store, "DATA", Path(temp)), \
                patch.object(store, "list_users", return_value={"person_a_01": {"role": "Admin"}}):
            with self.assertRaisesRegex(ValueError, "Explicit recording consent"):
                store.add_isolated_command_audio(
                    "person_a_01", "OPEN_DASHBOARD", valid_wav(),
                )
            self.assertFalse((Path(temp) / "commands_isolated").exists())

    def test_training_requires_every_registered_identity_and_separate_model_bundle(self):
        people = {"person_a_01": {"role": "Admin"}, "guest_02": {"role": "Guest"}}
        records = []
        vectors = {}
        rng = np.random.default_rng(1401)
        for person_index, person in enumerate(people):
            for command_index, command in enumerate(store.ISOLATED_COMMAND_WORDS):
                for sample_index in range(5):
                    path = Path(f"commands_isolated/{command}/{person}/{sample_index}.wav")
                    records.append((command, path))
                    center = np.zeros(30, dtype=np.float32)
                    center[command_index] = 8.0
                    center[10 + person_index] = 2.0
                    vectors[path] = center + rng.normal(0, 0.08, 30).astype(np.float32)
        with TemporaryDirectory() as temp, \
                patch.object(commands, "isolated_command_samples", return_value=records), \
                patch.object(commands, "isolated_command_sample_approved", return_value=True), \
                patch.object(commands, "isolated_command_metadata", side_effect=lambda path: {
                    "collection_session_id": Path(path).stem,
                }), \
                patch.object(commands, "list_users", return_value=people), \
                patch.object(commands, "voice_features", side_effect=vectors.__getitem__), \
                patch.object(commands, "ARTIFACTS", Path(temp)):
            report = commands.train_isolated_commands()
            artifact_dir = commands.latest_isolated_command_artifacts()
            bundle = commands.load_isolated_command_bundle()
            self.assertTrue((artifact_dir / "isolated_command_bundle.joblib").is_file())
            self.assertTrue((artifact_dir / "isolated_command_metrics.json").is_file())
            self.assertEqual(commands.latest_command_artifacts(), None)
        self.assertEqual(set(bundle["identities"]), set(people))
        self.assertEqual(set(report["per_identity"]), set(people))
        self.assertEqual(set(bundle["identities"]["person_a_01"]["models"]),
                         {"SVM", "Random Forest"})
        self.assertTrue(set(report["per_identity"]["person_a_01"]["counts"].values()) == {5})

    def test_missing_registered_speaker_recordings_block_model_training(self):
        with patch.object(commands, "isolated_command_samples", return_value=[]), \
                patch.object(commands, "list_users", return_value={"person_a_01": {"role": "Admin"}}):
            with self.assertRaisesRegex(ValueError, "each registered identity"):
                commands.train_isolated_commands()


if __name__ == "__main__":
    unittest.main()
