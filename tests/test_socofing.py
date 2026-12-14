"""SOCOFing filename, identity, split, and read-only training-smoke checks."""
import tempfile
import unittest
from pathlib import Path

from biometric.socofing import (
    SOCOFingIndex,
    build_pair_rows,
    index_socofing,
    load_socofing_bundle,
    parse_socofing_filename,
    run_socofing_experiment,
    split_subjects,
    verify_socofing_upload,
)
from biometric.features import fingerprint_signature


class SOCOFingDatasetTests(unittest.TestCase):
    def test_filename_identity_includes_hand_and_finger_not_only_subject(self):
        first = parse_socofing_filename(Path("23__F_Left_index_finger.BMP"))
        other_finger = parse_socofing_filename(Path("23__F_Left_middle_finger.BMP"))
        altered = parse_socofing_filename(Path("Altered-Hard/23__F_Left_index_finger_Zcut.BMP"))
        self.assertEqual(first.identity_key, "23__Left__index")
        self.assertNotEqual(first.identity_key, other_finger.identity_key)
        self.assertEqual(altered.identity_key, first.identity_key)
        self.assertEqual(altered.operation, "Zcut")
        self.assertEqual(altered.severity, "Hard")

    def test_index_matches_every_altered_image_to_exact_original_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SOCOFing"
            real = root / "Real"
            easy = root / "Altered" / "Altered-Easy"
            medium = root / "Altered" / "Altered-Medium"
            real.mkdir(parents=True)
            easy.mkdir(parents=True)
            medium.mkdir(parents=True)
            for name in ("7__M_Left_index_finger.BMP", "7__M_Left_middle_finger.BMP"):
                (real / name).touch()
            (easy / "7__M_Left_index_finger_CR.BMP").touch()
            (medium / "7__M_Left_index_finger_Obl.BMP").touch()
            index = index_socofing(root)
            entry = index.identities["7__Left__index"]
            self.assertEqual(len(entry.altered), 2)
            self.assertTrue(all(item.identity_key == entry.identity_key for item in entry.altered))
            self.assertEqual(index.summary["unmatched_altered"], 0)
            self.assertNotEqual(index.identities["7__Left__index"].identity_key,
                                index.identities["7__Left__middle"].identity_key)

    def test_subject_split_and_pairs_keep_all_versions_in_one_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SOCOFing"
            real = root / "Real"
            altered = root / "Altered" / "Altered-Easy"
            real.mkdir(parents=True)
            altered.mkdir(parents=True)
            for subject in range(1, 9):
                for finger in ("index", "middle"):
                    base = f"{subject}__M_Left_{finger}_finger"
                    (real / f"{base}.BMP").touch()
                    (altered / f"{base}_CR.BMP").touch()
                    (altered / f"{base}_Obl.BMP").touch()
            index = index_socofing(root)
            splits = split_subjects(index.subjects, random_state=41)
            rows = build_pair_rows(index, splits)
            subject_sets = {name: set(values) for name, values in splits.items()}
            self.assertFalse(subject_sets["train"] & subject_sets["validation"])
            self.assertFalse(subject_sets["train"] & subject_sets["test"])
            self.assertFalse(subject_sets["validation"] & subject_sets["test"])
            for partition, pairs in rows.items():
                allowed = subject_sets[partition]
                self.assertTrue(pairs)
                self.assertTrue(all(set(pair.subject_ids) <= allowed for pair in pairs))
                self.assertTrue(any(pair.label == 1 for pair in pairs))
                self.assertTrue(any(pair.label == 0 for pair in pairs))
                self.assertTrue(all(pair.left_identity == pair.right_identity
                                    for pair in pairs if pair.label == 1))
                self.assertTrue(all(pair.left_identity != pair.right_identity
                                    for pair in pairs if pair.label == 0))

    def test_missing_altered_folder_blocks_valid_verification_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SOCOFing"
            real = root / "Real"
            real.mkdir(parents=True)
            (real / "1__M_Left_index_finger.BMP").touch()
            with self.assertRaisesRegex(ValueError, "Altered"):
                index_socofing(root)

    def test_invalid_image_bytes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "decode"):
            fingerprint_signature(b"not a bitmap or image")

    def test_real_dataset_small_training_smoke_and_model_reload(self):
        root = Path(__file__).resolve().parents[1] / "datasets" / "SOCOFing"
        if not (root / "Real").is_dir() or not (root / "Altered").is_dir():
            self.skipTest("SOCOFing Real/Altered images are unavailable")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "smoke_run"
            bundle, report = run_socofing_experiment(
                root=root, output_dir=output, max_subjects=12, smoke=True,
            )
            self.assertEqual(set(bundle["models"]), {"SVM", "Random Forest"})
            self.assertEqual(report["partition_unit"], "subject_id")
            self.assertTrue(report["subject_disjoint"])
            self.assertEqual(report["dataset_inventory"]["real_images"], 6000)
            self.assertEqual(report["dataset_inventory"]["altered_images"], 49270)
            self.assertEqual(report["dataset_inventory"]["unmatched_altered"], 0)
            self.assertGreater(report["pair_counts"]["test"], 0)
            self.assertEqual(set(report["metrics"]), {"SVM", "Random Forest"})
            for result in report["metrics"].values():
                self.assertTrue({"accuracy", "precision", "recall", "f1", "far", "frr",
                                 "tar", "tnr", "confusion_matrix"}.issubset(result))
            self.assertTrue((output / "models.joblib").is_file())
            self.assertTrue((output / "metrics.json").is_file())
            reloaded_bundle = load_socofing_bundle(output)
            self.assertEqual(reloaded_bundle["feature_version"], "hog_lbp_quality_pair_v1")

            complete_index = index_socofing(root)
            smoke_subjects = {subject for group in report["split_subject_ids"].values()
                              for subject in group}
            smoke_index = SOCOFingIndex(
                complete_index.root,
                {key: value for key, value in complete_index.identities.items()
                 if value.subject_id in smoke_subjects},
                tuple(sorted(smoke_subjects, key=int)), complete_index.summary,
            )
            pairs = build_pair_rows(smoke_index, report["split_subject_ids"])["test"]
            genuine = next(pair for pair in pairs if pair.label == 1)
            impostor = next(pair for pair in pairs if pair.label == 0)
            for algorithm in ("SVM", "Random Forest"):
                matching = verify_socofing_upload(
                    reloaded_bundle, smoke_index, genuine.left_identity,
                    genuine.left_path.read_bytes(), algorithm=algorithm,
                )
                wrong_claim = verify_socofing_upload(
                    reloaded_bundle, smoke_index, impostor.right_identity,
                    impostor.left_path.read_bytes(), algorithm=algorithm,
                )
                self.assertTrue(matching["accepted"], (algorithm, matching))
                self.assertFalse(wrong_claim["accepted"], (algorithm, wrong_claim))


if __name__ == "__main__":
    unittest.main()
