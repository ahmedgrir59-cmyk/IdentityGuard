import json
import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from biometric.socofing import index_socofing, matching_score
from biometric.fingerprint_simulation import (
    SIMULATION_LABEL,
    FingerprintSimulationError,
    FingerprintSimulationRegistry,
    PRODUCTION_SIMULATED_MAPPING,
    FingerprintSimulationProgressLogger,
    run_initial_guarded_fingerprint_evaluation,
)


class _HogSimilarityModel:
    def decision_function(self, rows):
        return np.asarray(rows)[:, 0]


class _CountingScorer:
    def __init__(self, model):
        self.model=model
        self.classes_=getattr(model,"classes_",None)
        self.batch_sizes=[]
    def decision_function(self, rows):
        self.batch_sizes.append(len(rows))
        return self.model.decision_function(rows)
    def predict_proba(self, rows):
        self.batch_sizes.append(len(rows))
        return self.model.predict_proba(rows)


class FingerprintSimulationRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "SOCOFing"
        real = self.root / "Real"
        altered = self.root / "Altered" / "Altered-Easy"
        real.mkdir(parents=True)
        altered.mkdir(parents=True)
        fingers = ("thumb", "index", "middle", "ring", "little")
        for subject in range(1, 13):
            for hand in ("Left", "Right"):
                for finger in fingers:
                    name = f"{subject}__M_{hand}_{finger}_finger"
                    (real / f"{name}.BMP").write_bytes(f"real:{name}".encode())
                    (altered / f"{name}_CR.BMP").write_bytes(f"altered:{name}".encode())
        self.index = index_socofing(self.root)
        self.users = {
            "person_a_01": {"name": "Person_A", "role": "Admin"},
            "person_e_01": {"name": "Person_E", "role": "Guest"},
            "person_d_02": {"name": "Person_D", "role": "Guest"},
        }
        self.report = {"split_subject_ids": {
            "train": ["1", "2", "3", "4"],
            "validation": ["5", "6", "7", "8"],
            "test": ["9", "10", "11", "12"],
        }}
        self.bundle = {
            "dataset_source": "SOCOFing",
            "feature_version": "hog_lbp_quality_pair_v1",
            "models": {"SVM": _HogSimilarityModel(), "Random Forest": self._fit_rf()},
            "thresholds": {"SVM": 0.5, "Random Forest": 0.5},
        }
        self.manifest_path = self.base / "data" / "fingerprint_simulation_assignments.json"
        self.registry = self._new_registry()

    def _new_registry(self, users=None):
        return FingerprintSimulationRegistry(
            index=self.index,
            users=users if users is not None else self.users,
            report=self.report,
            bundle=self.bundle,
            matcher_run_id="fixture_run",
            matcher_model_sha256="fixture-model-hash",
            manifest_path=self.manifest_path,
        )

    def _assign_initial(self):
        return self.registry.assign_initial_registered(
            administrator_id="person_a_01", explicit_confirmation=True
        )

    def _signature_for_subject(self, subject_id):
        descriptor = np.zeros(20, dtype=np.float32)
        descriptor[int(subject_id) % 10] = 1.0
        descriptor[10:] = np.full(10, 0.1, dtype=np.float32)
        return {"descriptor": descriptor, "quality": np.asarray([0.5, 0.25], dtype=np.float32)}

    def _fit_rf(self):
        features = np.zeros((40, 11), dtype=np.float32)
        labels = np.asarray([0] * 20 + [1] * 20)
        features[20:, 0] = 1.0
        return RandomForestClassifier(n_estimators=8, random_state=7).fit(features, labels)

    def _signature_for_path(self, path):
        match = re.match(r"(\d+)__([MF])_(Left|Right)_(thumb|index|middle|ring|little)_finger", Path(path).name)
        subject, _, hand, finger = match.groups()
        fingers = ("thumb", "index", "middle", "ring", "little")
        slot = (int(subject) - 1) * 10 + (0 if hand == "Left" else 5) + fingers.index(finger)
        descriptor = np.zeros(130, dtype=np.float32)
        descriptor[slot] = 1.0
        descriptor[-10:] = 0.1
        return {"descriptor": descriptor, "quality": np.asarray([0.5, 0.25], dtype=np.float32)}

    def test_initial_assignments_are_persistent_unique_and_provenanced(self):
        assignments = self._assign_initial()
        self.assertEqual(assignments, {"person_a_01": "9", "person_e_01": "10", "person_d_02": "11"})
        saved = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["label"], SIMULATION_LABEL)
        self.assertEqual(len({row["source_subject_id"] for row in saved["assignments"].values()}), 3)
        for identity_id, subject_id in assignments.items():
            row = saved["assignments"][identity_id]
            self.assertEqual(row["source_subject_id"], subject_id)
            self.assertEqual(len(row["fingerprints"]), 10)
            self.assertTrue(all(item["sha256"] for item in row["fingerprints"]))
            self.assertTrue(all(item["identity_key"].startswith(subject_id + "__")
                                for item in row["fingerprints"]))
        reloaded = self._new_registry()
        self.assertEqual(reloaded.assignments(), saved["assignments"])

    def test_new_user_is_unassigned_until_admin_explicitly_assigns_unused_subject(self):
        original = self._assign_initial()
        expanded_users = {**self.users, "person_c_01": {"name": "Person_C", "role": "Guest"}}
        expanded = self._new_registry(expanded_users)
        self.assertEqual(expanded.unassigned_identities(), ["person_c_01"])
        with self.assertRaises(PermissionError):
            expanded.assign("person_c_01", "12", administrator_id="person_d_02",
                            explicit_confirmation=True)
        with self.assertRaises(PermissionError):
            expanded.assign("person_c_01", "12", administrator_id="person_a_01",
                            explicit_confirmation=False)
        expanded.assign("person_c_01", "12", administrator_id="person_a_01",
                        explicit_confirmation=True)
        self.assertEqual(expanded.assignments()["person_a_01"]["source_subject_id"], original["person_a_01"])
        self.assertEqual(expanded.assignments()["person_c_01"]["source_subject_id"], "12")
        self.assertEqual(expanded.unassigned_identities(), [])

    def test_next_fingerprint_assignment_is_stable_and_idempotent_for_new_users(self):
        original = self._assign_initial()
        expanded_users = {**self.users, "person_c_01": {"name": "Person_C", "role": "Guest"}}
        expanded = self._new_registry(expanded_users)

        assigned = expanded.assign_next_registered_identity(
            "person_c_01", administrator_id="person_a_01", explicit_confirmation=True,
        )
        repeated = expanded.assign_next_registered_identity(
            "person_c_01", administrator_id="person_a_01", explicit_confirmation=True,
        )

        self.assertEqual(assigned, repeated)
        self.assertEqual(assigned["source_subject_id"], "12")
        self.assertEqual(expanded.assignments()["person_a_01"]["source_subject_id"], original["person_a_01"])
        self.assertEqual(len({row["source_subject_id"] for row in expanded.assignments().values()}), 4)

    def test_next_assignment_refuses_exhausted_dataset_without_rewriting_manifest(self):
        original = self._assign_initial()
        expanded_users = {**self.users, "person_c_01": {"name": "Person_C", "role": "Guest"},
                          "person_f_01": {"name": "Person_F", "role": "Guest"}}
        expanded = self._new_registry(expanded_users)
        expanded.assign_next_registered_identity(
            "person_c_01", administrator_id="person_a_01", explicit_confirmation=True,
        )
        before = self.manifest_path.read_bytes()

        with self.assertRaisesRegex(FingerprintSimulationError, "No unassigned held-out"):
            expanded.assign_next_registered_identity(
                "person_f_01", administrator_id="person_a_01", explicit_confirmation=True,
            )

        self.assertEqual(self.manifest_path.read_bytes(), before)
        self.assertEqual(expanded.assignments()["person_a_01"]["source_subject_id"], original["person_a_01"])

    def test_assignments_reject_missing_or_conflicting_subjects_and_unknown_users(self):
        self._assign_initial()
        with self.assertRaises(FingerprintSimulationError):
            self.registry.assign("unregistered_01", "12", administrator_id="person_a_01",
                                 explicit_confirmation=True)
        with self.assertRaises(FingerprintSimulationError):
            self.registry.assign("person_d_02", "9", administrator_id="person_a_01",
                                 explicit_confirmation=True)
        with self.assertRaises(FingerprintSimulationError):
            self.registry.assign("person_d_02", "999", administrator_id="person_a_01",
                                 explicit_confirmation=True)

    def test_assignments_are_restricted_to_held_out_test_subjects(self):
        with self.assertRaises(FingerprintSimulationError):
            self.registry.assign("person_a_01", "5", administrator_id="person_a_01",
                                 explicit_confirmation=True)
        with self.assertRaises(FingerprintSimulationError):
            self.registry.assign("person_a_01", "1", administrator_id="person_a_01",
                                 explicit_confirmation=True)
        self.assertFalse(self.manifest_path.exists())

    def test_gallery_keeps_subject_hand_and_finger_as_distinct_template_ids(self):
        self._assign_initial()
        gallery = self.registry.build_gallery()
        templates = gallery["person_a_01"]
        self.assertEqual(len(templates), 10)
        self.assertEqual({item.source_subject_id for item in templates}, {"9"})
        self.assertEqual(len({item.identity_key for item in templates}), 10)
        self.assertEqual(len({(item.hand, item.finger) for item in templates}), 10)
        self.assertNotEqual("9__Left__index", "9__Left__middle")

    def test_gallery_recognition_is_reproducible_and_rejects_wrong_or_unknown_claims(self):
        self._assign_initial()
        calibration = {
            "format": "identityguard-socofing-gallery-calibration-v1", "partition": "validation", "algorithm": "SVM", "gallery_size": 3,
            "threshold": 0.8, "matcher_run_id": "fixture_run",
        }
        self.registry._signature_for = self._signature_for_path
        # The explicit query signature is equal to Person_A's mapped test subject template.
        query = self._signature_for_path(self.index.identities["9__Left__index"].altered[0].path)
        first = self.registry.identify_signature(query, algorithm="SVM", calibration=calibration,
                                                  claimed_identity="person_a_01")
        second = self.registry.identify_signature(query, algorithm="SVM", calibration=calibration,
                                                   claimed_identity="person_a_01")
        self.assertEqual(first, second)
        self.assertEqual(first["predicted_identity"], "person_a_01")
        self.assertTrue(first["accepted"])
        self.assertEqual(first["matched_fingerprint_id"], "9__Left__index")
        self.assertIn("uncalibrated", first["score_interpretation"])
        wrong = self.registry.identify_signature(query, algorithm="SVM", calibration=calibration,
                                                  claimed_identity="person_d_02")
        self.assertFalse(wrong["accepted"])
        self.assertEqual(wrong["status"], "IDENTITY_MISMATCH")
        unknown_query = self._signature_for_path(self.index.identities["8__Left__index"].altered[0].path)
        unknown = self.registry.identify_signature(unknown_query, algorithm="SVM",
                                                    calibration={**calibration, "threshold": 1.1})
        self.assertFalse(unknown["accepted"])
        self.assertEqual(unknown["status"], "UNKNOWN_REJECTED")
        self.assertNotIn("token", first)
        self.assertNotIn("session", first)

    def test_gallery_calibration_is_validation_only_and_checks_gallery_size(self):
        self._assign_initial()
        with self.assertRaises(FingerprintSimulationError):
            self.registry.identify_signature(
                self._signature_for_subject("9"), algorithm="SVM",
                calibration={"format": "identityguard-socofing-gallery-calibration-v1", "partition": "test", "algorithm": "SVM", "gallery_size": 3,
                             "threshold": 0.1, "matcher_run_id": "fixture_run"},
            )
        with self.assertRaises(FingerprintSimulationError):
            self.registry.identify_signature(
                self._signature_for_subject("9"), algorithm="SVM",
                calibration={"format": "identityguard-socofing-gallery-calibration-v1", "partition": "validation", "algorithm": "SVM", "gallery_size": 2,
                             "threshold": 0.1, "matcher_run_id": "fixture_run"},
            )

    def test_gallery_calibrates_on_validation_and_evaluates_test_for_svm_and_rf(self):
        self._assign_initial()
        self.registry._signature_for = self._signature_for_path
        for algorithm in ("SVM", "Random Forest"):
            calibration = self.registry.calibrate_gallery_threshold(algorithm)
            self.assertEqual(calibration["partition"], "validation")
            self.assertEqual(calibration["gallery_size"], 3)
            self.assertEqual(calibration["validation_subject_count"], 3)
            self.assertEqual(calibration["validation_query_count"], 30)
            report = self.registry.evaluate_test_gallery(calibration)
            self.assertEqual(report["test_partition"], "test")
            self.assertEqual(report["test_subject_count"], 4)
            self.assertEqual(report["identity_recognition"]["queries"], 40)
            self.assertEqual(report["identity_recognition"]["unknown_queries"], 10)
            self.assertEqual(report["mapped_test_subjects"], {"9": "person_a_01", "10": "person_e_01", "11": "person_d_02"})
            self.assertIn("far", report["claimed_identity_verification"])

    def test_assignment_manifest_is_separate_from_biometric_sessions(self):
        self._assign_initial()
        sessions_dir = self.manifest_path.parent / "sessions"
        self.assertNotEqual(self.manifest_path.parent, sessions_dir)
        self.assertFalse(sessions_dir.exists())
        self.assertTrue(self.manifest_path.is_file())


    def test_prepared_and_incomplete_manifests_fail_closed(self):
        self._assign_initial()
        base = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        calibration = {
            "format": "identityguard-socofing-gallery-calibration-v1",
            "partition": "validation", "algorithm": "SVM", "gallery_size": 3,
            "threshold": 0.5, "matcher_run_id": "fixture_run",
        }
        query = self._signature_for_subject("9")
        for status in ("PREPARED", "INCOMPLETE"):
            with self.subTest(status=status):
                payload = {**base, "setup_status": status}
                self.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                registry = self._new_registry()
                operations = (
                    lambda: registry.build_gallery(),
                    lambda: registry.calibrate_gallery_threshold("SVM"),
                    lambda: registry.evaluate_test_gallery(calibration),
                    lambda: registry.identify_signature(
                        query, algorithm="SVM", calibration=calibration,
                        claimed_identity="person_a_01",
                    ),
                )
                for operation in operations:
                    with self.assertRaises(FingerprintSimulationError):
                        operation()

    def test_production_manifest_requires_complete_status_but_temp_legacy_fixture_works(self):
        self._assign_initial()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        for status in ("PREPARED", "INCOMPLETE", None):
            with self.subTest(status=status):
                partial = dict(payload)
                if status is None:
                    partial.pop("setup_status", None)
                else:
                    partial["setup_status"] = status
                self.manifest_path.write_text(json.dumps(partial), encoding="utf-8")
                with patch("biometric.fingerprint_simulation.MANIFEST_PATH", self.manifest_path):
                    registry = self._new_registry()
                    with self.assertRaises(FingerprintSimulationError):
                        registry.build_gallery()
        complete = {**payload, "setup_status": "COMPLETE"}
        self.manifest_path.write_text(json.dumps(complete), encoding="utf-8")
        with patch("biometric.fingerprint_simulation.MANIFEST_PATH", self.manifest_path):
            self.assertEqual(len(self._new_registry().build_gallery()), 3)
        # Temporary test fixtures without a status remain compatible outside production.
        self.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(len(self._new_registry().build_gallery()), 3)


    def test_gallery_scoring_batches_model_calls_without_changing_identity_scores(self):
        self._assign_initial()
        self.registry._signature_for = self._signature_for_path
        gallery = self.registry.build_gallery()
        query = self._signature_for_path(self.index.identities["9__Left__index"].altered[0].path)
        for algorithm in ("SVM", "Random Forest"):
            with self.subTest(algorithm=algorithm):
                model = self.bundle["models"][algorithm]
                counted = _CountingScorer(model)
                self.bundle["models"][algorithm] = counted
                scores, keys = self.registry._scores_for_gallery(query, gallery, algorithm)
                self.assertEqual(counted.batch_sizes, [30])
                self.assertEqual(set(scores), set(gallery))
                self.assertEqual(set(keys), set(gallery))
                counted.batch_sizes.clear()
                for identity, templates in gallery.items():
                    expected = max(
                        matching_score(
                            self.bundle,
                            __import__("biometric.socofing", fromlist=["pairwise_features"]).pairwise_features(
                                query, self.registry._signature_for(t.path)
                            ),
                            algorithm,
                        )["raw_score"]
                        for t in templates
                    )
                    self.assertAlmostEqual(scores[identity], expected, places=7)
                self.bundle["models"][algorithm] = model

    def test_gallery_calibration_and_test_evaluation_report_progress(self):
        self._assign_initial()
        self.registry._signature_for = self._signature_for_path
        validation=[]
        calibration=self.registry.calibrate_gallery_threshold(
            "SVM", progress_callback=lambda stage,done,total: validation.append((stage,done,total))
        )
        self.assertEqual(validation[-1], ("validation",30,30))
        self.assertTrue(all(a[0]=="validation" and a[1]<=a[2] for a in validation))
        testing=[]
        self.registry.evaluate_test_gallery(
            calibration, progress_callback=lambda stage,done,total: testing.append((stage,done,total))
        )
        self.assertEqual(testing[-1], ("test",40,40))
        self.assertTrue(all(a[0]=="test" and a[1]<=a[2] for a in testing))


    def test_initial_guarded_runner_logs_hash_progress_and_commits_only_after_validation(self):
        (self.base/"data").mkdir(exist_ok=True)
        (self.base/"artifacts").mkdir(exist_ok=True)
        self.registry._signature_for=self._signature_for_path
        self.assertEqual(PRODUCTION_SIMULATED_MAPPING,{"person_a_01":"3","person_e_01":"7","person_d_02":"11"})
        expected={"person_a_01":"9","person_e_01":"10","person_d_02":"11"}
        log_path=self.base/"artifacts"/"fingerprint_simulation"/"logs"/"initial.jsonl"
        report_parent=self.base/"artifacts"/"fingerprint_simulation"/"evaluations"
        output=io.StringIO()
        with redirect_stdout(output):
            result=run_initial_guarded_fingerprint_evaluation(
                self.registry,administrator_id="person_a_01",explicit_confirmation=True,
                expected_mapping=expected,project_root=self.base,log_path=log_path,report_parent=report_parent,
            )
        manifest=json.loads(self.manifest_path.read_text(encoding="utf-8"))
        report=json.loads((result["report_dir"]/"metrics.json").read_text(encoding="utf-8"))
        events=[json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(manifest["setup_status"],"COMPLETE")
        self.assertEqual(report["setup_status"],"COMPLETE")
        self.assertEqual(result["results"]["assignments"],{
            "person_a_01":{"source_subject_id":"9","fingerprint_count":10},
            "person_e_01":{"source_subject_id":"10","fingerprint_count":10},
            "person_d_02":{"source_subject_id":"11","fingerprint_count":10},
        })
        self.assertEqual(set(report["algorithms"]),{"SVM","Random Forest"})
        self.assertTrue(any(e.get("stage")=="sha256_before:SOCOFing" and e.get("total_files")==240 for e in events))
        self.assertTrue(any(e.get("stage")=="SVM:validation" for e in events))
        self.assertTrue(any(e.get("stage")=="Random Forest:test" for e in events))
        self.assertTrue(any(e.get("event")=="integrity_verified" for e in events))
        self.assertIn("sha256_before:SOCOFing",output.getvalue())
        self.assertFalse((self.base/"data"/"sessions").exists())

    def test_integrity_mismatch_marks_manifest_and_report_incomplete(self):
        (self.base/"data").mkdir(exist_ok=True)
        (self.base/"artifacts").mkdir(exist_ok=True)
        self.registry._signature_for=self._signature_for_path
        expected={"person_a_01":"9","person_e_01":"10","person_d_02":"11"}
        log_path=self.base/"artifacts"/"fingerprint_simulation"/"logs"/"integrity-failure.jsonl"
        report_parent=self.base/"artifacts"/"fingerprint_simulation"/"evaluations"
        from biometric.fingerprint_simulation import snapshot_tree_sha256 as real_snapshot
        calls=[0]
        def inject_integrity_change(*args,**kwargs):
            result=real_snapshot(*args,**kwargs)
            calls[0]+=1
            if calls[0]==4:
                return {**result,"injected-change":(1,"not-the-same")}
            return result
        with patch("biometric.fingerprint_simulation.snapshot_tree_sha256",side_effect=inject_integrity_change):
            with self.assertRaisesRegex(FingerprintSimulationError,"integrity comparison failed"):
                run_initial_guarded_fingerprint_evaluation(
                    self.registry,administrator_id="person_a_01",explicit_confirmation=True,
                    expected_mapping=expected,project_root=self.base,log_path=log_path,report_parent=report_parent,
                )
        manifest=json.loads(self.manifest_path.read_text(encoding="utf-8"))
        reports=list(report_parent.glob("*/metrics.json"))
        self.assertEqual(manifest["setup_status"],"INCOMPLETE")
        self.assertEqual(len(reports),1)
        self.assertEqual(json.loads(reports[0].read_text(encoding="utf-8"))["setup_status"],"INCOMPLETE")
        self.assertEqual(calls[0],6)


if __name__ == "__main__":
    unittest.main()



