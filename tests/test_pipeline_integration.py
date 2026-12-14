"""Deterministic code-level integration smoke with synthetic feature vectors.

No human image, recording, scanner, or Streamlit UI is exercised here. The
separate test_core.py checks actual image/audio feature-extraction functions.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json

import joblib
import numpy as np

from biometric import commands, trainer, verify as verification
from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore, model_revision


class PipelineIntegrationTest(unittest.TestCase):
    def test_team_candidate_staging_does_not_change_active_artifact_selection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, "ARTIFACTS", Path(tmp)):
            root = Path(tmp)
            (root / "models.joblib").write_bytes(b"active model marker")
            (root / "metrics.json").write_text("{}", encoding="utf-8")

            candidate = trainer.new_team_candidate_dir()
            (candidate / "models.joblib").write_bytes(b"candidate model marker")
            (candidate / "metrics.json").write_text("{}", encoding="utf-8")

            self.assertEqual(candidate.parent, root / "team_candidates")
            self.assertEqual(trainer.latest_team_artifacts(), root)
            self.assertNotEqual(model_revision(candidate), model_revision(root))

    def test_candidate_activation_requires_approval_and_complete_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, "ARTIFACTS", Path(tmp)):
            root = Path(tmp)
            (root / "models.joblib").write_bytes(b"active model marker")
            (root / "metrics.json").write_text("{}", encoding="utf-8")
            active_model_before = (root / "models.joblib").read_bytes()
            candidate = trainer.new_team_candidate_dir()
            classes = ["old_user_01", "professor_04"]
            bundle = {
                "classes": classes,
                "selected": {mode: "SVM" for mode in ("face", "voice", "fusion")},
                **{mode: {"SVM": {}, "Random Forest": {}}
                   for mode in ("face", "voice", "fusion")},
            }
            reports = [
                {"mode": mode, "algorithm": algorithm,
                 "identity_labels": classes, "identity_confusion_matrix": [[3, 0], [0, 3]],
                 "identity_accuracy": 1.0, "threshold": 0.5}
                for mode in ("face", "voice", "fusion")
                for algorithm in ("SVM", "Random Forest")
            ]
            report = {
                "evaluation_status": "PRELIMINARY_EVALUATION",
                "per_person_sessions": {identity: 6 for identity in classes},
                "test_sessions_per_identity": {identity: 3 for identity in classes},
                "number_sessions": 12,
                "partition_session_ids": {
                    "train": [f"reviewed-{index}" for index in range(6)],
                    "validation": [f"reviewed-{index}" for index in range(6, 9)],
                    "test": [f"reviewed-{index}" for index in range(9, 12)],
                },
                "quality_review_status_counts": {"APPROVED": 12},
                "quality_review_pending_sessions": [],
                "metrics": reports,
            }
            joblib.dump(bundle, candidate / "models.joblib")
            (candidate / "metrics.json").write_text(
                json.dumps(report), encoding="utf-8",
            )
            review_rows = [
                {"session_id": f"reviewed-{index}",
                 "identity_id": classes[index // 6], "voice_review_status": "HUMAN_CONFIRMED",
                 "quality_review_status": "APPROVED", "eligible": True,
                 "collector_id": "source-collector",
                 "identity_reviewer_id": "identity-reviewer",
                 "quality_reviewer_id": "quality-reviewer",
                 "eligibility_reasons": [], "quality_flags": [],
                 "feature_validation": "VALID"}
                for index in range(12)
            ]
            (candidate / "training_eligibility.json").write_text(json.dumps({
                "format": "identityguard-training-eligibility-v1",
                "sessions": review_rows,
            }), encoding="utf-8")

            with self.assertRaises(PermissionError):
                trainer.activate_team_candidate(candidate, explicit_approval=False)
            self.assertEqual(trainer.latest_team_artifacts(), root)
            self.assertEqual((root / "models.joblib").read_bytes(), active_model_before)

            report["evaluation_status"] = "INSUFFICIENT_EVALUATION"
            (candidate / "metrics.json").write_text(
                json.dumps(report), encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "INSUFFICIENT_EVALUATION"):
                trainer.activate_team_candidate(candidate, explicit_approval=True)
            self.assertEqual(trainer.latest_team_artifacts(), root)

            report["evaluation_status"] = "PRELIMINARY_EVALUATION"
            (candidate / "metrics.json").write_text(
                json.dumps(report), encoding="utf-8",
            )
            with patch.object(trainer, "list_users", return_value={
                    **{identity: {} for identity in classes}, "new_user_01": {}}):
                with self.assertRaisesRegex(ValueError, "retrain before activation"):
                    trainer.activate_team_candidate(candidate, explicit_approval=True)
            self.assertEqual(trainer.latest_team_artifacts(), root)
            session_store = VerifiedSessionStore(clock=lambda: 100.0)
            pipeline = BiometricCommandPipeline(
                session_store=session_store, clock=lambda: 100.0,
                audit_path=root / "test-audit.jsonl",
            )
            activation_users = {
                classes[0]: {"role": "Admin"}, classes[1]: {"role": "Guest"},
            }
            with patch.object(trainer, "list_users", return_value=activation_users), \
                    patch("biometric.pipeline.list_users", return_value=activation_users):
                with self.assertRaises(PermissionError):
                    trainer.activate_team_candidate(candidate, explicit_approval=True)
            self.assertEqual(trainer.latest_team_artifacts(), root)
            old_token = session_store.issue(
                person="old_user_01", mode="Hierarchical",
                dataset_source="Team Custom Dataset", model_revision=model_revision(root),
                fingerprint_status="NOT ENROLLED",
            )
            admin_token = session_store.issue(
                person=classes[0], mode="Hierarchical",
                dataset_source="Team Custom Dataset", model_revision=model_revision(root),
                fingerprint_status="NOT ENROLLED",
            )
            with patch.object(trainer, "list_users", return_value=activation_users), \
                    patch("biometric.pipeline.list_users", return_value=activation_users):
                activated = trainer.activate_team_candidate(
                    candidate, explicit_approval=True,
                    authorization_pipeline=pipeline, admin_token=admin_token,
                    admin_model_revision=model_revision(root),
                )
            self.assertEqual(activated, candidate)
            self.assertEqual(trainer.latest_team_artifacts(), candidate)
            self.assertEqual(trainer.load_models(activated)["classes"], classes)
            self.assertNotEqual(model_revision(activated), model_revision(root))
            self.assertIsNone(pipeline.get_session(
                old_token, dataset_source="Team Custom Dataset",
                model_revision=model_revision(activated),
            ))
            self.assertEqual((root / "models.joblib").read_bytes(), active_model_before)

    def test_candidate_activation_rejects_pending_and_negative_review_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, "ARTIFACTS", Path(tmp)):
            root = Path(tmp)
            (root / "models.joblib").write_bytes(b"active model marker")
            (root / "metrics.json").write_text("{}", encoding="utf-8")
            active_before = (root / "models.joblib").read_bytes()
            pointer_before = json.dumps({"active_candidate": "team_runs/active"})
            (root / "active_team_model.json").write_text(pointer_before, encoding="utf-8")
            classes = ["person_a_01", "person_d_02", "person_e_01"]
            candidate = trainer.new_team_candidate_dir()
            joblib.dump({"classes": classes}, candidate / "models.joblib")
            report = {
                "evaluation_status": "PRELIMINARY_EVALUATION",
                "per_person_sessions": {identity: 4 for identity in classes},
                "test_sessions_per_identity": {identity: 3 for identity in classes},
                "number_sessions": 12,
                "partition_session_ids": {
                    "train": [f"sample-{index}" for index in range(6)],
                    "validation": [f"sample-{index}" for index in range(6, 9)],
                    "test": [f"sample-{index}" for index in range(9, 12)],
                },
                "quality_review_status_counts": {"APPROVED": 12},
                "quality_review_pending_sessions": [],
            }
            rows = [
                {"session_id": f"sample-{index}",
                 "identity_id": classes[index // 4], "voice_review_status": "HUMAN_CONFIRMED",
                 "quality_review_status": "APPROVED", "eligible": True,
                 "collector_id": "source-collector",
                 "identity_reviewer_id": "identity-reviewer",
                 "quality_reviewer_id": "quality-reviewer",
                 "eligibility_reasons": [], "quality_flags": [],
                 "feature_validation": "VALID"}
                for index in range(12)
            ]
            eligibility = {"format": "identityguard-training-eligibility-v1", "sessions": rows}
            (candidate / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
            (candidate / "training_eligibility.json").write_text(
                json.dumps(eligibility), encoding="utf-8",
            )

            def reset():
                report["quality_review_status_counts"] = {"APPROVED": 12}
                report["quality_review_pending_sessions"] = []
                rows[0].update(
                    voice_review_status="HUMAN_CONFIRMED",
                    quality_review_status="APPROVED", eligible=True,
                    collector_id="source-collector",
                    identity_reviewer_id="identity-reviewer",
                    quality_reviewer_id="quality-reviewer",
                    eligibility_reasons=[], quality_flags=[],
                    feature_validation="VALID",
                )

            cases = (
                ("pending quality", lambda: (
                    report.update(quality_review_status_counts={
                        "APPROVED": 11, "PENDING_HUMAN_REVIEW": 1,
                    }),
                    report.update(quality_review_pending_sessions=["sample-0"]),
                    rows[0].update(quality_review_status="PENDING_HUMAN_REVIEW"),
                )),
                ("rejected identity", lambda: rows[0].update(
                    voice_review_status="NOT_IN_COMPLETED_VOICE_AUDIT",
                    eligible=False,
                    eligibility_reasons=["human_voice_identity_unconfirmed_or_mismatch"],
                )),
                ("rejected quality", lambda: rows[0].update(
                    quality_review_status="REJECTED",
                    eligibility_reasons=["human_quality_flag_unsuitable"],
                )),
            )
            for name, alter in cases:
                with self.subTest(name=name):
                    reset()
                    alter()
                    (candidate / "metrics.json").write_text(
                        json.dumps(report), encoding="utf-8",
                    )
                    (candidate / "training_eligibility.json").write_text(
                        json.dumps(eligibility), encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "review"):
                        trainer.activate_team_candidate(candidate, explicit_approval=True)
                    self.assertEqual((root / "active_team_model.json").read_text(
                        encoding="utf-8"), pointer_before)
                    self.assertEqual((root / "models.joblib").read_bytes(), active_before)

    def test_training_eligibility_manifest_preserves_quality_review_status(self):
        manifest = trainer.build_training_eligibility_manifest(
            [{"id": "synthetic-session", "person": "person_a_01",
              "quality_review_status": "APPROVED"}],
            registered_users={"person_a_01": {}},
        )
        self.assertEqual(
            manifest["sessions"][0]["quality_review_status"], "APPROVED",
        )

    def test_team_training_refuses_to_overwrite_existing_artifact_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            marker = dest / 'metrics.json'
            marker.write_text('{"preserve": true}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                trainer.train_all(artifact_dir=dest)
            self.assertEqual(marker.read_text(encoding='utf-8'), '{"preserve": true}')

    def test_training_report_preserves_label_overlay_provenance_and_disjoint_splits(self):
        rng = np.random.default_rng(502)
        features = {"face": {}, "voice": {}}
        records = []
        for identity_index, identity in enumerate(("person_a_01", "person_d_02")):
            for index in range(6):
                session_id = ("corrected-person_d-session" if identity == "person_d_02" and index == 0
                              else f"{identity}-{index}")
                face_key, voice_key = f"face-{session_id}", f"voice-{session_id}"
                features["face"][face_key] = (np.ones(24) * (identity_index + 1) * 8
                                                 + rng.normal(0, .4, 24)).astype("float32")
                features["voice"][voice_key] = (np.ones(30) * (identity_index + 1) * 5
                                                  + rng.normal(0, .4, 30)).astype("float32")
                records.append({
                    "id": session_id, "person": identity,
                    "stored_person": "person_a_01" if session_id == "corrected-person_d-session" else identity,
                    "label_override_applied": session_id == "corrected-person_d-session",
                    "quality_review_status": "PENDING_HUMAN_REVIEW",
                    "face": face_key, "voice": voice_key, "fingerprint": None,
                })

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(trainer, "sessions", return_value=records), \
                 patch.object(trainer, "list_users", return_value={row["person"]: {} for row in records}), \
                 patch.object(trainer, "ARTIFACTS", Path(tmp)), \
                 patch.object(trainer, "face_features", side_effect=features["face"].__getitem__), \
                 patch.object(trainer, "voice_features", side_effect=features["voice"].__getitem__):
                _, report = trainer.train_all()
                assert (Path(tmp) / "training_eligibility.json").is_file()

        assert report["per_person_sessions"] == {"person_a_01": 6, "person_d_02": 6}
        assert report["stored_per_person_sessions"] == {"person_a_01": 7, "person_d_02": 5}
        assert report["label_overrides_applied"] == ["corrected-person_d-session"]
        assert report["quality_review_status_counts"] == {"PENDING_HUMAN_REVIEW": 12}
        face_report = next(row for row in report["metrics"] if row["mode"] == "face")
        assert {row["identity_id"] for row in face_report["per_identity_metrics"]} == {
            "person_a_01", "person_d_02",
        }
        partitions = report["partition_session_ids"]
        assert not set(partitions["train"]) & set(partitions["validation"])
        assert not set(partitions["train"]) & set(partitions["test"])
        assert not set(partitions["validation"]) & set(partitions["test"])
        assert set().union(*(set(value) for value in partitions.values())) == {
            row["id"] for row in records
        }

    def test_train_verify_all_modalities_and_commands(self):
        rng = np.random.default_rng(85)
        people = ['person_a_01', 'person_d_02', 'person_e_01', 'professor_04']
        vectors = {'face': {}, 'voice': {}, 'fingerprint': {}}
        records = []
        for idx, person in enumerate(people):
            for session in range(8):
                keys = {m: f'{m}_{person}_{session}' for m in vectors}
                vectors['face'][keys['face']] = (np.ones(28) * (idx + 1) * 10 + rng.normal(0, .7, 28)).astype('float32')
                vectors['voice'][keys['voice']] = (np.ones(30) * (idx + 1) * 7 + rng.normal(0, .5, 30)).astype('float32')
                vectors['fingerprint'][keys['fingerprint']] = (np.ones(28) * (idx + 1) * 5 + rng.normal(0, .6, 28)).astype('float32')
                records.append({'id': f'{person}_{session}', 'person': person,
                                'face': keys['face'], 'voice': keys['voice'],
                                'fingerprint': keys['fingerprint'],
                                'fingerprint_label': 'right_index'})

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with patch.object(trainer, 'sessions', return_value=records), \
                 patch.object(trainer, 'list_users', return_value={row['person']: {} for row in records}), \
                 patch.object(trainer, 'ARTIFACTS', dest), \
                 patch.object(trainer, 'face_features', side_effect=vectors['face'].__getitem__), \
                 patch.object(trainer, 'voice_features', side_effect=vectors['voice'].__getitem__), \
                 patch.object(trainer, 'fingerprint_features', side_effect=vectors['fingerprint'].__getitem__):
                bundle, report = trainer.train_all()
            self.assertTrue(report['fingerprint_enabled'])
            self.assertEqual(len(report['metrics']), 10)
            self.assertTrue((dest / 'models.joblib').exists())
            with patch.object(trainer, 'ARTIFACTS', dest):
                reloaded_bundle = trainer.load_models()
                reloaded_report = trainer.load_metrics()
            self.assertIsNotNone(reloaded_bundle)
            self.assertIsNotNone(reloaded_report)
            self.assertEqual(set(reloaded_bundle['classes']), set(people))
            self.assertEqual(set(report['per_person_sessions']), set(people))
            self.assertEqual(reloaded_report['number_sessions'], len(records))
            self.assertEqual(reloaded_report['per_person_sessions'], {person: 8 for person in people})
            self.assertEqual(reloaded_report['evaluation_status'], 'INSUFFICIENT_EVALUATION')
            for row in report['metrics']:
                if row.get('mode') in {'face', 'voice', 'fusion'}:
                    self.assertEqual(set(row['identity_labels']), set(people))
                    self.assertEqual(
                        sum(map(sum, row['identity_confusion_matrix'])),
                        report['split']['test'],
                    )

            heldout = report['partition_session_ids']['test'][0]
            sample = next(rec for rec in records if rec['id'] == heldout)
            with patch.object(verification, 'face_features', side_effect=vectors['face'].__getitem__), \
                 patch.object(verification, 'voice_features', side_effect=vectors['voice'].__getitem__), \
                 patch.object(verification, 'fingerprint_features', side_effect=vectors['fingerprint'].__getitem__):
                for mode, expected in [
                    ('Face Only', ['face']), ('Voice Only', ['voice']),
                    ('Early Fusion', ['fusion']),
                    ('Hierarchical', ['face', 'voice', 'fusion', 'fingerprint'])
                ]:
                    result = verification.verify(
                        reloaded_bundle, sample['person'], mode=mode,
                        face_bytes=sample['face'], voice_bytes=sample['voice'],
                        fingerprint_bytes=sample['fingerprint'],
                        require_fingerprint=(mode == 'Hierarchical')
                    )
                    self.assertTrue(result['verified'], (mode, result))
                    self.assertEqual([step['stage'] for step in result['stages']], expected)

            labels = ['OPEN_DASHBOARD', 'VIEW_REPORT', 'LOCK_SESSION']
            command_vectors, samples = {}, []
            for i, cmd in enumerate(labels):
                for j in range(10):
                    key = f'{cmd}_{j}'
                    command_vectors[key] = (np.ones(30) * (i + 1) * 8 + rng.normal(0, .5, 30)).astype('float32')
                    samples.append((cmd, key))
            with patch.object(commands, 'command_samples', return_value=samples), \
                 patch.object(commands, 'ARTIFACTS', dest), \
                 patch.object(commands, 'voice_features', side_effect=command_vectors.__getitem__):
                command_report = commands.train_commands()
                prediction = commands.recognize_command(samples[0][1])
            self.assertEqual(len(command_report['results']), 2)
            self.assertEqual(prediction['command'], 'OPEN_DASHBOARD')
            self.assertTrue(prediction['accepted'])
            self.assertNotIn('OPEN_DASHBOARD', commands.PERMISSIONS['Guest'])
            self.assertIn('OPEN_DASHBOARD', commands.PERMISSIONS['Admin'])

    def test_partial_fingerprint_collection_trains_separate_team_branch_without_editing_old_sessions(self):
        rng = np.random.default_rng(128)
        people = ['team_a', 'team_b', 'team_c']
        vectors = {'face': {}, 'voice': {}, 'fingerprint': {}}
        records = []
        for person_index, person in enumerate(people):
            for session in range(6):
                keys = {name: f'{name}_{person}_{session}' for name in vectors}
                vectors['face'][keys['face']] = (np.ones(28) * (person_index + 1) * 9 + rng.normal(0, .4, 28)).astype('float32')
                vectors['voice'][keys['voice']] = (np.ones(30) * (person_index + 1) * 6 + rng.normal(0, .4, 30)).astype('float32')
                fingerprint = keys['fingerprint'] if session < 4 else None
                if fingerprint:
                    vectors['fingerprint'][fingerprint] = (np.ones(28) * (person_index + 1) * 5 + rng.normal(0, .4, 28)).astype('float32')
                records.append({'id': f'{person}_{session}', 'person': person,
                                'face': keys['face'], 'voice': keys['voice'],
                                'fingerprint': fingerprint,
                                'fingerprint_label': 'right_index' if fingerprint else None})

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            with patch.object(trainer, 'sessions', return_value=records), \
                 patch.object(trainer, 'list_users', return_value={row['person']: {} for row in records}), \
                 patch.object(trainer, 'ARTIFACTS', destination), \
                 patch.object(trainer, 'face_features', side_effect=vectors['face'].__getitem__), \
                 patch.object(trainer, 'voice_features', side_effect=vectors['voice'].__getitem__), \
                 patch.object(trainer, 'fingerprint_features', side_effect=vectors['fingerprint'].__getitem__):
                bundle, report = trainer.train_all()
            self.assertTrue(bundle['has_fingerprints'])
            self.assertEqual(report['fingerprint_samples'], 12)
            self.assertEqual(report['fingerprint_per_person'], {person: 4 for person in people})
            self.assertIn(bundle['selected']['fingerprint'], {'SVM', 'Random Forest'})
            self.assertTrue((destination / 'models.joblib').is_file())

    def test_inconsistent_finger_labels_disable_team_fingerprint_branch(self):
        rng = np.random.default_rng(881)
        people = ['team_a', 'team_b', 'team_c']
        vectors = {'face': {}, 'voice': {}, 'fingerprint': {}}
        records = []
        for person_index, person in enumerate(people):
            for session in range(6):
                face_key, voice_key = f'f-{person}-{session}', f'v-{person}-{session}'
                fingerprint_key = f'p-{person}-{session}' if session < 4 else None
                vectors['face'][face_key] = (np.ones(28) * person_index * 8 + rng.normal(0, .3, 28)).astype('float32')
                vectors['voice'][voice_key] = (np.ones(30) * person_index * 7 + rng.normal(0, .3, 30)).astype('float32')
                if fingerprint_key:
                    vectors['fingerprint'][fingerprint_key] = (np.ones(28) * person_index * 6 + rng.normal(0, .3, 28)).astype('float32')
                finger_label = ('left_index' if person == 'team_a' and session >= 2
                                else 'right_index') if fingerprint_key else None
                records.append({'id': f'{person}-{session}', 'person': person,
                                'face': face_key, 'voice': voice_key,
                                'fingerprint': fingerprint_key,
                                'fingerprint_label': finger_label})

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(trainer, 'sessions', return_value=records), \
                 patch.object(trainer, 'list_users', return_value={row['person']: {} for row in records}), \
                 patch.object(trainer, 'ARTIFACTS', Path(tmp)), \
                 patch.object(trainer, 'face_features', side_effect=vectors['face'].__getitem__), \
                 patch.object(trainer, 'voice_features', side_effect=vectors['voice'].__getitem__), \
                 patch.object(trainer, 'fingerprint_features', side_effect=vectors['fingerprint'].__getitem__):
                bundle, report = trainer.train_all()
        self.assertFalse(bundle['has_fingerprints'])
        self.assertNotIn('fingerprint', bundle)
        self.assertEqual(report['fingerprint_labels_per_person']['team_a'],
                         ['left_index', 'right_index'])
        self.assertEqual(len(report['fingerprint_label_issues']), 4)


    def test_preliminary_status_with_under_minimum_identity_count_is_rejected_before_activation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, "ARTIFACTS", Path(tmp)):
            root = Path(tmp)
            (root / "models.joblib").write_bytes(b"active model marker")
            (root / "metrics.json").write_text("{}", encoding="utf-8")
            active_model_before = (root / "models.joblib").read_bytes()
            classes = ["person_a_01", "person_d_02", "person_e_01"]
            candidate = trainer.new_team_candidate_dir()
            joblib.dump({"classes": classes}, candidate / "models.joblib")
            report = {
                "evaluation_status": "PRELIMINARY_EVALUATION",
                "per_person_sessions": {identity: 4 for identity in classes},
                "number_sessions": 12,
                "partition_session_ids": {"train": [], "validation": [], "test": []},
                "test_sessions_per_identity": {
                    "person_a_01": 3, "person_d_02": 2, "person_e_01": 3,
                },
            }
            review_manifest = {
                "format": "identityguard-training-eligibility-v1",
                "sessions": [],
            }
            for identity in classes:
                for index in range(4):
                    session_id = f"{identity}-synthetic-{index}"
                    partition = "test" if index < report["test_sessions_per_identity"][identity] else "train"
                    report["partition_session_ids"][partition].append(session_id)
                    review_manifest["sessions"].append({
                        "session_id": session_id,
                        "identity_id": identity,
                        "voice_review_status": "HUMAN_CONFIRMED",
                        "quality_review_status": "APPROVED",
                        "collector_id": "synthetic-collector",
                        "identity_reviewer_id": "synthetic-identity-reviewer",
                        "quality_reviewer_id": "synthetic-quality-reviewer",
                        "eligible": True,
                        "eligibility_reasons": [],
                        "feature_validation": "VALID",
                    })
            (candidate / "training_eligibility.json").write_text(
                json.dumps(review_manifest), encoding="utf-8",
            )
            (candidate / "metrics.json").write_text(json.dumps(report), encoding="utf-8")

            with patch.object(trainer, "list_users",
                              return_value={identity: {} for identity in classes}):
                with self.assertRaisesRegex(ValueError, "Held-out evaluation is insufficient"):
                    trainer.activate_team_candidate(candidate, explicit_approval=True)

            self.assertFalse((root / "active_team_model.json").exists())
            self.assertEqual(trainer.latest_team_artifacts(), root)
            self.assertEqual((root / "models.joblib").read_bytes(), active_model_before)


if __name__ == '__main__':
    unittest.main()
