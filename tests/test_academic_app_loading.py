import ast
import json
from pathlib import Path

import pytest

from biometric import academic_command_pipeline as academic
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES


def test_academic_command_loader_requires_explicit_academic_bundle(tmp_path, monkeypatch):
    root = tmp_path / "artifacts" / "academic_demo" / "commands"
    run = root / "run_20261115T000000Z"
    run.mkdir(parents=True)
    report = {
        "format": academic.ACADEMIC_COMMAND_FORMAT,
        "academic_demo_only": True,
        "identity_scope": list(OFFICIAL_TEAM_IDENTITIES),
    }
    (run / "academic_command_metrics.json").write_text(json.dumps(report), encoding="utf-8")
    (run / "command_bundle.joblib").write_bytes(b"synthetic-placeholder")
    bundle = {
        "format": "identityguard-academic-command-bundle-v1",
        "academic_demo_only": True,
        "dataset_source": "Team Isolated Commands",
        "classes": ["OPEN_DASHBOARD", "VIEW_REPORT", "LOCK_SESSION"],
        "identities": {identity: {} for identity in OFFICIAL_TEAM_IDENTITIES},
    }
    for config in bundle["identities"].values():
        model = type("FakeClassifier", (), {"predict_proba": lambda self, value: None})()
        config.update({"model": model, "models": {"SVM": model, "Random Forest": model},
                       "selected": "SVM", "confidence_threshold": 0.55})
    monkeypatch.setattr(academic, "ACADEMIC_COMMAND_ROOT", root)
    monkeypatch.setattr(academic.joblib, "load", lambda path: bundle)

    assert academic.latest_academic_command_artifacts(root) == run
    assert academic.load_academic_command_bundle(run) is bundle
    with pytest.raises(ValueError, match="outside their root"):
        academic.load_academic_command_bundle(tmp_path / "production")


def test_app_academic_callback_never_loads_active_team_or_production_commands():
    app_path = Path(__file__).resolve().parents[1] / "code" / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == "run_academic_pipeline"]
    assert len(functions) == 1
    calls = {node.func.id for node in ast.walk(functions[0])
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "load_academic_demo_bundle" in calls
    assert "load_academic_command_bundle" in calls
    assert "load_models" not in calls
    assert "load_isolated_command_bundle" not in calls
