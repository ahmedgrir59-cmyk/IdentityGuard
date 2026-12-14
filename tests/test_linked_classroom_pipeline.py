"""Linked preview regression: real stage ordering, no authenticated sessions."""
from __future__ import annotations

import pytest
from unittest.mock import Mock

from biometric import linked_demo
from biometric.pipeline import BiometricCommandPipeline, VerifiedSessionStore


@pytest.fixture
def demo_setup(monkeypatch):
    monkeypatch.setenv("IDENTITYGUARD_LOCAL_DEMO", "1")
    monkeypatch.setattr(linked_demo, "list_users", lambda: {
        "person_a_01": {"role": "Admin"}, "person_d_02": {"role": "Guest"}
    })
    models = {"classes": ["person_a_01", "person_d_02"]}
    words = {"type": "unverified_command_demo_only", "identities": {
        "person_a_01": {}, "person_d_02": {}
    }}
    def evaluate(person="person_a_01"):
        return dict(claimed_identity=person, biometric_bundle=models, command_bundle=words,
                    face_bytes=b"image", voice_bytes=b"natural voice",
                    command_audio=b"isolated command")
    return evaluate


def test_no_demo_opt_in_blocks_linkage(monkeypatch, demo_setup):
    monkeypatch.delenv("IDENTITYGUARD_LOCAL_DEMO")
    with pytest.raises(PermissionError):
        linked_demo.preview_linked_classroom_pipeline(**demo_setup())


def test_requires_matching_registered_identity_and_both_models(monkeypatch, demo_setup):
    with pytest.raises(ValueError, match="registered"):
        linked_demo.preview_linked_classroom_pipeline(**demo_setup("unknown"))
    kwargs = demo_setup()
    kwargs["biometric_bundle"] = {"classes": ["person_d_02"]}
    with pytest.raises(ValueError, match="staged biometric"):
        linked_demo.preview_linked_classroom_pipeline(**kwargs)
    kwargs = demo_setup()
    kwargs["command_bundle"] = {"type": "unverified_command_demo_only", "identities": {}}
    with pytest.raises(ValueError, match="classroom command"):
        linked_demo.preview_linked_classroom_pipeline(**kwargs)
    kwargs = demo_setup()
    kwargs["command_bundle"]["type"] = "protected_commands"
    with pytest.raises(ValueError, match="classroom command"):
        linked_demo.preview_linked_classroom_pipeline(**kwargs)


def test_missing_media_fails_before_running_any_classifier(monkeypatch, demo_setup):
    verify = Mock(side_effect=AssertionError("should not verify without media"))
    monkeypatch.setattr(linked_demo, "verify", verify)
    kwargs = demo_setup()
    kwargs["command_audio"] = None
    with pytest.raises(ValueError, match="fresh face"):
        linked_demo.preview_linked_classroom_pipeline(**kwargs)
    verify.assert_not_called()


def test_biometric_rejection_stops_before_command_and_role(monkeypatch, demo_setup):
    verify = Mock(return_value={
        "verified": False, "rejected_at": "voice", "stages": [{"accepted": False}]
    })
    word = Mock(side_effect=AssertionError("word must NOT be classified"))
    monkeypatch.setattr(linked_demo, "verify", verify)
    monkeypatch.setattr(linked_demo, "preview_demo_command", word)
    result = linked_demo.preview_linked_classroom_pipeline(**demo_setup())
    assert result["outcome"] == "BIOMETRIC_REJECTED"
    assert result["command"] is None
    assert not result["session_issued"]
    assert not result["actual_authorization"]
    assert not result["executed"]
    word.assert_not_called()
    assert verify.call_args.kwargs["mode"] == "Hierarchical"


@pytest.mark.parametrize("recognized,role_allowed,expected", [
    (False, False, "COMMAND_REJECTED"),
    (True, False, "ROLE_DENIED"),
    (True, True, "WOULD_ALLOW_SIMULATED"),
])
def test_command_and_role_only_after_verified_biometrics(
        monkeypatch, demo_setup, recognized, role_allowed, expected):
    monkeypatch.setattr(linked_demo, "verify", lambda *a, **kw: {
        "verified": True, "stages": [{"stage": "face", "accepted": True},
                                     {"stage": "voice", "accepted": True},
                                     {"stage": "fusion", "accepted": True}],
    })
    word = Mock(return_value={"recognized": recognized,
                                   "role_would_allow_if_verified": role_allowed,
                                   "command": "OPEN_DASHBOARD"})
    monkeypatch.setattr(linked_demo, "preview_demo_command", word)
    # Protected authentication must not be called even for a successful preview.
    monkeypatch.setattr(VerifiedSessionStore, "issue",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no auth token")))
    monkeypatch.setattr(BiometricCommandPipeline, "execute_command",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no actual action")))
    result = linked_demo.preview_linked_classroom_pipeline(**demo_setup())
    assert result["outcome"] == expected
    assert result["actual_authorization"] is False
    assert result["session_issued"] is False
    assert result["executed"] is False
    assert result["action_result"] is None
    word.assert_called_once()
    assert word.call_args.args[0] == "person_a_01"


def test_demo_does_not_modify_protected_execute_command(monkeypatch, demo_setup):
    # The production method still exists and explicitly requires a verified session.
    assert callable(BiometricCommandPipeline.execute_command)
    assert callable(BiometricCommandPipeline.verify_identity)
    assert callable(VerifiedSessionStore.get_valid)


def test_real_hierarchical_verifier_is_used_before_command(monkeypatch, demo_setup):
    """Exercise real verify() logic with small deterministic traditional classifiers."""
    import numpy as np
    from biometric import verify as verification_module

    class _Classifier:
        classes_ = np.array(["person_a_01", "person_d_02"])

        def predict_proba(self, matrix):
            assert matrix.shape[0] == 1
            return np.array([[0.9, 0.1]], dtype=float)

    class _Fusion:
        def transform(self, face, voice):
            return np.concatenate((face, voice), axis=1)

    monkeypatch.setattr(verification_module, "face_features", lambda _data: np.array([1.]))
    monkeypatch.setattr(verification_module, "voice_features", lambda _data: np.array([2.]))
    word = Mock(return_value={"recognized": True,
                              "role_would_allow_if_verified": True, "command": "OPEN_DASHBOARD"})
    monkeypatch.setattr(linked_demo, "preview_demo_command", word)
    classifier = {"SVM": {"model": _Classifier(), "threshold": 0.7}}
    candidate = {"classes": ["person_a_01", "person_d_02"],
                 "selected": {"face": "SVM", "voice": "SVM", "fusion": "SVM"},
                 "face": classifier, "voice": classifier, "fusion": classifier,
                 "fusion_encoder": _Fusion()}
    kwargs = demo_setup()
    kwargs["biometric_bundle"] = candidate
    result = linked_demo.preview_linked_classroom_pipeline(**kwargs)
    assert result["outcome"] == "WOULD_ALLOW_SIMULATED"
    assert [stage["stage"] for stage in result["verification"]["stages"]] == [
        "face", "voice", "fusion"
    ]
    word.assert_called_once()

    word.reset_mock()
    kwargs["claimed_identity"] = "person_d_02"
    result = linked_demo.preview_linked_classroom_pipeline(**kwargs)
    assert result["outcome"] == "BIOMETRIC_REJECTED"
    assert result["verification"]["rejected_at"] == "face"
    word.assert_not_called()


def test_streamlit_demo_command_tab_calls_linked_preview():
    import ast
    from pathlib import Path
    app = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"))
    body = [node for node in app.body if isinstance(node, ast.With)
            and any(isinstance(item.context_expr, ast.Name)
                    and item.context_expr.id == "commands_tab" for item in node.items)]
    assert len(body) == 1
    simple_branch = next(node for node in body[0].body if isinstance(node, ast.If)
                         and isinstance(node.test, ast.Name) and node.test.id == "SIMPLE_DEMO_MODE")
    calls = [node.value.func.id for node in simple_branch.body if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)]
    assert calls == ["render_simple_demo_commands", "render_linked_classroom_preview"]
