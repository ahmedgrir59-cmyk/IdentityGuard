"""Regression coverage: classroom UI actions stay separate from protected actions."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest

from biometric import demo_actions


def granted(word="OPEN_DASHBOARD", *, identity="person_a_01", role_allowed=True):
    return {
        "outcome": "WOULD_ALLOW_SIMULATED", "claimed_identity": identity,
        "verification": {"verified": True},
        "command": {"command": word, "recognized": True,
                    "role_would_allow_if_verified": role_allowed},
        "session_issued": False, "executed": False,
        "actual_authorization": False,
    }


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setenv("IDENTITYGUARD_LOCAL_DEMO", "1")
    return {"person_a_01": {"role": "Admin"}, "person_d_02": {"role": "Guest"}}


@pytest.mark.parametrize("command,expected", [
    ("OPEN_DASHBOARD", "dashboard"), ("VIEW_REPORT", "report"),
    ("LOCK_SESSION", "minimize"),
])
def test_all_three_classroom_actions_are_mapped_only_after_full_preview(registered, command, expected):
    assert demo_actions.classroom_action_for_preview(granted(command), registered) == expected


def test_guest_only_report_is_allowed(registered):
    assert demo_actions.classroom_action_for_preview(granted("VIEW_REPORT", identity="person_d_02"), registered) == "report"
    assert demo_actions.classroom_action_for_preview(granted("LOCK_SESSION", identity="person_d_02"), registered) is None
    assert demo_actions.classroom_action_for_preview(granted("OPEN_DASHBOARD", identity="person_d_02"), registered) is None


@pytest.mark.parametrize("modification", [
    {"outcome": "BIOMETRIC_REJECTED"}, {"outcome": "COMMAND_REJECTED"},
    {"outcome": "ROLE_DENIED"}, {"verification": {"verified": False}},
    {"command": {"command": "LOCK_SESSION", "recognized": False, "role_would_allow_if_verified": True}},
    {"command": {"command": "LOCK_SESSION", "recognized": True, "role_would_allow_if_verified": False}},
    {"command": {"command": "UNKNOWN", "recognized": True, "role_would_allow_if_verified": True}},
    {"session_issued": True}, {"executed": True}, {"actual_authorization": True},
    {"claimed_identity": "unknown"},
])
def test_no_action_if_any_gate_fails(registered, modification):
    case = granted("LOCK_SESSION")
    case.update(modification)
    assert demo_actions.classroom_action_for_preview(case, registered) is None


def test_demo_opt_in_required_for_action(registered, monkeypatch):
    monkeypatch.delenv("IDENTITYGUARD_LOCAL_DEMO")
    with pytest.raises(PermissionError):
        demo_actions.classroom_action_for_preview(granted(), registered)
    with pytest.raises(PermissionError):
        demo_actions.minimize_classroom_browser()


def test_windows_minimize_fail_closed_for_multiple_matches(registered, monkeypatch):
    monkeypatch.setattr(demo_actions.os, "name", "nt", raising=False)
    minimize = Mock(return_value=True)
    monkeypatch.setattr(demo_actions, "_minimize_window", minimize)
    monkeypatch.setattr(demo_actions, "_identityguard_browser_windows", lambda: [111, 222])
    assert demo_actions.minimize_classroom_browser()["minimized"] is False
    minimize.assert_not_called()
    monkeypatch.setattr(demo_actions, "_identityguard_browser_windows", lambda: [])
    assert demo_actions.minimize_classroom_browser()["minimized"] is False
    minimize.assert_not_called()


def test_windows_minimize_only_exact_single_window(registered, monkeypatch):
    monkeypatch.setattr(demo_actions.os, "name", "nt", raising=False)
    monkeypatch.setattr(demo_actions, "_identityguard_browser_windows", lambda: [222])
    minimize = Mock(return_value=True)
    monkeypatch.setattr(demo_actions, "_minimize_window", minimize)
    assert demo_actions.minimize_classroom_browser()["minimized"] is True
    minimize.assert_called_once_with(222)


def test_no_backend_protected_action_or_model_training_added_to_app():
    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    ast.parse(source)
    fn = next(n for n in ast.parse(source).body
              if isinstance(n, ast.FunctionDef) and n.name == "render_linked_classroom_preview")
    calls = [n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "classroom_action_for_preview" in calls
    assert "minimize_classroom_browser" in calls
    assert "train_all" not in calls
    assert "activate_team_candidate" not in calls
    assert "execute_command" not in calls
