"""Non-mutating UI contract checks for the four Simple Demo sections."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import tempfile

import pytest
from streamlit.testing.v1 import AppTest


UI_TEST_ROOT_ENV = "IDENTITYGUARD_UI_TEST_ROOT"
DEMO_ENV = "IDENTITYGUARD_LOCAL_DEMO"
RENDER_FUNCTIONS = {
    "render_demo_training_button",
    "render_simple_demo_enrollment",
    "render_simple_demo_verify",
    "render_simple_demo_commands",
}


def _isolated_root() -> Path:
    value = os.environ.get(UI_TEST_ROOT_ENV)
    if not value:
        pytest.skip(f"Set {UI_TEST_ROOT_ENV} to an isolated IdentityGuard test copy.")

    root = Path(value).resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if not root.is_relative_to(temp_root) or not root.name.startswith("IdentityGuard_Test_"):
        pytest.fail(f"Refusing to render app outside an isolated test copy: {root}")
    if not (root / "app.py").is_file():
        pytest.fail(f"The isolated test copy has no app.py: {root}")
    return root


def _source_functions(root: Path) -> dict[str, ast.FunctionDef]:
    found: dict[str, ast.FunctionDef] = {}
    for filename in ("app.py", "ui_simple_demo.py"):
        path = root / filename
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in RENDER_FUNCTIONS:
                assert node.name not in found, f"Duplicate Simple Demo renderer: {node.name}"
                found[node.name] = node
    assert found.keys() == RENDER_FUNCTIONS
    return found


def _literal_widget_keys(function: ast.FunctionDef) -> set[str]:
    keys = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"):
            continue
        for keyword in node.keywords:
            if keyword.arg == "key":
                if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                    keys.add(keyword.value.value)
                elif isinstance(keyword.value, ast.JoinedStr):
                    keys.add(ast.unparse(keyword.value))
    return keys


def _session_state_keys(function: ast.FunctionDef) -> set[str]:
    keys = set()
    for node in ast.walk(function):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "st"
                and node.value.attr == "session_state"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "st"
                and node.func.value.attr == "session_state"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            keys.add(node.args[0].value)
    return keys


def _training_button_call_keys(root: Path) -> set[str]:
    keys = set()
    for filename in ("app.py", "ui_simple_demo.py"):
        path = root / filename
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "render_demo_training_button"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                keys.add(node.args[0].value)
    return keys


def _element_strings(tab) -> list[str]:
    values = []
    for element_type in ("header", "subheader", "markdown", "caption", "info", "warning", "button"):
        for element in getattr(tab, element_type, ()):
            for attribute in ("label", "value"):
                value = getattr(element, attribute, None)
                if isinstance(value, str):
                    values.append(value)
    return values


def _widget_keys(tab) -> set[str]:
    keys = set()
    for element_type in ("button", "checkbox", "radio", "selectbox", "text_input"):
        for element in getattr(tab, element_type, ()):
            key = getattr(element, "key", None)
            if isinstance(key, str):
                keys.add(key)
    return keys


@pytest.fixture
def simple_demo_app(monkeypatch):
    root = _isolated_root()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "users.json").write_text(json.dumps({
        "synthetic_admin_01": {"name": "Synthetic Admin", "role": "Admin"},
        "synthetic_guest_01": {"name": "Synthetic Guest", "role": "Guest"},
    }), encoding="utf-8")

    monkeypatch.setenv(DEMO_ENV, "1")
    return AppTest.from_file(str(root / "app.py")).run(timeout=60)


def test_simple_demo_sections_render_with_synthetic_users(simple_demo_app):
    app = simple_demo_app
    assert not app.exception
    assert len(app.tabs) == 8

    enroll = _element_strings(app.tabs[0])
    train = _element_strings(app.tabs[1])
    verify = _element_strings(app.tabs[2])
    commands = _element_strings(app.tabs[3])

    assert any("01 · ENROLL — Simple classroom workflow" in value for value in enroll)
    assert any("3 · Train Models" in value for value in train)
    assert any("03 · VERIFY — Preview new trained candidate" in value for value in verify)
    assert any("04 · SPEECH COMMANDS" in value for value in commands)

    # No action is clicked; readiness requirements keep both training buttons disabled.
    assert "simple_demo_save" in _widget_keys(app.tabs[0])
    assert "simple_demo_train_tab" in _widget_keys(app.tabs[1])
    assert "simple_command_save" in _widget_keys(app.tabs[3])


def test_simple_demo_widget_and_session_keys_survive_module_moves():
    root = _isolated_root()
    functions = _source_functions(root)
    assert _training_button_call_keys(root) == {
        "simple_demo_train_enroll", "simple_demo_train_tab",
    }

    expected_widget_keys = {
        "render_simple_demo_enrollment": {
            "simple_demo_person_type", "simple_demo_existing_person", "simple_demo_new_name",
            "simple_demo_new_id", "simple_demo_face_kind", "simple_demo_face_camera",
            "simple_demo_face_file", "simple_demo_voice_kind", "simple_demo_voice_microphone",
            "simple_demo_voice_file", "simple_demo_consent", "simple_demo_save",
        },
        "render_simple_demo_verify": {
            "simple_demo_verify_candidate", "simple_demo_verify_claim", "simple_demo_verify_mode",
            "simple_demo_verify_face", "simple_demo_verify_voice", "simple_demo_verify_run",
        },
        "render_simple_demo_commands": {
            "simple_command_consent", "simple_command_person", "simple_command_word",
            "simple_command_save", "simple_command_retry", "simple_command_train",
            "simple_command_test_identity", "simple_command_test_expected",
            "simple_command_test_button", "simple_command_reset_button",
            "f'simple_command_reset_confirm_{epoch}'", "f'simple_command_test_clip_{epoch}'",
        },
    }
    for function_name, expected in expected_widget_keys.items():
        assert expected <= _literal_widget_keys(functions[function_name])

    assert {"demo_preview_candidate_path", "demo_preview_report"} <= _session_state_keys(
        functions["render_demo_training_button"]
    )
    assert {
        "simple_command_recording_epoch", "simple_command_saved", "simple_command_train_notice",
        "simple_command_reset_notice",
    } <= _session_state_keys(functions["render_simple_demo_commands"])
