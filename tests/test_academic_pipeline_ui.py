from __future__ import annotations

from biometric import academic_command_pipeline as academic
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES
from ui_academic_pipeline import (
    fingerprint_calibration_matches_gallery, render_academic_pipeline_demo,
)


class FakeStreamlit:
    def __init__(self, *, button=False, camera=b"face", audio=(b"voice", b"command")):
        self.button_value = button
        self.camera_value = camera
        self.audio_values = iter(audio)
        self.messages = []
        self.button_disabled = None
        self.calls = []

    def __getattr__(self, name):
        if name in {"subheader", "caption", "info", "warning", "success", "error", "write"}:
            return lambda value, *args, **kwargs: self.messages.append((name, str(value)))
        raise AttributeError(name)

    def selectbox(self, label, options, **kwargs):
        self.calls.append(("selectbox", label, tuple(options)))
        return options[0]

    def camera_input(self, label, **kwargs):
        self.calls.append(("camera_input", label, kwargs))
        return self.camera_value

    def audio_input(self, label, **kwargs):
        self.calls.append(("audio_input", label, kwargs))
        return next(self.audio_values)

    def button(self, label, **kwargs):
        self.button_disabled = kwargs.get("disabled")
        return self.button_value


def test_fingerprint_calibration_must_match_current_gallery_scope():
    assignments = {identity: {} for identity in OFFICIAL_TEAM_IDENTITIES}
    calibration = {
        "format": "identityguard-socofing-gallery-calibration-v1",
        "partition": "validation", "algorithm": "SVM",
        "matcher_run_id": "synthetic-run", "gallery_size": 3,
    }

    assert fingerprint_calibration_matches_gallery(
        calibration, assignments, "synthetic-run"
    ) is True
    calibration["gallery_size"] = 5
    assert fingerprint_calibration_matches_gallery(
        calibration, assignments, "synthetic-run"
    ) is False


def test_academic_page_shows_unavailable_and_cannot_invoke_pipeline(monkeypatch):
    fake = FakeStreamlit(button=True)
    monkeypatch.setattr("ui_academic_pipeline.st", fake)
    called = []

    render_academic_pipeline_demo(
        biometric_model_available=False,
        command_model_available=False,
        fingerprint_model_available=True,
        fingerprint_options_provider=lambda _identity: {
            "person_a-print": "Assigned hypothetical print",
        },
        run_pipeline=lambda **kwargs: called.append(kwargs),
    )

    assert fake.button_disabled is True
    assert not called
    assert any("unavailable" in message.lower() for _, message in fake.messages)
    assert any(call[0] == "camera_input" for call in fake.calls)
    assert sum(call[0] == "audio_input" for call in fake.calls) == 2


def test_academic_page_passes_captured_inputs_only_after_explicit_run(monkeypatch):
    fake = FakeStreamlit(button=True)
    monkeypatch.setattr("ui_academic_pipeline.st", fake)
    called = []
    options = [("person_a-print", "Person_A · hypothetical SOCOFing sample")]

    render_academic_pipeline_demo(
        biometric_model_available=True,
        command_model_available=True,
        fingerprint_model_available=True,
        fingerprint_options_provider=lambda _identity: dict(options),
        run_pipeline=lambda **kwargs: called.append(kwargs) or {
            "outcome": "COMMAND_MODEL_UNAVAILABLE",
            "identity_decision": "VERIFIED_FOR_ACADEMIC_DEMO",
            "fusion_policy": "AND",
            "stages": [{"stage": "three_factor_verification", "accepted": True,
                        "details": [{"stage": name, "accepted": True,
                                     "status": "SYNTHETIC_PASS"}
                                    for name in ("face", "voice", "fusion", "fingerprint")]},
                       {"stage": "command_model", "accepted": False,
                        "status": "COMMAND_MODEL_UNAVAILABLE"}],
        },
    )

    assert fake.button_disabled is False
    assert called == [{
        "claimed_identity": OFFICIAL_TEAM_IDENTITIES[0],
        "face_bytes": b"face",
        "voice_bytes": b"voice",
        "fingerprint_key": "person_a-print",
        "command_audio": b"command",
    }]
    rendered = " ".join(message for _, message in fake.messages)
    assert all(name in rendered for name in ("face", "voice", "fusion", "fingerprint"))
    assert "not speaker-verified" in rendered
    assert "COMMAND_MODEL_UNAVAILABLE" in rendered


def test_biometric_demo_can_run_and_stop_at_unavailable_command_model(monkeypatch):
    fake = FakeStreamlit(button=True)
    monkeypatch.setattr("ui_academic_pipeline.st", fake)
    called = []

    render_academic_pipeline_demo(
        biometric_model_available=True,
        command_model_available=False,
        fingerprint_model_available=True,
        fingerprint_options_provider=lambda _identity: {
            "person_a-print": "Assigned hypothetical print",
        },
        run_pipeline=lambda **kwargs: called.append(kwargs) or {
            "outcome": "COMMAND_MODEL_UNAVAILABLE",
            "identity_decision": "VERIFIED_FOR_ACADEMIC_DEMO",
            "fusion_policy": "AND",
            "stages": [
                {"stage": "three_factor_verification", "accepted": True,
                 "details": [{"stage": name, "accepted": True,
                              "status": "SYNTHETIC_PASS"}
                             for name in ("face", "voice", "fusion", "fingerprint")]},
                {"stage": "identity_decision", "accepted": True,
                 "status": "VERIFIED_FOR_ACADEMIC_DEMO"},
                {"stage": "command_model", "accepted": False,
                 "status": "COMMAND_MODEL_UNAVAILABLE"},
            ],
        },
    )

    assert fake.button_disabled is False
    assert len(called) == 1
    rendered = " ".join(message for _, message in fake.messages)
    assert "COMMAND_MODEL_UNAVAILABLE" in rendered


def test_biometric_only_ui_run_does_not_require_command_audio_when_model_is_unavailable(monkeypatch):
    fake = FakeStreamlit(button=True, audio=(b"voice", None))
    monkeypatch.setattr("ui_academic_pipeline.st", fake)
    called = []

    render_academic_pipeline_demo(
        biometric_model_available=True,
        command_model_available=False,
        fingerprint_model_available=True,
        fingerprint_options_provider=lambda _identity: {
            "person_a-print": "Assigned hypothetical print",
        },
        run_pipeline=lambda **kwargs: called.append(kwargs) or {
            "outcome": "COMMAND_MODEL_UNAVAILABLE",
            "identity_decision": "VERIFIED_FOR_ACADEMIC_DEMO",
            "fusion_policy": "AND",
            "stages": [
                {"stage": "three_factor_verification", "accepted": True,
                 "details": [{"stage": name, "accepted": True,
                              "status": "SYNTHETIC_PASS"}
                             for name in ("face", "voice", "fusion", "fingerprint")]},
                {"stage": "identity_decision", "accepted": True,
                 "status": "VERIFIED_FOR_ACADEMIC_DEMO"},
                {"stage": "command_model", "accepted": False,
                 "status": "COMMAND_MODEL_UNAVAILABLE"},
            ],
        },
    )

    assert fake.button_disabled is False
    assert len(called) == 1
    assert called[0]["command_audio"] is None
    command_input_call = [call for call in fake.calls if call[0] == "audio_input"][-1]
    assert command_input_call[2]["disabled"] is True
    rendered = " ".join(message for _, message in fake.messages)
    assert all(name in rendered for name in ("face", "voice", "fusion", "fingerprint"))
    assert "COMMAND_MODEL_UNAVAILABLE" in rendered


def test_command_demo_reports_explicit_three_factor_and_decision_policy(monkeypatch):
    monkeypatch.setattr(academic, "verify_three_factor_demo", lambda *a, **k: {
        "demo_only": True, "verified": True, "status": "VERIFICATION_SUCCESS",
        "stages": [{"stage": "face", "accepted": True},
                   {"stage": "voice", "accepted": True},
                   {"stage": "fusion", "accepted": True},
                   {"stage": "fingerprint", "accepted": True}],
        "production_session_issued": False, "protected_action_authorized": False,
    })
    monkeypatch.setattr(academic, "recognize_isolated_command", lambda *a, **k: {
        "accepted": True, "command": "VIEW_REPORT", "spoken_word": "report",
        "confidence": 0.9, "identity": OFFICIAL_TEAM_IDENTITIES[0],
    })
    result = academic.run_three_factor_command_demo(
        claimed_identity=OFFICIAL_TEAM_IDENTITIES[0],
        biometric_bundle={"classes": list(OFFICIAL_TEAM_IDENTITIES)},
        face_bytes=b"face", voice_bytes=b"voice", fingerprint_bytes=b"fingerprint",
        fingerprint_registry=object(), fingerprint_calibration={"synthetic": True},
        command_bundle={"academic_demo_only": True,
                        "dataset_source": "Team Isolated Commands",
                        "classes": ["OPEN_DASHBOARD", "VIEW_REPORT", "LOCK_SESSION"],
                        "identities": {identity: {"confidence_threshold": 0.55}
                                       for identity in OFFICIAL_TEAM_IDENTITIES}},
        command_audio=b"command", users={OFFICIAL_TEAM_IDENTITIES[0]: {"role": "Guest"}},
    )

    assert result["fusion_policy"] == "AND"
    assert result["identity_decision"] == "VERIFIED_FOR_ACADEMIC_DEMO"
    assert any(stage["stage"] == "identity_decision" and stage["accepted"]
               for stage in result["stages"])
    assert result["production_session_issued"] is False
    assert result["protected_action_authorized"] is False
