"""Streamlit controls for the non-authorizing three-modality academic demo."""
from __future__ import annotations

from collections.abc import Callable, Mapping

import streamlit as st

from biometric.trainer import OFFICIAL_TEAM_IDENTITIES


def fingerprint_calibration_matches_gallery(
        calibration: dict, assignments: dict, matcher_run_id: str,
        algorithm: str = "SVM") -> bool:
    """Check that saved validation calibration matches the current gallery."""
    return bool(
        isinstance(calibration, dict)
        and isinstance(assignments, dict)
        and calibration.get("format") == "identityguard-socofing-gallery-calibration-v1"
        and calibration.get("partition") == "validation"
        and calibration.get("algorithm") == algorithm
        and calibration.get("matcher_run_id") == matcher_run_id
        and calibration.get("gallery_size") == len(assignments)
    )


def _uploaded_bytes(value) -> bytes | None:
    if value is None:
        return None
    if hasattr(value, "getvalue"):
        value = value.getvalue()
    return bytes(value) if isinstance(value, (bytes, bytearray, memoryview)) else None


def render_academic_pipeline_demo(
        *, biometric_model_available: bool, command_model_available: bool,
        fingerprint_model_available: bool,
        fingerprint_options_provider: Callable[[str], Mapping[str, object]],
        run_pipeline: Callable[..., dict]) -> None:
    """Render an opt-in face/voice/hypothetical-fingerprint command workflow.

    Runtime model loading and all biometric verification are deferred to the
    explicit Run button callback. This view never grants production access.
    """
    st.subheader("Academic pipeline · Face + Voice + Fingerprint → Command")
    st.caption(
        "Rule-based three-factor fusion: Face AND Voice AND Face+Voice hierarchical "
        "verification AND the same hypothetical SOCOFing identity. Identity is checked "
        "before isolated-word recognition and role permission. No production session "
        "or protected action is issued. SOCOFing mappings are academic assignments, "
        "not the students' physical fingerprints."
    )
    st.caption(
        "The isolated-word classifier is academic-only and uses owner-reviewed labels; "
        "its recordings are not speaker-verified by the protected command intake system."
    )

    biometric_ready = biometric_model_available is True
    command_ready = command_model_available is True
    fingerprint_ready = fingerprint_model_available is True
    if not biometric_ready:
        st.warning("Official three-identity biometric model unavailable. No model will be substituted.")
    if not command_ready:
        st.warning("Academic Team command classifier unavailable. Simple Demo preview models are not accepted.")
    if not fingerprint_ready:
        st.warning("SOCOFing matcher or validation calibration unavailable.")
    verification_ready = biometric_ready and fingerprint_ready

    identity = st.selectbox(
        "Official demonstration identity", OFFICIAL_TEAM_IDENTITIES,
        key="academic_three_factor_identity",
    )
    options = fingerprint_options_provider(identity) if fingerprint_ready else {}
    if not isinstance(options, Mapping):
        options = {}
    option_labels = list(options)
    if option_labels:
        fingerprint_label = st.selectbox(
            "Assigned hypothetical SOCOFing sample", option_labels,
            key="academic_three_factor_fingerprint",
            help="This is an assigned dataset sample, not a physical fingerprint from the student.",
        )
    else:
        fingerprint_label = None
        st.info("No assigned SOCOFing query sample is available for this identity.")

    face_input = st.camera_input(
        "Capture face image", key="academic_three_factor_face",
        disabled=not verification_ready,
    )
    voice_input = st.audio_input(
        "Record biometric voice sample", key="academic_three_factor_voice",
        disabled=not verification_ready,
    )
    command_input = st.audio_input(
        "Record one academic command word (dashboard, report, or lock)",
        key="academic_three_factor_command",
        disabled=not (verification_ready and command_ready),
    )

    face_bytes = _uploaded_bytes(face_input)
    voice_bytes = _uploaded_bytes(voice_input)
    command_bytes = _uploaded_bytes(command_input)
    ready_to_run = bool(
        verification_ready and option_labels and fingerprint_label in options
        and face_bytes and voice_bytes and (not command_ready or command_bytes)
    )
    run_clicked = st.button(
            "Verify all three factors, then check command permission",
            key="academic_three_factor_run", type="primary", disabled=not ready_to_run)
    if ready_to_run and run_clicked:
        try:
            result = run_pipeline(
                claimed_identity=identity,
                face_bytes=face_bytes,
                voice_bytes=voice_bytes,
                fingerprint_key=fingerprint_label,
                command_audio=command_bytes,
            )
        except Exception:
            st.error("Academic pipeline could not complete. No command action was authorized.")
            return
        st.write(f"**Identity decision:** {result.get('identity_decision', 'NOT_VERIFIED')}")
        st.write(f"**Three-modality fusion:** {result.get('fusion_policy', 'AND')} · "
                 f"{result.get('outcome', 'UNKNOWN')}")
        for stage in result.get("stages", []):
            details = stage.get("details")
            if isinstance(details, list):
                for detail in details:
                    st.write(f"{'PASS' if detail.get('accepted') else 'REJECT'} · "
                             f"{detail.get('stage', 'modality')} · "
                             f"{detail.get('status', 'UNKNOWN')}")
                continue
            st.write(f"{'PASS' if stage.get('accepted') else 'REJECT'} · "
                     f"{stage.get('stage', 'stage')} · {stage.get('status', 'UNKNOWN')}")
        if result.get("outcome") == "DEMO_ACTION_READY":
            st.success(result.get("action_result") or "Demo-only action ready.")
        else:
            st.error(f"Pipeline rejected or unavailable: {result.get('outcome', 'UNKNOWN')}")
        st.caption("Production session issued: no · Protected action authorized: no")
