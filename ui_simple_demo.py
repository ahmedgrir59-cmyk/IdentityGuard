"""Streamlit rendering helpers for the isolated Simple Demo workflow."""
from __future__ import annotations

from collections.abc import Callable
import json
from uuid import uuid4

import pandas as pd
import streamlit as st

from biometric.command_enrollment import validate_isolated_word_audio
from biometric.features import face_features, voice_features
from biometric.simple_command_demo import (
    demo_command_readiness, demo_command_records, load_demo_command_model,
    next_demo_recording_round, preview_demo_command, reset_demo_command_training,
    save_demo_command_sample, train_demo_command_models,
)
from biometric.simple_demo import (
    assign_demo_fingerprint_if_available, register_and_save_demo_pair,
    save_demo_pair, train_demo_candidate,
)
from biometric.store import ARTIFACTS, ISOLATED_COMMAND_WORDS, list_users, session_counts
from biometric.trainer import load_models, team_candidate_dirs
from biometric.verify import verify


def render_demo_training_button(
    widget_key: str, dataset_source: str,
    registered_identity_display: Callable[[str, dict | None], str],
) -> None:
    """Train a preview-only classical candidate; never activate or grant access."""
    if dataset_source != "Team Custom Dataset":
        st.warning("Switch the sidebar dataset to Team Custom Dataset before training.")
        return
    people = list_users()
    counts = session_counts()
    st.markdown("#### 3 · Train Models")
    st.caption("Retrain SVM and Random Forest on the registered roster. The active verifier remains unchanged.")
    if people:
        st.dataframe(pd.DataFrame([
            {"Person": registered_identity_display(identity, profile),
             "Paired recordings": counts.get(identity, 0),
             "Minimum needed": max(0, 4 - counts.get(identity, 0))}
            for identity, profile in people.items()
        ]), hide_index=True, width="stretch")
    if not people or len(people) < 2 or any(counts.get(identity, 0) < 4 for identity in people):
        st.info("Need at least 4 different face + voice sessions per person and at least 2 people. More sessions (10+ per person) give a more meaningful evaluation.")
    if st.button("Train Models", type="primary", key=widget_key,
                 disabled=not (len(people) >= 2 and all(counts.get(identity, 0) >= 4 for identity in people))):
        with st.spinner("Training and evaluating classical SVM / Random Forest models for ALL registered people..."):
            try:
                path, report = train_demo_candidate()
                st.session_state["demo_preview_candidate_path"] = str(path)
                st.session_state["demo_preview_report"] = report
                st.success(f"Training completed: {len(people)} identities. New candidate is STAGED, not active.")
            except (ValueError, RuntimeError, OSError, FileExistsError) as exc:
                st.error(f"Training was not completed: {exc}")
    saved_report = st.session_state.get("demo_preview_report")
    if saved_report:
        st.write(f"Candidate evaluation status: **{saved_report.get('evaluation_status', 'UNKNOWN')}**")
        if saved_report.get("evaluation_status") != "PRELIMINARY_EVALUATION":
            st.warning("The independent evaluation evidence is insufficient. Preview is for demonstration only.")
        st.caption("Go to 03 · VERIFY to try a fresh sample against the staged candidate; preview does NOT log anyone in.")

def render_simple_demo_enrollment(
    dataset_source: str,
    registered_identity_display: Callable[[str, dict | None], str],
) -> None:
    st.subheader("01 · ENROLL — Simple classroom workflow")
    st.info("Local academic demo only: no password, no biometric login or command access. Run only on 127.0.0.1; do not expose this mode to a network.")
    if dataset_source != "Team Custom Dataset":
        st.warning("Select 'Team Custom Dataset' in the left sidebar to enroll people.")
        return
    mode = st.radio("Person type", ("Existing person", "New person"),
                    horizontal=True, key="simple_demo_person_type")
    known = list_users()
    identity = None
    display_name = ""
    if mode == "Existing person":
        identity = st.selectbox(
            "Select registered person", list(known),
            format_func=lambda value: registered_identity_display(value, known[value]),
            disabled=not bool(known), key="simple_demo_existing_person",
        )
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            display_name = st.text_input("New person's name", key="simple_demo_new_name")
        with col_b:
            identity = st.text_input("New user ID (English, e.g. person_c_04)",
                                     key="simple_demo_new_id")
        st.caption("New people are registered as Guest only. The ID cannot be changed later.")
    st.markdown("#### 1 · Capture face and voice")
    face_kind = st.radio("Face", ("Camera", "Upload image"),
                         horizontal=True, key="simple_demo_face_kind")
    if face_kind == "Camera":
        face_file = st.camera_input("Take a clear face photo", key="simple_demo_face_camera")
    else:
        face_file = st.file_uploader("Upload face JPG or PNG", type=["jpg", "jpeg", "png"],
                                     key="simple_demo_face_file")
    voice_kind = st.radio("Voice", ("Microphone", "Upload WAV"),
                          horizontal=True, key="simple_demo_voice_kind")
    if voice_kind == "Microphone":
        voice_file = st.audio_input("Record 2–5 seconds of natural speech", sample_rate=16000,
                                    key="simple_demo_voice_microphone")
    else:
        voice_file = st.file_uploader("Upload WAV voice recording", type=["wav"],
                                      key="simple_demo_voice_file")
    consent = st.checkbox(
        "This person agrees to their face and voice being stored locally for the university project",
        key="simple_demo_consent",
    )
    st.markdown("#### 2 · Save Samples")
    if st.button("Save Samples", type="primary", key="simple_demo_save",
                 disabled=not (bool(identity) and consent)):
        face_bytes = face_file.getvalue() if face_file is not None else None
        voice_bytes = voice_file.getvalue() if voice_file is not None else None
        try:
            if not face_bytes or not voice_bytes:
                raise ValueError("Capture one face photo and one voice recording first.")
            # Reject unusable media BEFORE registering a new identity.
            face_features(face_bytes)
            voice_features(voice_bytes)
            if mode == "New person":
                registered, sample_id = register_and_save_demo_pair(
                    identity, display_name, face_bytes, voice_bytes, consent=consent,
                )
            else:
                registered = identity
                sample_id = save_demo_pair(registered, face_bytes, voice_bytes, consent=consent)
            st.success(f"Saved session {sample_id} for {registered}. No previous VERIFY was required.")
            st.caption("Take fresh different recordings, not repeated uploads. "
                       "New training happens only after you press Train Models.")
            if mode == "New person":
                try:
                    subject = assign_demo_fingerprint_if_available(registered)
                    st.info(f"Academic SOCOFing simulation subject {subject} assigned automatically. Not a physical finger scan.")
                except (ValueError, OSError, PermissionError) as exc:
                    st.warning(f"Face/voice saved. SOCOFing assignment is pending: {exc}")
        except (ValueError, RuntimeError, OSError, PermissionError) as exc:
            st.error(f"Sample not saved: {exc}")
    st.divider()
    render_demo_training_button("simple_demo_train_enroll", dataset_source, registered_identity_display)

def render_simple_demo_verify(
    dataset_source: str,
    render_assigned_socofing_simulation: Callable[[str, dict], None],
) -> None:
    st.subheader("03 · VERIFY — Preview new trained candidate")
    st.caption("Recognition demo only. This will not issue a login session or authorize speech commands.")
    candidate_dirs = team_candidate_dirs()
    if not candidate_dirs:
        st.warning("No trained staged candidate found. Save enough samples, then press Train Models in ENROLL.")
        return
    chosen = st.selectbox("Model to preview", candidate_dirs,
                          format_func=lambda path: path.name, key="simple_demo_verify_candidate")
    if (not chosen.is_relative_to(ARTIFACTS.resolve()) if chosen.is_absolute() else False):
        st.error("Invalid candidate folder")
        return
    bundle = load_models(chosen)
    if not bundle or not bundle.get("classes"):
        st.error("The candidate model is missing or invalid")
        return
    claimed = st.selectbox("Claimed person", bundle["classes"], key="simple_demo_verify_claim")
    mode = st.radio("Verification method", ("Hierarchical", "Face Only", "Voice Only", "Early Fusion"),
                    horizontal=True, key="simple_demo_verify_mode")
    face_input = st.camera_input("Capture fresh face (not a training photo)", key="simple_demo_verify_face") 
    voice_input = st.audio_input("Record fresh voice", sample_rate=16000,
                                 key="simple_demo_verify_voice")
    if st.button("Run verification preview", type="primary", key="simple_demo_verify_run"):
        try:
            result = verify(bundle, claimed, mode=mode,
                            face_bytes=face_input.getvalue() if face_input is not None else None,
                            voice_bytes=voice_input.getvalue() if voice_input is not None else None)
            if result["verified"]:
                st.success(f"ACCEPTED for claim {claimed} in this PREVIEW. No authentication session was created.")
            else:
                st.error(f"REJECTED at {result.get('rejected_at')}: {result.get('rejection_reason')}")
            for stage in result.get("stages", []):
                st.write(f"{stage['stage']}: predicted **{stage['predicted_identity']}** · "
                         f"score **{stage['claimed_score']:.4f}** · threshold **{stage['threshold']:.4f}** · "
                         f"{'PASS' if stage['accepted'] else 'FAIL'}")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Preview not completed: {exc}")
    st.warning("A successful preview is NOT an independently validated biometric authentication result. The active protected verifier remains unchanged.")
    if dataset_source == "Team Custom Dataset":
        render_assigned_socofing_simulation(claimed, list_users())

def render_simple_demo_commands(
    dataset_source: str,
    registered_identity_display: Callable[[str, dict | None], str],
) -> None:
    """Quick classroom flow; never authenticates users or runs protected commands."""
    st.subheader("04 · SPEECH COMMANDS")
    st.caption("Choose a person → record a word → save 5 takes per word → train → test. "
               "Local traditional ML demo; no biometric login or protected action.")
    if dataset_source != "Team Custom Dataset":
        st.warning("Choose Team Custom Dataset in the sidebar first.")
        return
    people = list_users()
    if not people:
        st.warning("Register a person in ENROLL first.")
        return
    if st.session_state.get("simple_command_reset_notice"):
        st.success(st.session_state.pop("simple_command_reset_notice"))
    if st.session_state.get("simple_command_saved"):
        st.success(st.session_state.pop("simple_command_saved"))
    if "simple_command_recording_epoch" not in st.session_state:
        st.session_state["simple_command_recording_epoch"] = uuid4().hex[:8]
    epoch = st.session_state["simple_command_recording_epoch"]

    st.markdown("#### Record & save")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        identity = st.selectbox(
            "Person (training label, not identity verification)", list(people),
            format_func=lambda key: registered_identity_display(key, people[key]),
            key="simple_command_person",
        )
    with c2:
        command = st.selectbox(
            "Command to say", list(ISOLATED_COMMAND_WORDS),
            format_func=lambda key: ISOLATED_COMMAND_WORDS[key],
            key="simple_command_word",
        )
    saved_records = demo_command_records(people)
    counts = demo_command_readiness(people)
    st.caption(f"Recording progress for **{registered_identity_display(identity, people[identity])}**")
    progress_cols = st.columns(len(ISOLATED_COMMAND_WORDS))
    for col, (cmd, spoken) in zip(progress_cols, ISOLATED_COMMAND_WORDS.items()):
        count = counts["counts"].get(identity, {}).get(cmd, 0)
        with col:
            st.write(f"**{spoken}** · {count} / 5")
            st.progress(min(count / 5, 1.0))

    round_id, _ = next_demo_recording_round(identity, command, records=saved_records)
    saved_count = counts["counts"].get(identity, {}).get(command, 0)
    st.write(f"Say **{ISOLATED_COMMAND_WORDS[command]}** once, then press Save Recording. "
             f"Next take: **{saved_count + 1}**. Record a fresh take each time.")
    # A fresh key avoids reusing an earlier recording after Save or Reset.
    audio_key = f"simple_command_capture_{epoch}_{identity}_{command}_{round_id}"
    clip = st.audio_input("Record Command", sample_rate=16000, key=audio_key)
    consent = st.checkbox("The speaker agrees to this university recording",
                          key="simple_command_consent")
    if clip is not None:
        try:
            quality = validate_isolated_word_audio(clip.getvalue())
            st.caption(f"Recording valid · {quality['duration_seconds']:.2f} seconds")
        except ValueError as exc:
            st.warning(f"Recording needs another take: {exc}")
    save_col, retry_col = st.columns(2)
    with save_col:
        save_clicked = st.button("Save Recording", type="primary",
                                 key="simple_command_save",
                                 disabled=clip is None or not consent,
                                 width="stretch")
    with retry_col:
        retry_clicked = st.button("Record Again", key="simple_command_retry",
                                  disabled=clip is None, width="stretch")
    if retry_clicked:
        st.session_state["simple_command_recording_epoch"] = uuid4().hex[:8]
        st.rerun()
    if save_clicked:
        try:
            save_demo_command_sample(
                identity, command, clip.getvalue(), consent_confirmed=consent,
                recording_round=round_id, word_confirmed=True,
            )
            st.session_state["simple_command_saved"] = (
                f"Saved {ISOLATED_COMMAND_WORDS[command]} recording "
                f"{saved_count + 1}. Record another take whenever you're ready."
            )
            st.session_state["simple_command_recording_epoch"] = uuid4().hex[:8]
            st.rerun()
        except (ValueError, PermissionError, OSError) as exc:
            st.error(f"Recording not saved: {exc}")

    st.divider()
    st.markdown("#### Train Commands")
    ready = counts["ready"]
    if identity in ready:
        st.success("This person has enough saved recordings to start a demo training run.")
    else:
        st.caption("Save at least 5 different recordings per word. "
                   "The data must also allow separate training / validation / test rounds.")
    if ready:
        st.caption("Ready for training: " + ", ".join(ready))
    if st.button("Train Commands", type="primary", key="simple_command_train",
                 disabled=not bool(ready)):
        try:
            with st.spinner("Training traditional SVM and Random Forest classifiers..."):
                report = train_demo_command_models()
            st.session_state["simple_command_train_notice"] = (
                "Trained classroom models for: " + ", ".join(report["identities_trained"])
            )
            st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Training failed: {exc}")
    if st.session_state.get("simple_command_train_notice"):
        st.success(st.session_state.pop("simple_command_train_notice"))

    bundle = load_demo_command_model()
    if bundle is not None:
        st.divider()
        st.markdown("#### Test a NEW recording")
        trained = [p for p in bundle.get("identities", {}) if p in people]
        if trained:
            col_person, col_expected = st.columns(2)
            with col_person:
                demo_person = st.selectbox(
                    "Whose trained command model to test (not authenticated)",
                    trained, key="simple_command_test_identity",
                    format_func=lambda key: registered_identity_display(key, people[key]),
                )
            with col_expected:
                expected_command = st.selectbox(
                    "Word you will actually say (for checking the prediction)",
                    list(ISOLATED_COMMAND_WORDS),
                    format_func=lambda key: ISOLATED_COMMAND_WORDS[key],
                    key="simple_command_test_expected",
                )
            test_clip = st.audio_input(
                "Say the word again, in a NEW recording", sample_rate=16000,
                key=f"simple_command_test_clip_{epoch}",
            )
            if st.button("Test Command", type="primary",
                         key="simple_command_test_button", disabled=test_clip is None):
                try:
                    result = preview_demo_command(demo_person, test_clip.getvalue(), bundle=bundle)
                    predicted = result["command"]
                    st.write(f"**Expected:** {ISOLATED_COMMAND_WORDS[expected_command]}  |  "
                             f"**Predicted:** {result['spoken_word']}")
                    st.write(f"Confidence **{result['confidence']:.1%}** · "
                             f"minimum **{result['threshold']:.0%}** · "
                             f"**{result['model']}**")
                    if predicted != expected_command:
                        st.error("WRONG WORD — the classifier confused this recording with another command.")
                    elif not result["recognized"]:
                        st.warning("RIGHT WORD, LOW CONFIDENCE — the preview rejects this take.")
                    else:
                        st.success("CORRECT WORD — recognized confidently on a new recording.")
                    if result["recognized"]:
                        if result["role_would_allow_if_verified"]:
                            st.info("Role check: would be ALLOWED *after* real identity verification.")
                        else:
                            st.info("Role check: would be DENIED even after identity verification.")
                    st.caption("Classroom test only. The selected person is an unverified label; "
                               "this does not authorize or execute a real command.")
                except (ValueError, OSError, PermissionError) as exc:
                    st.error(f"Could not test command: {exc}")
        else:
            st.warning("No current registered person in this trained model. Retrain with available data.")
        with st.expander("SVM vs Random Forest — evaluation details"):
            runs = sorted((ARTIFACTS / "simple_command_demo_runs").glob("run_*"))
            if runs:
                metrics_path = runs[-1] / "demo_command_metrics.json"
                if metrics_path.is_file():
                    report = json.loads(metrics_path.read_text(encoding="utf-8"))
                    for person, info in report.get("per_identity", {}).items():
                        st.write(f"**{person}** · Selected: **{info['selected']}**")
                        st.dataframe(pd.DataFrame(info["results"]), hide_index=True,
                                     width="stretch")
                    st.caption(report.get("note", ""))

    with st.expander("Start over — Reset Command Training"):
        st.warning("This resets ONLY Simple COMMANDS demo recordings and its trained demo models "
                   "for ALL people. Face, voice verification, SOCOFing, and protected commands "
                   "are untouched. A recoverable backup is created automatically.")
        reset_ok = st.checkbox("I confirm: archive all classroom command recordings and models",
                               key=f"simple_command_reset_confirm_{epoch}")
        if st.button("Reset Command Training", key="simple_command_reset_button",
                     disabled=not reset_ok):
            try:
                result = reset_demo_command_training(confirmed=True)
                st.session_state["simple_command_reset_notice"] = (
                    f"Demo commands reset ({result['recordings']} clips, "
                    f"{result['model_runs']} trained runs archived). "
                    f"Backup: {result['backup_dir'] or 'no saved demo data'}"
                )
                st.session_state["simple_command_recording_epoch"] = uuid4().hex[:8]
                st.session_state.pop("simple_command_saved", None)
                st.session_state.pop("simple_command_train_notice", None)
                st.rerun()
            except (OSError, ValueError, PermissionError) as exc:
                st.error(f"Reset failed; nothing should be manually deleted: {exc}")
