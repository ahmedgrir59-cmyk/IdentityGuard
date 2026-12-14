"""Streamlit interface for hierarchical biometric verification (traditional ML)."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import pandas as pd
import streamlit as st
from ui_simple_demo import (
    render_demo_training_button, render_simple_demo_enrollment,
    render_simple_demo_verify, render_simple_demo_commands,
)
from ui_enrollment import render_current_identity_roster
from ui_guide import render_guide
from ui_academic_pipeline import (
    fingerprint_calibration_matches_gallery, render_academic_pipeline_demo,
)

from biometric.store import (
    ARTIFACTS, COMMAND_WORDS, ISOLATED_COMMAND_WORDS, FINGERPRINT_LABELS, DATA, ROLES,
    add_command_audio, command_samples, init_storage,
    isolated_command_samples, list_users, session_counts, sessions,
    isolated_command_sample_approved,
)
from biometric.trainer import (
    latest_team_artifacts,
    load_models,
    load_metrics,
    new_team_candidate_dir, team_candidate_dirs, activate_team_candidate,
    validate_team_candidate_activation_evidence,
    train_all, inspect_training_readiness, is_dynamic_candidate_comparable,
)
from biometric.ravdess import (
    RAVDESS_ARTIFACTS,
    latest_ravdess_artifacts,
    latest_unique_voice_evaluation,
    evaluate_unique_ravdess_voice,
    new_ravdess_run_dir,
    run_ravdess_experiment,
)
from biometric.verify import verify_fingerprint_claim
from biometric.simple_demo import DEMO_ENV
from biometric.live_evaluation import compare_live_inputs
from biometric.socofing import (
    index_socofing, latest_socofing_artifacts, load_socofing_bundle,
    load_socofing_metrics, run_socofing_experiment, verify_socofing_upload,
)
from biometric.commands import (
    latest_command_artifacts, latest_isolated_command_artifacts,
    load_isolated_command_bundle, train_commands, train_isolated_commands, PERMISSIONS,
    isolated_command_training_readiness,
)
from biometric.command_enrollment import validate_isolated_word_audio
from biometric.simple_command_demo import load_demo_command_model
from biometric.pipeline import (
    BiometricCommandPipeline, ensure_flexible_verification_api, model_revision,
)
from biometric.linked_demo import preview_linked_classroom_pipeline
from biometric.demo_actions import classroom_action_for_preview, minimize_classroom_browser
from biometric.trainer import OFFICIAL_TEAM_IDENTITIES
from biometric.fingerprint_simulation import FingerprintSimulationRegistry, SIMULATION_LABEL
from biometric.academic_demo_models import (
    latest_academic_demo_artifacts, load_academic_demo_bundle,
)
from biometric.academic_command_pipeline import (
    latest_academic_command_artifacts, load_academic_command_bundle,
    run_three_factor_command_demo,
)

st.set_page_config(
    page_title="IdentityGuard | Multimodal Biometrics",
    page_icon="🛡️", layout="wide", initial_sidebar_state="expanded"
)
init_storage()
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stApp"] {font-family: 'Inter', system-ui, sans-serif;}
[data-testid="stAppViewContainer"] {background: radial-gradient(circle at 80% 0%, #162946 0%, #071221 45%, #080e19 100%); color:#f1f6ff;}
[data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p {color:#d7e3f3;}
[data-testid="stSidebar"] {background:#0b1628;border-right:1px solid #22324b;color:#e7effa;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#d2deee!important;}
.block-container {padding-top:1.5rem;max-width:1320px;}
h1,h2,h3 {letter-spacing:-.035em;}
h1 {font-size:2.5rem!important;font-weight:800!important;}
div[data-testid="stMetric"] {background:linear-gradient(145deg,#14253a,#0d1b30);border:1px solid #2a405f;border-radius:16px;padding:18px;}
div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] * {color:#f1f6ff!important;}
div[data-testid="stMetricValue"] {font-weight:800;}
div[data-testid="stButton"] button[kind="primary"] {background:linear-gradient(100deg,#1869e2,#14b8a6);border:none;border-radius:10px;font-weight:700;}
div[data-testid="stButton"] button {border-radius:10px;background:#162944;color:#eef5ff;border:1px solid #547092;font-weight:600;}
div[data-testid="stButton"] button:hover {background:#234365;color:#fff;border-color:#67cfc4;}
div[data-testid="stButton"] button:disabled {background:#172235;color:#a9b8cc;border-color:#34465f;}
[data-testid="stWidgetLabel"] p, label, [data-testid="stCaptionContainer"] {color:#d0dced!important;}
[data-baseweb="select"] *, [data-baseweb="input"] input, textarea {color:#101b2b;}
div[data-testid="stAlert"],div[data-testid="stAlert"] * {background:#142a43!important;color:#eef5ff!important;}
div[data-testid="stAlert"] {border:1px solid #416484!important;border-radius:10px;}
[data-baseweb="tab-list"] {gap:6px; flex-wrap:wrap;}
[data-baseweb="tab"] {border-radius:9px 9px 0 0; padding:11px 14px;font-weight:600;color:#d4e1f3!important;}
[data-baseweb="tab"] * {color:#d4e1f3!important;}
[data-baseweb="tab"][aria-selected="true"],
[data-baseweb="tab"][aria-selected="true"] * {color:#54e2d4!important;}
.dashboard-banner {border:1px solid #2a486f;background:linear-gradient(110deg,#10223b,#102a3a);border-radius:20px;padding:22px 26px;margin-bottom:20px;}
.dashboard-banner h1{margin:0;font-size:2.5rem;}.eyebrow{color:#5de0d1;letter-spacing:.17em;font-size:.75rem;font-weight:800;}
.dashboard-banner p{color:#aec2df;font-size:1rem;margin-top:10px;margin-bottom:0;}
.small-note{font-size:.82rem;color:#b9c8dd;line-height:1.65;}
.pipeline{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 18px;}
.pipe{border:1px solid #285477;border-radius:10px;padding:12px 15px;background:#11243a;font-weight:600;color:#d8eaff;font-size:.85rem;}
.flow-arr{color:#62d6c6;padding-top:12px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="dashboard-banner">
  <div class="eyebrow">TRADITIONAL MACHINE LEARNING · BIOMETRIC INTELLIGENCE</div>
  <h1>🛡️ IdentityGuard <span style="color:#44d7ca">AI</span></h1>
  <p>Hierarchical face + voice verification · Early feature fusion · Fingerprint · Voice commands</p>
</div>
""", unsafe_allow_html=True)

SIMPLE_DEMO_MODE = os.environ.get(DEMO_ENV) == "1"
PIPELINE_CACHE_API_VERSION = 2


@st.cache_resource
def _cached_verification_pipeline(api_version: int):
    if api_version != PIPELINE_CACHE_API_VERSION:
        raise ValueError("Unsupported biometric pipeline cache API version.")
    return BiometricCommandPipeline()


def shared_verification_pipeline():
    cached = _cached_verification_pipeline(PIPELINE_CACHE_API_VERSION)

    def rebuild_pipeline():
        _cached_verification_pipeline.clear()
        return _cached_verification_pipeline(PIPELINE_CACHE_API_VERSION)

    return ensure_flexible_verification_api(cached, rebuild_pipeline)


def registered_identity_display(identity: str, profile: dict | None = None) -> str:
    profile = profile or {}
    name = ("Person_E (Person_E)" if identity == "person_e_01"
            else str(profile.get("name", identity)).strip().title())
    return f"{name} · {identity}"


def clear_identity_source_state():
    shared_verification_pipeline().revoke(
        st.session_state.pop("verified_session_token", None)
    )
    st.session_state.pop("verified_auth", None)
    st.session_state.pop("identity_training_report", None)


with st.sidebar:
    dataset_source = st.selectbox(
        "Identity dataset",
        ["Team Custom Dataset", "RAVDESS"],
        key="identity_dataset_source",
        on_change=clear_identity_source_state,
        help="Select which identity models, reports, and VERIFY flow to use.",
    )

source_artifacts = (
    latest_team_artifacts() if dataset_source == "Team Custom Dataset"
    else (latest_ravdess_artifacts() or RAVDESS_ARTIFACTS)
)
users = list_users()
records = sessions()
metrics = load_metrics(source_artifacts)
model_ready = (source_artifacts / "models.joblib").exists()
legacy_command_artifacts = latest_command_artifacts()
isolated_command_artifacts = latest_isolated_command_artifacts()
command_ready = (isolated_command_artifacts is not None
                 and dataset_source == "Team Custom Dataset")
cols = st.columns(4)
cols[0].metric("Enrolled people", len(users))
cols[1].metric("Paired sessions", len(records))
cols[2].metric(f"{dataset_source} models", "Ready" if model_ready else "Not trained")
cols[3].metric("Isolated-word command model", "Ready" if command_ready else "Unavailable")

with st.sidebar:
    st.markdown("### 🛡️ IdentityGuard")
    st.caption("School project · No deep learning")
    st.markdown("**Core verification modes**")
    st.markdown("Face Only · Voice Only · Early Fusion · Hierarchical")
    st.markdown("**Bonus features**")
    st.markdown("✓ Role-gated speech commands  \n✓ Live browser camera / microphone  \n✓ Custom team dataset  \n✓ Optional fingerprint images")
    st.divider()
    st.info("🔐 Demo only. No liveness checks, anti-spoofing, encryption at rest, or real access-control integration.")
    st.caption("Biometric data stays in local data/ folder. Don't upload to a public Git repository.")

register, training, verify_tab, commands_tab, results, guide, fingerprint_tab, live_eval_tab = st.tabs([
    "01 · ENROLL", "02 · TRAIN", "03 · VERIFY", "04 · COMMANDS", "05 · RESULTS", "06 · GUIDE",
    "07 · FINGERPRINT", "08 · LIVE CANDIDATE LAB"
])


def upload_bytes(camera_or_mic, uploaded):
    obj = camera_or_mic if camera_or_mic is not None else uploaded
    return obj.getvalue() if obj is not None else None


@st.cache_resource(show_spinner="Indexing local SOCOFing filenames…")
def cached_socofing_index():
    """Read-only shared SOCOFing index; the returned index is never mutated."""
    return index_socofing()


def render_assigned_socofing_simulation(claimed_identity: str, identity_users: dict) -> None:
    """Render a dataset-only diagnostic that cannot issue or modify a session."""
    with st.expander("Optional assigned SOCOFing fingerprint simulation"):
        st.caption(
            "This is a separate academic dataset diagnostic and can be inspected even when face/voice "
            "verification rejects. The assigned SOCOFing subject is hypothetical data; an Altered query "
            "is a synthetic variation, not an independent capture or this person's physical fingerprint. "
            "It cannot override the face/voice result or create, extend, or upgrade a session, role, "
            "permission, or command access."
        )
        assignment_path = DATA / "fingerprint_simulation_assignments.json"
        try:
            assignment_manifest = json.loads(assignment_path.read_text(encoding="utf-8"))
            assignment = assignment_manifest.get("assignments", {}).get(claimed_identity)
            matcher_run = latest_socofing_artifacts()
            if not assignment:
                st.warning("No persistent SOCOFing simulation subject is assigned to this identity.")
                return
            if not matcher_run:
                st.warning("No saved SOCOFing matcher is available; no fingerprint result was run.")
                return
            evaluation_dir = Path(assignment_manifest.get("evaluation_report_path", ""))
            if not evaluation_dir.is_absolute():
                evaluation_dir = (Path.cwd() / evaluation_dir).resolve()
            allowed_report_root = (ARTIFACTS / "fingerprint_simulation" / "evaluations").resolve()
            if not evaluation_dir.is_relative_to(allowed_report_root):
                raise ValueError("Saved gallery calibration report is outside the evaluation directory.")
            report_payload = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
            algorithms = report_payload.get("algorithms", {})
            available = [name for name in ("SVM", "Random Forest") if name in algorithms]
            if not available:
                st.warning("No saved SOCOFing validation calibration is available.")
                return
            algorithm = st.selectbox("SOCOFing matcher", available, key="verify_socofing_algorithm")
            calibration = algorithms[algorithm].get("calibration", {})
            all_assignments = assignment_manifest.get("assignments", {})
            index = cached_socofing_index()
            if (assignment_manifest.get("matcher_run_id") != matcher_run.name
                    or calibration.get("matcher_run_id") != matcher_run.name
                    or calibration.get("gallery_size") != len(all_assignments)):
                dynamic = st.session_state.get("verify_socofing_dynamic_calibration", {})
                if (dynamic.get("matcher_run_id") == matcher_run.name
                        and dynamic.get("gallery_size") == len(all_assignments)
                        and dynamic.get("algorithm") == algorithm):
                    calibration = dynamic["calibration"]
                else:
                    st.info(
                        "The saved validation calibration does not match the current assigned gallery. "
                        "A new calibration can use only the SOCOFing validation partition; it does not "
                        "affect face/voice thresholds or authentication."
                    )
                    if st.button(
                        "Calibrate assigned gallery on validation partition",
                        key="calibrate_assigned_socofing_gallery",
                    ):
                        try:
                            from biometric.fingerprint_simulation import FingerprintSimulationRegistry
                            registry = FingerprintSimulationRegistry(
                                index=index, users=identity_users,
                                matcher_run_dir=matcher_run, manifest_path=assignment_path,
                            )
                            with st.spinner("Calibrating the simulated fingerprint gallery on validation subjects…"):
                                new_calibration = registry.calibrate_gallery_threshold(algorithm)
                            st.session_state["verify_socofing_dynamic_calibration"] = {
                                "matcher_run_id": matcher_run.name,
                                "gallery_size": len(all_assignments),
                                "algorithm": algorithm,
                                "calibration": new_calibration,
                            }
                            st.rerun()
                        except (ValueError, OSError) as exc:
                            st.error(f"Validation calibration did not complete: {exc}")
                    return

            probe_kind = st.radio(
                "Probe type",
                ("Same assigned finger · Altered variation",
                 "Different mapped identity · Altered variation"),
                key="verify_socofing_probe_kind",
            )
            probe_identity = claimed_identity
            if probe_kind.startswith("Different mapped"):
                alternatives = [identity for identity in all_assignments if identity != claimed_identity]
                if not alternatives:
                    st.warning("No second assigned identity is available for a negative comparison.")
                    return
                probe_identity = st.selectbox(
                    "Other assigned identity used for the negative probe", alternatives,
                    key="verify_socofing_other_identity",
                )
            probe_assignment = all_assignments.get(probe_identity, {})
            finger_keys = [row.get("identity_key") for row in probe_assignment.get("fingerprints", [])
                           if row.get("identity_key") in index.identities]
            if not finger_keys:
                st.warning("The assigned fingerprint is not present in the current SOCOFing index.")
                return
            fingerprint_key = st.selectbox(
                "Assigned dataset finger", finger_keys,
                key="verify_socofing_finger_key",
            )
            variants = index.identities[fingerprint_key].altered
            if not variants:
                st.warning("No Altered query image is indexed for this assigned finger.")
                return
            variant = st.selectbox(
                "Altered query image", variants,
                format_func=lambda row: f"{row.severity} · {row.operation}",
                key="verify_socofing_probe_variant",
            )
            query_key = (claimed_identity, probe_identity, fingerprint_key, str(variant.path))
            if st.button("Run non-authorizing fingerprint match", key="run_assigned_socofing_match"):
                from biometric.fingerprint_simulation import FingerprintSimulationRegistry
                registry = FingerprintSimulationRegistry(
                    index=index, users=identity_users,
                    matcher_run_dir=matcher_run, manifest_path=assignment_path,
                )
                match = registry.identify_image(
                    variant.path, algorithm=algorithm, calibration=calibration,
                    claimed_identity=claimed_identity,
                )
                st.session_state["verify_socofing_simulation_result"] = {
                    "query_key": query_key, "result": match,
                    "probe_kind": probe_kind,
                    "variant_label": f"{variant.severity} · {variant.operation}",
                    "probe_subject": probe_assignment.get("source_subject_id"),
                }
            saved = st.session_state.get("verify_socofing_simulation_result")
            if saved and saved.get("query_key") == query_key:
                match = saved["result"]
                st.write(
                    f"Probe: {saved['probe_kind']} · {saved['variant_label']} · "
                    f"assigned dataset subject {saved['probe_subject']}"
                )
                st.metric("SOCOFing match score", f"{match['score']:.4f}")
                st.caption(
                    f"Validation threshold: {match['threshold']:.4f} · "
                    f"Predicted identity: {match['predicted_identity']} · Result: {match['status']}"
                )
                st.info("The result is informational and cannot change the completed face/voice decision or its session.")
        except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
            st.error(f"Assigned SOCOFing simulation is unavailable: {exc}")




def render_linked_classroom_action_panel(panel: dict) -> None:
    """Show a read-only local action view; this never unlocks protected tabs."""
    action = panel["action"]
    person = panel["identity"]
    result = panel["result"]
    if action == "dashboard":
        st.markdown("### 📊 Dashboard — Classroom View")
        st.caption("Live result of the latest classroom test, not an authenticated dashboard or real login.")
        stages = result["verification"].get("stages", [])
        columns = st.columns(4)
        for column, name in zip(columns[:3], ("face", "voice", "fusion")):
            stage = next((row for row in stages if row.get("stage") == name), None)
            if stage is not None:
                column.metric(name.title(), f"{stage['claimed_score']:.1%}",
                              "PASS" if stage.get("accepted") else "FAIL")
            else:
                column.metric(name.title(), "N/A")
        command = result["command"]
        columns[3].metric("Command confidence", f"{command['confidence']:.1%}")
        st.write(f"**Identity:** `{person}` · **Role:** {panel['role']} · "
                 f"**Word:** {command.get('spoken_word', 'unknown')} · **Preview:** ALLOWED")
        st.info("Only an academic demonstration. No protected page or external system was unlocked.")
    elif action == "report":
        st.markdown("### 📋 Report — Candidate Model Results")
        st.caption(f"Results from staged candidate {panel['candidate']} (not an active security policy).")
        report = panel["metrics"]
        st.write(f"**Evaluation status:** {report.get('evaluation_status', 'Unavailable')}")
        if report.get("evaluation_status") != "PRELIMINARY_EVALUATION":
            st.warning("Small/insufficient held-out evaluation: these scores do not prove security accuracy.")
        rows = report.get("metrics", [])
        if rows:
            shown = ("mode", "algorithm", "accuracy", "precision", "recall", "f1", "far", "frr", "identity_accuracy")
            st.dataframe(pd.DataFrame([{key: row.get(key) for key in shown} for row in rows]),
                         hide_index=True, width="stretch")
        else:
            st.info("No evaluation table is saved for this staged model.")
        word = result["command"]
        st.write(f"**Last recognized word:** {word.get('spoken_word', 'unknown')} · "
                 f"**Confidence:** {word['confidence']:.1%} · **Role:** {panel['role']}")
        st.caption("Read-only demonstration; the existing RESULTS tab and reports are unchanged.")


def render_linked_classroom_preview() -> None:
    """Academic preview with harmless local presentation actions only."""
    st.divider()
    st.markdown("#### Linked Pipeline — Face + Voice → Command → Role")
    st.caption("One combined test with NEW recordings. Classroom actions: Dashboard "
               "shows the latest verification, Report shows saved candidate metrics, "
               "and Lock minimizes this browser window on Windows. "
               "NO login token, protected action, or actual authorization.")
    if dataset_source != "Team Custom Dataset":
        st.info("Choose Team Custom Dataset in the sidebar.")
        return
    candidates = team_candidate_dirs()
    word_model = load_demo_command_model()
    if not candidates or not word_model:
        st.info("First train a staged biometric candidate in ENROLL and a classroom command model here.")
        return
    candidate = st.selectbox("Staged biometric model (preview only)", candidates,
                             format_func=lambda path: path.name, key="linked_demo_candidate")
    if not candidate.resolve().is_relative_to(ARTIFACTS.resolve()):
        st.error("Invalid candidate folder")
        return
    biometric_bundle = load_models(candidate)
    metrics = load_metrics(candidate) or {}
    if metrics.get("evaluation_status") != "PRELIMINARY_EVALUATION":
        st.warning("This staged model does not have sufficient independent evaluation evidence. "
                   "The linked result is only an academic diagnostic, never authentication.")
    trained_commands = word_model.get("identities", {})
    people = list_users()
    eligible = [person for person in (biometric_bundle or {}).get("classes", [])
                if person in people and person in trained_commands]
    if not eligible:
        st.info("No person is in BOTH the staged biometric model and the trained command model.")
        return
    identity = st.selectbox("Claimed person", eligible,
                            format_func=lambda person: registered_identity_display(person, people[person]),
                            key="linked_demo_identity")
    c1, c2 = st.columns(2)
    with c1:
        face = st.camera_input("Fresh face for Hierarchical", key="linked_demo_face")
        voice = st.audio_input("Fresh natural voice for Hierarchical", sample_rate=16000,
                               key="linked_demo_voice")
    with c2:
        command = st.audio_input("Fresh isolated command: Dashboard / Report / Lock",
                                 sample_rate=16000, key="linked_demo_command")
        st.info("Say the word as a NEW recording, after the natural voice sample. "
                "Classroom actions never unlock protected content or Windows resources.")
    if st.button("Run Linked Pipeline Preview", type="primary", key="linked_demo_run",
                 disabled=not (face is not None and voice is not None and command is not None)):
        # A new attempt invalidates the previous read-only classroom view.
        st.session_state.pop("linked_demo_action_panel", None)
        try:
            result = preview_linked_classroom_pipeline(
                claimed_identity=identity, biometric_bundle=biometric_bundle,
                command_bundle=word_model,
                face_bytes=face.getvalue(), voice_bytes=voice.getvalue(),
                command_audio=command.getvalue(),
            )
            for stage in result["verification"].get("stages", []):
                st.write(f"**{stage['stage'].title()}**: predicted `{stage['predicted_identity']}` "
                         f"· score {stage['claimed_score']:.4f} / threshold {stage['threshold']:.4f} "
                         f"· {'PASS' if stage['accepted'] else 'FAIL'}")
            outcome = result["outcome"]
            if outcome == "BIOMETRIC_REJECTED":
                st.error("DENIED: Hierarchical face/voice verification failed. "
                         "The command was not evaluated.")
            else:
                word = result["command"]
                st.write(f"**Command:** {word.get('spoken_word') or 'UNKNOWN'} "
                         f"· confidence {word['confidence']:.1%} "
                         f"/ minimum {word['threshold']:.0%} · "
                         f"model {word['model']}")
                st.write(f"**Role:** {word['role']}")
                if outcome == "WOULD_ALLOW_SIMULATED":
                    action = classroom_action_for_preview(result, people)
                    if action == "minimize":
                        # Only this explicit button-click can touch a desktop window.
                        # No application/session/model/process is closed or modified.
                        minimize_result = minimize_classroom_browser()
                        if minimize_result["minimized"]:
                            st.success("LOCK → The project browser window was minimized. "
                                       "Streamlit keeps running in the background.")
                        else:
                            st.warning(f"LOCK → {minimize_result['message']}")
                        st.caption("This is Windows Minimize, not a Windows/session security lock. "
                                   "To request another command, record fresh verification inputs.")
                    elif action in ("dashboard", "report"):
                        st.success(f"CLASSROOM ACTION: {action.upper()} opened below. "
                                   "No protected action or login was performed.")
                        st.session_state["linked_demo_action_panel"] = {
                            "action": action, "identity": identity,
                            "role": people[identity].get("role", "Unknown"),
                            "result": result, "candidate": candidate.name,
                            "metrics": metrics if action == "report" else {},
                        }
                    else:
                        st.warning("No classroom action is available for this preview result.")
                elif outcome == "ROLE_DENIED":
                    st.error("DENIED: the registered role does not permit this command.")
                else:
                    st.warning("DENIED: the word was not confidently recognized.")
            st.caption("Preview only — no verified session token, speaker re-authentication "
                       "on the command clip, or protected command execution. "
                       "The separately protected pipeline still enforces all three.")
        except (ValueError, RuntimeError, OSError, PermissionError) as exc:
            st.error(f"Linked preview could not run: {exc}")
    # Re-render only the last read-only classroom view; NEVER re-execute OS actions.
    panel = st.session_state.get("linked_demo_action_panel")
    if panel and (panel.get("identity") != identity or panel.get("candidate") != candidate.name):
        st.session_state.pop("linked_demo_action_panel", None)
        panel = None
    if panel:
        render_linked_classroom_action_panel(panel)


with register:
    if SIMPLE_DEMO_MODE:
        render_simple_demo_enrollment(dataset_source, registered_identity_display)
    else:
        st.subheader("1. Create consent-based biometric identities")
        st.caption("Take multiple paired face/voice samples from the SAME person. 6–10 separate sessions/person recommended. Minimum: 4.")
        team_artifacts = latest_team_artifacts()
        team_revision = model_revision(team_artifacts)
        enrollment_pipeline = shared_verification_pipeline()
        admin_control_token = st.session_state.get("admin_recovery_token")
        admin_management_session = enrollment_pipeline.get_admin_session(
            admin_control_token, dataset_source="Team Custom Dataset",
            model_revision=team_revision,
        ) if admin_control_token else None
        if admin_management_session is None:
            admin_control_token = st.session_state.get("verified_session_token")
            admin_management_session = enrollment_pipeline.get_admin_session(
                admin_control_token, dataset_source="Team Custom Dataset",
                model_revision=team_revision,
            ) if admin_control_token else None
        left, right = st.columns([1, 1.6], gap="large")
        with left:
            with st.expander("Independent Admin recovery / management authentication", expanded=not bool(admin_management_session)):
                if admin_management_session and admin_management_session.get("mode") == "Admin Recovery":
                    st.success(
                        f"Management authenticated for {admin_management_session['person']} via one-time recovery. "
                        "This is not a biometric verification session and grants no Speech Commands access."
                    )
                    st.caption("Management token expires after 15 minutes and is stored separately from biometric sessions.")
                    if st.button("End Admin recovery session", key="end_admin_recovery_session"):
                        enrollment_pipeline.revoke(admin_control_token)
                        st.session_state.pop("admin_recovery_token", None)
                        st.rerun()
                elif admin_management_session:
                    st.success(f"Management authenticated by biometric Admin session · {admin_management_session['person']}.")
                else:
                    admin_ids = [identity for identity, profile in users.items()
                                 if profile.get("role") == "Admin"]
                    st.warning(
                        "If biometric Admin verification is unavailable, a trusted local operator must first "
                        "provision a one-time code from the Windows console. Recovery does not create a user session."
                    )
                    st.code(
                        ".venv\\Scripts\\python.exe tools\\provision_admin_recovery.py "
                        "--identity <registered-admin-id> --confirm-trusted-local-console\n"
                        "Add --replace-existing only for an authorized local reset.",
                        language="powershell",
                    )
                    if admin_ids:
                        with st.form("admin_recovery_login_form"):
                            recovery_identity = st.selectbox("Registered Admin identity", admin_ids,
                                                             key="admin_recovery_identity")
                            recovery_code = st.text_input("One-time recovery code", type="password")
                            recovery_login = st.form_submit_button("Authenticate Admin for management")
                        if recovery_login:
                            recovered_token = enrollment_pipeline.authenticate_admin_recovery(
                                recovery_identity, recovery_code,
                            )
                            if recovered_token:
                                st.session_state["admin_recovery_token"] = recovered_token
                                st.rerun()
                            else:
                                st.error("Recovery authentication failed. Check expiry and lockout; no access was granted.")
                    else:
                        st.error("No registered Admin exists; recovery cannot create or promote an identity.")
            with st.form("new_user_form"):
                who_id = st.text_input("User ID (English, lowercase)", placeholder="person_a_01")
                name = st.text_input("Display name", placeholder="Person_A")
                role = st.selectbox("Demo role", ROLES, index=ROLES.index("Guest"))
                agree = st.checkbox("This person gave informed consent to local biometric recording")
                if st.form_submit_button("Register new identity", type="primary"):
                    if not agree:
                        st.error("Consent is required.")
                    else:
                        try:
                            registered = enrollment_pipeline.register_identity(
                                admin_control_token,
                                who_id, name, role,
                                dataset_source="Team Custom Dataset",
                                model_revision=team_revision,
                                consent_confirmed=agree,
                            )
                            try:
                                assignment = enrollment_pipeline.assign_identity_fingerprint_simulation(
                                    admin_control_token,
                                    registered["identity"],
                                    dataset_source="Team Custom Dataset",
                                    model_revision=team_revision,
                                    explicit_confirmation=True,
                                )
                                st.session_state["identity_registration_notice"] = (
                                    f"Registered {registered['identity']} with verified Admin "
                                    f"authorization and assigned SOCOFing simulation subject "
                                    f"{assignment['source_subject_id']}. This is not the person's "
                                    "physical fingerprint."
                                )
                            except ValueError as exc:
                                st.session_state["identity_registration_notice"] = (
                                    f"Registered {registered['identity']} with verified Admin "
                                    "authorization. Academic fingerprint assignment is pending: "
                                    f"{exc}. No access was granted."
                                )
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))
            if admin_management_session is None:
                st.info("Registering a new person requires an authenticated Admin management session. Identity selection and role selection do not grant access.")
            registration_notice = st.session_state.pop("identity_registration_notice", None)
            if registration_notice:
                st.info(registration_notice)
            st.markdown("**Current identities**")
            if users:
                assignment_manifest = DATA / "fingerprint_simulation_assignments.json"
                try:
                    assignment_rows = json.loads(assignment_manifest.read_text(encoding="utf-8")).get("assignments", {})
                except (OSError, json.JSONDecodeError):
                    assignment_rows = {}
                render_current_identity_roster(
                    users, assignment_rows, session_counts, registered_identity_display,
                )
                unassigned_simulation_ids = [identity for identity in users if identity not in assignment_rows]
                if admin_management_session and unassigned_simulation_ids:
                    retry_identity = st.selectbox(
                        "Unassigned academic fingerprint simulation identity",
                        unassigned_simulation_ids, key="fingerprint_simulation_retry_identity",
                    )
                    if st.button("Assign next available SOCOFing subject",
                                 key="fingerprint_simulation_retry_button"):
                        try:
                            assignment = enrollment_pipeline.assign_identity_fingerprint_simulation(
                                admin_control_token, retry_identity,
                                dataset_source="Team Custom Dataset",
                                model_revision=team_revision, explicit_confirmation=True,
                            )
                            st.success(
                                f"Assigned simulation subject {assignment['source_subject_id']} to "
                                f"{retry_identity}; this is not a physical fingerprint match."
                            )
                            st.rerun()
                        except ValueError as exc:
                            st.error(f"Assignment was not saved: {exc}")
            else:
                st.caption("No identities enrolled yet.")
        with right:
            st.markdown("#### Record a synchronized session")
            st.caption(
                "Admin-supervised sample collection: choose a registered person, record face and voice, "
                "and save with consent. Prior biometric VERIFY is not required. "
                "New recordings never create authentication or command access."
            )
            selected = st.selectbox("Select person", list(users),
                                    format_func=lambda key: registered_identity_display(key, users[key])
                                    if key in users else key,
                                    disabled=not bool(users), key="enroll_person")
            image_source = st.radio("Face source", ("Camera", "Upload"), horizontal=True, key="enroll_face_source")
            if image_source == "Camera":
                face_input = st.camera_input("Capture ONE front-facing face", key="enroll_cam")
                face_upload = None
            else:
                face_input = None
                face_upload = st.file_uploader("Upload JPG/PNG face image", type=["jpg", "jpeg", "png"], key="enroll_face_up")
            voice_source = st.radio("Voice source", ("Microphone", "Upload WAV"), horizontal=True, key="enroll_voice_source")
            if voice_source == "Microphone":
                voice_input = st.audio_input("Record 2–5 seconds of normal speech", sample_rate=16000, key="enroll_audio")
                voice_upload = None
            else:
                voice_input = None
                voice_upload = st.file_uploader("Upload WAV file", type=["wav"], key="enroll_voice_up")
            st.caption(
                "Academic SOCOFing subjects are assigned persistently during identity "
                "registration. This capture form records face and voice only; it is not a "
                "physical fingerprint-scanner capture."
            )
            st.markdown("**Training destination and collection evidence**")
            enrollment_partition = st.selectbox(
                "Choose the partition before capturing this sample",
                ("train", "validation", "holdout"),
                key="admin_capture_training_partition",
                help="Holdout samples are reserved for independent evaluation; they never fit the model.",
            )
            owner_present = st.checkbox(
                "I confirm the registered person is present and I witnessed this recording",
                disabled=not bool(admin_management_session),
                key="paired_enrollment_owner_present",
            )
            consent = st.checkbox(
                "The person explicitly consents to using this face/voice pair for training and evaluation",
                key="session_consent",
            )
            capture_collector = st.text_input(
                "Your collector name or institutional ID",
                key="admin_capture_collector",
            )
            capture_consent_ref = st.text_input(
                "Consent evidence reference (not the person's ID number)",
                key="admin_capture_consent_reference",
            )
            capture_authorization_ref = st.text_input(
                "In-person identity check reference (not the ID number)",
                key="admin_capture_authorization_reference",
            )
            if not admin_management_session:
                st.info(
                    "Authenticate Admin management above to collect samples. "
                    "A successful Face/Voice VERIFY is NOT required."
                )
            if st.button(
                "Save paired recording for review (no prior VERIFY)", type="primary",
                disabled=not bool(users and admin_management_session),
                width="stretch", key="admin_capture_save",
            ):
                image_data = upload_bytes(face_input, face_upload)
                voice_data = upload_bytes(voice_input, voice_upload)
                if not consent:
                    st.error("Explicit consent is required before saving.")
                elif not owner_present:
                    st.error("Confirm that the registered person is present for the recording.")
                elif not image_data or not voice_data:
                    st.error("Both face and voice are required for every paired sample.")
                else:
                    try:
                        pending = enrollment_pipeline.collect_training_sample(
                            selected,
                            admin_token=admin_control_token,
                            model_revision=team_revision,
                            face_bytes=image_data,
                            voice_bytes=voice_data,
                            dataset_source="Team Custom Dataset",
                            partition=enrollment_partition,
                            consent_confirmed=consent,
                            consent_evidence_reference=capture_consent_ref,
                            owner_present_confirmed=owner_present,
                            identity_authorization_method="in_person_institution_id_checked",
                            identity_authorization_reference=capture_authorization_ref,
                            collector_id=capture_collector,
                        )
                        st.success(
                            f"Sample {pending['sample_id']} saved to {pending['partition']} "
                            f"quarantine for {pending['identity']}. No prior VERIFY was required."
                        )
                        st.info(
                            "The sample is PENDING_REVIEW, not yet usable for training or "
                            "authentication. Admin reviewers can inspect and approve it below. "
                            "Once enough approved samples exist for every registered person, "
                            "use TRAIN > Build staged candidate from approved samples."
                        )
                    except (ValueError, OSError) as exc:
                        st.error(f"Sample was not saved: {exc}")
            with st.expander("Collect evaluation-only sample (quarantined; does not enroll or authenticate)"):
                st.caption(
                    "Use this path only for fresh, consented evaluation data. The pair is saved outside "
                    "training sessions and remains pending human identity and quality review. It cannot "
                    "create a verified session, permissions, or command access."
                )
                evaluation_owner_present = st.checkbox(
                    "The sample owner is physically present and agrees to evaluation-only collection",
                    key="evaluation_sample_owner_present",
                )
                evaluation_consent = st.checkbox(
                    "The person explicitly consents to local face/voice storage for evaluation only",
                    key="evaluation_sample_consent",
                )
                evaluation_collector = st.text_input(
                    "Collector identity for provenance", key="evaluation_sample_collector",
                )
                if st.button(
                    "Save paired sample to evaluation quarantine",
                    disabled=not bool(users), width="stretch",
                    key="save_evaluation_quarantine_sample",
                ):
                    evaluation_face = upload_bytes(face_input, face_upload)
                    evaluation_voice = upload_bytes(voice_input, voice_upload)
                    try:
                        quarantined = enrollment_pipeline.collect_evaluation_sample(
                            selected,
                            face_bytes=evaluation_face,
                            voice_bytes=evaluation_voice,
                            dataset_source="Team Custom Dataset",
                            consent_confirmed=evaluation_consent,
                            owner_present_confirmed=evaluation_owner_present,
                            collector_id=evaluation_collector,
                        )
                        st.success(
                            f"Saved {quarantined['sample_id']} to evaluation quarantine for "
                            f"{quarantined['identity']}; status: {quarantined['status']}."
                        )
                        st.info(
                            "The sample remains excluded from training and activation until separately "
                            "reviewed. No authentication session or access was created."
                        )
                    except (ValueError, OSError) as e:
                        st.error(f"Evaluation sample was not saved: {e}")
            with st.expander("Collect a training / validation / holdout sample (quarantined)"):
                st.caption(
                    "This witnessed collection does not authenticate the person or save a normal ENROLL "
                    "session. A separate identity review and quality review must both approve the sample "
                    "before the candidate builder can read its media; selecting an ID is only a claim. "
                    "Holdout is reserved for final evaluation."
                )
                training_partition = st.selectbox(
                    "Assign a fixed partition before collection",
                    ("train", "validation", "holdout"), key="training_intake_partition",
                )
                training_owner_present = st.checkbox(
                    "The registered identity owner is present and consents to supervised collection",
                    key="training_intake_owner_present",
                )
                training_consent = st.checkbox(
                    "The person explicitly consents to use this face/voice pair for model training and evaluation",
                    key="training_intake_consent",
                )
                consent_reference = st.text_input(
                    "Signed consent form reference", key="training_intake_consent_reference",
                )
                authorization_methods = {
                    "Institution ID checked in person": "in_person_institution_id_checked",
                    "Documented institutional authorization": "documented_institution_authorization",
                }
                authorization_label = st.selectbox(
                    "Identity ownership / authorization check",
                    tuple(authorization_methods), key="training_intake_authorization_method",
                )
                authorization_reference = st.text_input(
                    "Authorization evidence reference (do not enter an ID number)",
                    key="training_intake_authorization_reference",
                )
                training_collector = st.text_input(
                    "Collector name or institutional ID", key="training_intake_collector",
                )
                if st.button(
                    "Save pair to training quarantine",
                    disabled=not bool(users), width="stretch",
                    key="save_training_intake_sample",
                ):
                    training_face = upload_bytes(face_input, face_upload)
                    training_voice = upload_bytes(voice_input, voice_upload)
                    try:
                        quarantined = enrollment_pipeline.collect_training_sample_unprivileged(
                            selected,
                            face_bytes=training_face,
                            voice_bytes=training_voice,
                            dataset_source="Team Custom Dataset",
                            partition=training_partition,
                            consent_confirmed=training_consent,
                            consent_evidence_reference=consent_reference,
                            owner_present_confirmed=training_owner_present,
                            identity_authorization_method=authorization_methods[authorization_label],
                            identity_authorization_reference=authorization_reference,
                            collector_id=training_collector,
                        )
                        st.success(
                            f"Saved sample {quarantined['sample_id']} in {quarantined['partition']} "
                            f"for {quarantined['identity']}; status: {quarantined['status']}."
                        )
                        st.info(
                            "The sample is still quarantined and is not eligible for training until "
                            "an authenticated Admin records independent identity and quality reviews. "
                            "Collection creates no session, token, "
                            "permission, or command access was created."
                        )
                    except (ValueError, OSError) as e:
                        st.error(f"Training sample was not saved: {e}")
            with st.expander("Admin-only review of training-quarantine samples"):
                st.caption(
                    "Collection is nonprivileged. Only a current biometric Admin or separately "
                    "authenticated recovery Admin can record immutable identity and quality decisions."
                )
                if not admin_management_session:
                    st.info("Authenticate an Admin above to review or approve quarantined samples.")
                else:
                    try:
                        intake_rows = enrollment_pipeline.list_training_intake_for_admin(
                            admin_control_token, dataset_source="Team Custom Dataset",
                            model_revision=team_revision,
                        )
                    except (ValueError, OSError) as exc:
                        intake_rows = []
                        st.error(f"Quarantine review list is unavailable: {exc}")
                    pending_intake = [row for row in intake_rows if row["review_status"] == "PENDING_REVIEW"]
                    if pending_intake:
                        sample_labels = {row["sample_id"]: (
                            f"{row['identity_id']} · {row['sample_id']} · {row['partition']} · "
                            f"collector {row['collector_id']} · {row['created_utc']}"
                        ) for row in pending_intake}
                        review_sample_id = st.selectbox(
                            "Pending training sample", list(sample_labels),
                            format_func=lambda value: sample_labels[value],
                            key="training_intake_review_sample_id",
                        )
                        current_intake = next(row for row in pending_intake
                                              if row["sample_id"] == review_sample_id)
                        st.json({key: current_intake.get(key) for key in (
                            "identity_id", "partition", "created_utc", "collector_id", "consent_scope",
                        )})
                        inspect_intake = st.checkbox(
                            "I have independently reviewed the consented face and voice sample",
                            key="training_intake_inspect_media",
                        )
                        if inspect_intake:
                            try:
                                media = enrollment_pipeline.preview_training_intake_for_admin(
                                    admin_control_token, review_sample_id,
                                    dataset_source="Team Custom Dataset", model_revision=team_revision,
                                )
                                st.image(media["face_bytes"], caption="Face sample under review")
                                st.audio(media["voice_bytes"], format="audio/wav")
                            except (ValueError, OSError) as exc:
                                st.error(f"Quarantined media could not be inspected: {exc}")
                        with st.form("training_intake_review_form"):
                            identity_decision = st.selectbox(
                                "Identity decision", ("APPROVED", "REJECTED"), key="training_identity_decision",
                            )
                            identity_reviewer = st.text_input(
                                "Independent identity reviewer name / institutional ID", key="training_identity_reviewer",
                            )
                            identity_evidence = st.text_input(
                                "Identity evidence reference", key="training_identity_evidence",
                            )
                            quality_decision = st.selectbox(
                                "Quality decision", ("APPROVED", "REJECTED"), key="training_quality_decision",
                            )
                            quality_reviewer = st.text_input(
                                "Independent quality reviewer name / institutional ID", key="training_quality_reviewer",
                            )
                            quality_notes = st.text_area(
                                "Observed quality and decision rationale", key="training_quality_notes",
                            )
                            save_review = st.form_submit_button("Record independent review decisions")
                        if save_review:
                            if not inspect_intake:
                                st.error("Inspect the actual sample before recording a review.")
                            else:
                                try:
                                    result = enrollment_pipeline.review_training_intake_sample(
                                        admin_control_token, review_sample_id,
                                        dataset_source="Team Custom Dataset", model_revision=team_revision,
                                        identity_decision=identity_decision, quality_decision=quality_decision,
                                        identity_reviewer_id=identity_reviewer,
                                        quality_reviewer_id=quality_reviewer,
                                        identity_evidence_reference=identity_evidence,
                                        quality_review_notes=quality_notes,
                                    )
                                    st.success(
                                        f"Review recorded for `{review_sample_id}`. Training eligible: "
                                        f"{result['training_eligible']}. No session or permissions were issued."
                                    )
                                    st.rerun()
                                except (ValueError, OSError) as exc:
                                    st.error(f"Review was not recorded: {exc}")
                    else:
                        st.info("No pending training-quarantine reviews.")
            with st.expander("Remote/offline registration and independent review"):
                st.caption(
                    "This local workflow does not expose IdentityGuard publicly. An Admin issues a "
                    "single-use offline package, transfers it privately, then imports and reviews its "
                    "response. New identities stay unregistered until both independent reviews pass. "
                    "The remote quarantine copy is retained for 30 days; approved training intake has "
                    "its separate institutional retention policy."
                )
                if not admin_management_session:
                    st.info("An authenticated Admin management session is required for every remote-registration action.")
                else:
                    with st.form("remote_registration_invite_form"):
                        remote_id = st.text_input("New user's identity ID", key="remote_registration_id")
                        remote_name = st.text_input("New user's display name", key="remote_registration_name")
                        remote_role = st.selectbox("Least-privilege starting role", ("Guest", "Staff"), key="remote_registration_role")
                        remote_partition = st.selectbox("Fixed data partition", ("train", "validation", "holdout"), key="remote_registration_partition")
                        issue_invite = st.form_submit_button("Issue private offline registration package")
                    if issue_invite:
                        try:
                            package, details = enrollment_pipeline.issue_remote_identity_invitation(
                                admin_control_token, remote_id, remote_name,
                                role=remote_role, partition=remote_partition,
                                dataset_source="Team Custom Dataset", model_revision=team_revision,
                            )
                            st.session_state["remote_registration_package"] = package
                            st.session_state["remote_registration_invite_details"] = details
                        except (ValueError, OSError) as exc:
                            st.error(f"Invitation was not issued: {exc}")
                    invite_details = st.session_state.get("remote_registration_invite_details")
                    invite_package = st.session_state.get("remote_registration_package")
                    if invite_details and invite_package:
                        st.success(
                            f"Invitation `{invite_details['invitation_id']}` for `{invite_details['identity_id']}` · "
                            f"partition `{invite_details['partition']}` · expires {invite_details['expires_at_utc']}. "
                            "Transfer this file privately."
                        )
                        st.download_button(
                            "Download private registration package", data=invite_package,
                            file_name=f"identityguard_invitation_{invite_details['identity_id']}.zip",
                            mime="application/zip", key="download_remote_registration_package",
                        )
                        if st.button("Revoke this invitation", key="revoke_remote_registration_invitation"):
                            try:
                                enrollment_pipeline.revoke_remote_identity_invitation(
                                    admin_control_token, invite_details["invitation_id"],
                                    dataset_source="Team Custom Dataset", model_revision=team_revision,
                                )
                                st.session_state.pop("remote_registration_package", None)
                                st.session_state.pop("remote_registration_invite_details", None)
                                st.success("Invitation revoked.")
                            except (ValueError, OSError) as exc:
                                st.error(f"Invitation could not be revoked: {exc}")

                    response_upload = st.file_uploader(
                        "Import the privately returned registration JSON", type=["json"],
                        key="remote_registration_response_upload",
                    )
                    if st.button("Quarantine remote response for review", disabled=response_upload is None,
                                 key="quarantine_remote_registration_response"):
                        try:
                            pending = enrollment_pipeline.quarantine_remote_identity_response(
                                admin_control_token, response_upload.getvalue(),
                                dataset_source="Team Custom Dataset", model_revision=team_revision,
                            )
                            st.session_state["remote_registration_last_submission_id"] = pending["submission_id"]
                            st.success(
                                f"Submission `{pending['submission_id']}` quarantined for `{pending['identity_id']}`. "
                                "It created no identity, session, permission, or command authorization."
                            )
                        except (ValueError, OSError) as exc:
                            st.error(f"Response was not quarantined: {exc}")

                    try:
                        remote_rows = enrollment_pipeline.list_remote_identity_submissions(
                            admin_control_token,
                            dataset_source="Team Custom Dataset", model_revision=team_revision,
                        )
                    except (ValueError, OSError) as exc:
                        remote_rows = []
                        st.error(f"Remote review metadata could not be loaded: {exc}")
                    pending_rows = [row for row in remote_rows
                                    if row.get("identity_review_status") == "PENDING_REVIEW"
                                    and row.get("quality_review_status") == "PENDING_HUMAN_REVIEW"]
                    if pending_rows:
                        st.markdown("**Pending remote submissions**")
                        labels = {row["submission_id"]: (
                            f"{row['identity_id']} · {row['submission_id']} · partition {row['partition']} · "
                            f"submitted {row['submitted_at_utc']}"
                        ) for row in pending_rows}
                        review_id = st.selectbox(
                            "Choose a pending submission", list(labels), format_func=lambda value: labels[value],
                            key="remote_registration_review_id",
                        )
                        selected_remote = next(row for row in pending_rows if row["submission_id"] == review_id)
                        st.json({key: selected_remote.get(key) for key in (
                            "identity_id", "display_name", "partition", "collector_id", "consent_scope",
                            "consent_timestamp_utc", "issued_by_admin", "submitted_at_utc",
                            "retention_until_utc", "face_sha256", "voice_sha256",
                        )})
                        inspect_media = st.checkbox(
                            "I am an authorized reviewer and will inspect these consented samples",
                            key="remote_registration_inspect_media",
                        )
                        if inspect_media:
                            from biometric.remote_registration import load_pending_remote_submission
                            try:
                                media_folder, _ = load_pending_remote_submission(review_id)
                                st.image((media_folder / "face.png").read_bytes(), caption="Quarantined face sample for review")
                                st.audio((media_folder / "voice.wav").read_bytes(), format="audio/wav")
                            except (ValueError, OSError) as exc:
                                st.error(f"Quarantined media could not be opened: {exc}")
                        with st.form("remote_registration_decision_form"):
                            identity_decision = st.selectbox("Identity decision", ("APPROVED", "REJECTED"), key="remote_identity_decision")
                            identity_reviewer = st.text_input("Identity reviewer name / institutional ID", key="remote_identity_reviewer")
                            identity_evidence = st.text_input("Independent identity evidence reference", key="remote_identity_evidence")
                            authorization_reference = st.text_input("Institutional authorization evidence reference", key="remote_identity_authorization_evidence")
                            quality_decision = st.selectbox("Quality decision", ("APPROVED", "REJECTED"), key="remote_quality_decision")
                            quality_reviewer = st.text_input("Quality reviewer name / institutional ID", key="remote_quality_reviewer")
                            quality_notes = st.text_area("Observed face and voice quality; explain any rejection", key="remote_quality_notes")
                            review_submitted = st.form_submit_button("Record independent decisions")
                        if review_submitted:
                            if not inspect_media:
                                st.error("Inspect the actual sample media before recording review decisions.")
                            else:
                                try:
                                    review_result = enrollment_pipeline.finalize_remote_identity_registration(
                                        admin_control_token, review_id,
                                        dataset_source="Team Custom Dataset", model_revision=team_revision,
                                        identity_decision=identity_decision, quality_decision=quality_decision,
                                        identity_reviewer_id=identity_reviewer,
                                        quality_reviewer_id=quality_reviewer,
                                        identity_evidence_reference=identity_evidence,
                                        quality_review_notes=quality_notes,
                                        identity_authorization_reference=authorization_reference,
                                    )
                                    if review_result["registered"]:
                                        st.success(
                                            f"Registered `{review_result['identity']}` as Guest/Staff and copied the pair "
                                            f"to training quarantine as `{review_result['training_sample_id']}`. It is not "
                                            "yet in any model; no authentication or command access was issued."
                                        )
                                    else:
                                        st.warning(f"Submission for `{review_result['identity']}` was rejected; no identity was registered.")
                                    st.rerun()
                                except (ValueError, OSError) as exc:
                                    st.error(f"Review was not finalized: {exc}")
                    if remote_rows:
                        st.caption("A human must inspect the samples and enter real reviewer/evidence details. Reviewer IDs are attestations; the app does not authenticate independent reviewers.")
                        purge_id = st.selectbox(
                            "Remote quarantine copy to delete after its 30-day retention date",
                            [row["submission_id"] for row in remote_rows],
                            format_func=lambda value: next(
                                f"{row['identity_id']} · {value} · retain until {row['retention_until_utc']}"
                                for row in remote_rows if row["submission_id"] == value
                            ), key="remote_registration_purge_id",
                        )
                        st.caption("This deletes only the remote quarantine copy. Approved training-intake copies follow the separate university retention policy.")
                        if st.button("Delete selected remote quarantine copy (only after retention expires)", key="purge_remote_registration_submission"):
                            try:
                                enrollment_pipeline.purge_expired_remote_identity_submission(
                                    admin_control_token, purge_id,
                                    dataset_source="Team Custom Dataset", model_revision=team_revision,
                                )
                                st.success("Expired remote quarantine bytes deleted; a hash-only tombstone was retained.")
                                st.rerun()
                            except (ValueError, OSError) as exc:
                                st.error(f"Remote sample was not deleted: {exc}")
        st.info("Team fingerprint images are optional. Each print must be attached to a face/voice-verified Team identity and the same declared finger label must be used for that person. At least four valid prints per identity are needed before training the optional fingerprint stage.")

with training:
    if SIMPLE_DEMO_MODE:
        st.subheader("02 · TRAIN — Traditional Machine Learning")
        render_demo_training_button("simple_demo_train_tab", dataset_source, registered_identity_display)
    else:
        st.subheader("2. Train and validate all biometric models")
        st.markdown("""
        <div class="pipeline"><span class="pipe">Image → HOG + LBP</span><span class="flow-arr">→</span>
        <span class="pipe">Face SVM / RF</span><span class="flow-arr">→</span>
        <span class="pipe">Audio → MFCC + ZCR + RMS</span><span class="flow-arr">→</span>
        <span class="pipe">Voice SVM / RF</span><span class="flow-arr">→</span>
        <span class="pipe">Early Fusion → SVM / RF</span><span class="flow-arr">→</span>
        <span class="pipe">Hierarchical AND</span></div>
        """, unsafe_allow_html=True)
        if dataset_source == "Team Custom Dataset" and users:
            st.write("Samples currently recorded per person:")
            st.dataframe(pd.DataFrame([{"Person": k, "Face/Voice sessions": session_counts().get(k, 0),
                                        "Fingerprint sessions": sum(1 for row in records
                                            if row["person"] == k and row.get("fingerprint")),
                                        "Ready?": "Yes" if session_counts().get(k, 0) >= 4 else "Need >= 4 paired sessions"}
                                       for k in users]), width="stretch", hide_index=True)
            st.caption("العدد الظاهر هنا هو عدد الجلسات المسجلة. فحص الجاهزية التالي بيختبر صلاحية استخراج ميزات الوجه والصوت، ويعرض كل هوية مسجلة حتى لو عددها صفر.")
            if st.button("Check every identity's training readiness", key="team_training_readiness_button"):
                with st.spinner("Checking paired samples and the human voice-quality audit; no model is being trained..."):
                    try:
                        snapshot = inspect_training_readiness()
                        snapshot.pop("_extracted_records", None)
                        snapshot.pop("_source_records", None)
                        st.session_state["team_training_readiness"] = snapshot
                    except (ValueError, OSError) as exc:
                        st.session_state.pop("team_training_readiness", None)
                        st.error(f"Readiness check failed safely: {exc}")
            readiness_report = st.session_state.get("team_training_readiness")
            if readiness_report:
                readiness_rows = [
                    {"Identity": identity,
                     "Registered sessions": values["registered_sessions"],
                     "Eligible after voice audit": values["eligible_sessions"],
                     "Valid face + voice": values["valid_sessions"],
                     "Excluded / invalid": values["excluded_sessions"],
                     "Training readiness": "READY" if values["ready"] else "INSUFFICIENT_ENROLLMENT"}
                    for identity, values in readiness_report["per_identity"].items()
                ]
                st.dataframe(pd.DataFrame(readiness_rows), width="stretch", hide_index=True)
                if readiness_report["ready"]:
                    st.success("Every registered identity meets the minimum paired-session readiness gate.")
                else:
                    st.error("Training is not ready: at least one registered identity has fewer than four valid paired sessions. No identity will be silently dropped.")
                st.caption("Training readiness فقط معناها إن كل الهويات عندها الحد الأدنى للتدريب. تفعيل المرشح يحتاج تقييم مستقل كافٍ، وثلاث جلسات اختبار على الأقل لكل هوية؛ الجاهزية للتدريب لا تعني الجاهزية للتفعيل.")
        if dataset_source == "Team Custom Dataset":
            st.caption("Stratified session split: roughly 50–60% train / 20–25% validation / 25% test. "
                       "SVM and Random Forest are trained in EACH modality. Thresholds are tuned only on validation.")
        else:
            st.info("RAVDESS identity labels are the four actors with paired videos. The 480 videos map to 240 actor/utterance groups (two video modalities per WAV). Splits keep each actor/utterance group together.")
        training_report = st.session_state.pop("identity_training_report", None)
        if dataset_source == "Team Custom Dataset":
            st.caption(
                "Legacy training uses eligible sessions already in the main session store. "
                "New Admin-supervised captures in ENROLL are quarantined and are NOT "
                "included here; approve them and use the staged-candidate builder below."
            )
            if st.button("Train legacy sessions (separate candidate)", key="train_all_button"):
                with st.spinner("Building a separate candidate from all eligible sessions and evaluating held-out trials..."):
                    try:
                        candidate_dir = new_team_candidate_dir()
                        _, report = train_all(artifact_dir=candidate_dir)
                        report["candidate_artifact_dir"] = str(candidate_dir)
                        report["candidate_status"] = "NOT ACTIVE"
                        st.session_state["identity_training_report"] = report
                        st.rerun()
                    except Exception as e:
                        st.error(f"Training could not complete: {e}")
        else:
            if st.button("Run RAVDESS import/training smoke test", key="ravdess_smoke_button"):
                with st.spinner("Checking filenames, extracting a small actor-balanced sample, and training smoke models..."):
                    try:
                        _, report = run_ravdess_experiment(
                            artifact_dir=new_ravdess_run_dir(smoke=True), groups_per_actor=10
                        )
                        st.session_state["identity_training_report"] = report
                        st.rerun()
                    except Exception as e:
                        st.error(f"RAVDESS smoke test could not complete: {e}")
            if st.button("Train full RAVDESS models", type="primary", key="ravdess_full_button"):
                with st.spinner("Reading all paired videos and WAV files; extracting features and evaluating holdout claims..."):
                    try:
                        _, report = run_ravdess_experiment(artifact_dir=new_ravdess_run_dir(),)
                        st.session_state["identity_training_report"] = report
                        st.rerun()
                    except Exception as e:
                        st.error(f"Full RAVDESS experiment could not complete: {e}")
        if training_report:
            st.info(
                f"Candidate saved · NOT ACTIVE · {training_report['number_identities']} identities · "
                f"{training_report['number_sessions']} sessions · Evaluation: "
                f"{training_report.get('evaluation_status', 'UNKNOWN')}"
            )
            st.caption(f"Candidate path: `{training_report['candidate_artifact_dir']}`. "
                       "The active model remains unchanged; review and explicit approval are required before activation.")
            if training_report.get("evaluation_status") == "INSUFFICIENT_EVALUATION":
                st.warning(training_report.get("evaluation_status_note", "Held-out evaluation data is insufficient."))
            st.dataframe(pd.DataFrame(training_report["metrics"]).drop(
                columns=["confusion_matrix", "identity_confusion_matrix"], errors="ignore"
            ),
                         width="stretch", hide_index=True)
            for metric in training_report["metrics"]:
                if metric.get("per_identity_metrics"):
                    st.markdown(f"Per-identity test results · {metric['mode']} / {metric['algorithm']}")
                    st.dataframe(pd.DataFrame(metric["per_identity_metrics"]),
                                 width="stretch", hide_index=True)
        if dataset_source == "Team Custom Dataset":
            with st.expander("Build a staged model from approved quarantine samples", expanded=True):
                st.caption(
                    "The reusable traditional-ML candidate builder uses only consented samples with "
                    "approved identity and quality reviews. It preserves fixed train/validation/holdout "
                    "partitions and never activates the candidate."
                )
                if not admin_management_session:
                    st.info("An authenticated Admin management session is required to prepare a candidate.")
                if st.button("Check approved samples for every registered user",
                             disabled=not bool(admin_management_session),
                             key="approved_intake_training_readiness"):
                    try:
                        from biometric.training_intake import load_approved_training_intake
                        from tools.train_authorized_candidate import summarize_candidate_readiness
                        approved = load_approved_training_intake()
                        st.session_state["approved_candidate_readiness"] = summarize_candidate_readiness(
                            approved, list_users(),
                        )
                    except (ValueError, OSError) as exc:
                        st.session_state.pop("approved_candidate_readiness", None)
                        st.error(f"Approved-sample readiness could not be checked: {exc}")
                approved_readiness = st.session_state.get("approved_candidate_readiness")
                if approved_readiness:
                    st.caption("Required approved face+voice pairs PER PERSON: 4 train, 3 validation, "
                               "3 holdout. All registered identities, including new users, are included.")
                    st.dataframe(pd.DataFrame(approved_readiness["rows"]),
                                 width="stretch", hide_index=True)
                    if approved_readiness["ready"]:
                        st.success("Approved partition counts are ready for a STAGED traditional-ML training run.")
                    else:
                        st.warning("Collect and independently approve the missing pairs shown above before training.")
                if st.button("Train Models — build staged candidate from approved samples",
                             disabled=not bool(admin_management_session),
                             key="build_approved_intake_candidate"):
                    try:
                        from tools.train_authorized_candidate import build_authorized_candidate
                        with st.spinner("Checking approved data and building a separate staged candidate…"):
                            built_dir, _holdout_manifest, built_report = build_authorized_candidate()
                        st.session_state["identity_training_report"] = {
                            **built_report, "candidate_artifact_dir": str(built_dir),
                        }
                        st.success(
                            f"Candidate `{built_dir.name}` built and remains STAGED / NOT ACTIVE. "
                            f"Evaluation status: {built_report.get('evaluation_status', 'UNKNOWN')}."
                        )
                        st.rerun()
                    except (ValueError, OSError, RuntimeError) as exc:
                        st.error(f"Candidate was not built: {exc}")
            candidate_dirs = team_candidate_dirs()
            if candidate_dirs:
                st.markdown("#### Review and explicitly approve a staged candidate")
                candidate_path = st.selectbox(
                    "Versioned Team candidate", candidate_dirs,
                    format_func=lambda path: path.name, key="team_candidate_review_path",
                )
                candidate_report = load_metrics(candidate_path) or {}
                candidate_bundle = load_models(candidate_path) or {}
                st.write(
                    f"Candidate identities: **{', '.join(candidate_bundle.get('classes', []))}** · "
                    f"Sessions: **{candidate_report.get('number_sessions', 'unknown')}** · "
                    f"Status: **{candidate_report.get('evaluation_status', 'UNKNOWN')}**"
                )
                st.dataframe(pd.DataFrame(candidate_report.get("metrics", [])).drop(
                    columns=["confusion_matrix", "identity_confusion_matrix"], errors="ignore"
                ), width="stretch", hide_index=True)
                for metric in candidate_report.get("metrics", []):
                    if metric.get("per_identity_metrics"):
                        st.markdown(f"Per-identity test results · {metric['mode']} / {metric['algorithm']}")
                        st.dataframe(pd.DataFrame(metric["per_identity_metrics"]),
                                     width="stretch", hide_index=True)
                if candidate_report.get("evaluation_status") == "INSUFFICIENT_EVALUATION":
                    st.warning(candidate_report.get(
                        "evaluation_status_note",
                        "Held-out data is insufficient. This candidate cannot be activated.",
                    ))
                evaluation_reports = sorted(
                    (ARTIFACTS / "evaluations" / candidate_path.name).rglob("*.json"),
                    key=lambda path: path.name,
                )
                selected_evaluation_report = None
                evidence_ready = False
                if evaluation_reports:
                    selected_evaluation_report = st.selectbox(
                        "Separately generated reviewed holdout report",
                        evaluation_reports,
                        format_func=lambda path: path.name,
                        key=f"team_candidate_evaluation_report_{candidate_path.name}",
                    )
                    try:
                        validate_team_candidate_activation_evidence(
                            candidate_path, evaluation_report_path=selected_evaluation_report,
                        )
                        evidence_ready = True
                        st.success("Holdout report, candidate hashes, and source reviews passed the activation evidence gate.")
                    except (ValueError, OSError) as exc:
                        st.warning(f"Activation evidence gate is still blocked: {exc}")
                active_candidate = candidate_path.resolve() == latest_team_artifacts().resolve()
                approval_token = st.session_state.get("admin_recovery_token") or st.session_state.get("verified_session_token")
                approval_session = shared_verification_pipeline().get_admin_session(
                    approval_token,
                    dataset_source="Team Custom Dataset",
                    model_revision=model_revision(latest_team_artifacts()),
                )
                approval_is_admin = bool(approval_session)
                candidate_ready = evidence_ready and not active_candidate
                if not approval_is_admin:
                    st.info("Candidate activation requires an authenticated Admin management session and explicit approval.")
                approval = st.checkbox(
                    "I reviewed the candidate metrics and explicitly approve activating this version.",
                    disabled=not (approval_is_admin and candidate_ready),
                    key=f"approve_team_candidate_{candidate_path.name}",
                )
                if st.button(
                    "Activate reviewed candidate",
                    disabled=not (approval_is_admin and candidate_ready and approval),
                    key="activate_team_candidate_button",
                ):
                    try:
                        activate_team_candidate(
                            candidate_path, explicit_approval=approval,
                            evaluation_report_path=selected_evaluation_report,
                            authorization_pipeline=shared_verification_pipeline(),
                            admin_token=approval_token,
                            admin_model_revision=model_revision(latest_team_artifacts()),
                        )
                        shared_verification_pipeline().revoke(approval_token)
                        if approval_token == st.session_state.get("admin_recovery_token"):
                            st.session_state.pop("admin_recovery_token", None)
                        else:
                            st.session_state.pop("verified_session_token", None)
                        st.success("Candidate activated by explicit Admin approval. Existing model files were preserved.")
                        st.rerun()
                    except (ValueError, PermissionError, OSError) as exc:
                        st.error(f"Candidate was not activated: {exc}")
        if metrics:
            st.info(f"Last training: {metrics['trained_at_utc']} · "
                    f"Selected models: {metrics['models']}")
            if dataset_source == "Team Custom Dataset" and len(records) != metrics["number_sessions"]:
                st.warning("Session count changed since training; retrain to include new samples.")
        st.markdown("**Technical fairness:** the test recordings and photos are never used to fit the models or select thresholds.")

with verify_tab:
    if SIMPLE_DEMO_MODE:
        render_simple_demo_verify(dataset_source, render_assigned_socofing_simulation)
    else:
        st.subheader("3. Verify a CLAIMED identity")
        st.caption("The system checks a claimed ID against its face/voice/fusion probability, not merely predicts a name.")
        if not model_ready:
            st.warning("Train your biometric models first (tab 02).")
        else:
            try:
                bundle = load_models(source_artifacts)
                claimed = st.selectbox("Claimed identity", bundle["classes"], key="verify_claim")
                if dataset_source == "Team Custom Dataset":
                    render_assigned_socofing_simulation(claimed, users)
                workflow = st.radio(
                    "Verification workflow", ["Academic methods", "Flexible factors"],
                    horizontal=True, key="verify_workflow",
                )
                selected_factors = ()
                check_fingerprint = False
                if workflow == "Flexible factors":
                    st.caption("Select any combination. Every selected factor must pass. This check never creates a command session.")
                    face_selected = st.checkbox("Face", key="flex_factor_face")
                    voice_selected = st.checkbox("Voice", key="flex_factor_voice")
                    check_fingerprint = st.checkbox("Fingerprint", key="flex_factor_fingerprint")
                    selected_factors = tuple(
                        name for name, enabled in (
                            ("face", face_selected), ("voice", voice_selected),
                            ("fingerprint", check_fingerprint),
                        ) if enabled
                    )
                    if check_fingerprint and not bundle.get("has_fingerprints", False):
                        st.info("Fingerprint: NOT ENROLLED for this dataset identity. Selecting it will reject the full check.")
                    if not selected_factors:
                        st.warning("Select at least one factor to run flexible verification.")
                    mode = "Flexible Factors"
                    need_face, need_voice = face_selected, voice_selected
                else:
                    mode = st.selectbox(
                        "Verification mode",
                        ["Hierarchical", "Face Only", "Voice Only", "Early Fusion"],
                        key="verify_mode",
                    )
                    need_face = mode in ("Hierarchical", "Face Only", "Early Fusion")
                    need_voice = mode in ("Hierarchical", "Voice Only", "Early Fusion")
                    if mode == "Hierarchical":
                        check_fingerprint = st.checkbox(
                            "Also require fingerprint (bonus)",
                            disabled=not bundle.get("has_fingerprints", False),
                            key="verify_need_print",
                        )
                        if not bundle.get("has_fingerprints", False):
                            st.warning("Fingerprint: NOT ENROLLED — Team identities have no identity-linked fingerprint model. The selected fingerprint factor will reject verification.")
                col_face, col_voice = st.columns(2, gap="large")
                face_bytes = voice_bytes = print_bytes = None
                with col_face:
                    if need_face:
                        f_source = st.radio("Face input", ["Live camera", "Image file"], key="vfs", horizontal=True)
                        f_obj = (st.camera_input("Face capture", key="vcam") if f_source == "Live camera"
                                 else st.file_uploader("Face image", type=["png", "jpg", "jpeg"], key="vface"))
                        face_bytes = f_obj.getvalue() if f_obj else None
                with col_voice:
                    if need_voice:
                        v_source = st.radio("Voice input", ["Live microphone", "WAV file"], key="vvs", horizontal=True)
                        v_obj = (st.audio_input("Speak naturally", sample_rate=16000, key="vmic")
                                 if v_source == "Live microphone" else
                                 st.file_uploader("WAV recording", type=["wav"], key="vaudio"))
                        voice_bytes = v_obj.getvalue() if v_obj else None
                if check_fingerprint:
                    fp_obj = st.file_uploader("Fingerprint image", type=["png", "jpg", "jpeg"], key="vprint")
                    print_bytes = fp_obj.getvalue() if fp_obj else None
                if st.button("🔎 RUN VERIFICATION", type="primary", width="stretch",
                             key="verify_button",
                             disabled=(workflow == "Flexible factors" and not selected_factors)):
                    pipeline = shared_verification_pipeline()
                    old_token = st.session_state.pop("verified_session_token", None)
                    pipeline.revoke(old_token)
                    st.session_state.pop("verified_auth", None)
                    st.session_state.pop("verify_socofing_simulation_result", None)
                    try:
                        if workflow == "Flexible factors":
                            result = pipeline.verify_factors(
                                bundle, claimed, selected_factors=selected_factors,
                                dataset_source=dataset_source,
                                model_revision=model_revision(source_artifacts),
                                face_bytes=face_bytes, voice_bytes=voice_bytes,
                                fingerprint_bytes=print_bytes,
                                invalidate_token=old_token,
                            )
                        else:
                            result = pipeline.verify_identity(
                                bundle, claimed, dataset_source=dataset_source,
                                model_revision=model_revision(source_artifacts), mode=mode,
                                face_bytes=face_bytes, voice_bytes=voice_bytes,
                                fingerprint_bytes=print_bytes,
                                require_fingerprint=check_fingerprint,
                            )
                        verdict = result["verdict"]
                        if workflow == "Flexible factors":
                            st.write(f"Claimed identity: **{claimed}**")
                            if verdict["accepted"]:
                                st.success("ACCEPTED — every selected factor verified the claimed identity.")
                            else:
                                st.error(f"REJECTED — {verdict['status']}: {verdict['rejection_reason']}")
                            st.dataframe(
                                pd.DataFrame(verdict["factors"])[[
                                    "factor", "claimed_identity", "predicted_identity",
                                    "verification_score", "threshold", "accepted",
                                    "status", "rejection_reason",
                                ]],
                                width="stretch", hide_index=True,
                            )
                            st.info("Flexible verification does not create an authenticated session and cannot authorize protected commands.")
                        elif verdict["verified"]:
                            st.session_state["verified_session_token"] = result["token"]
                            if dataset_source == "Team Custom Dataset":
                                st.success(f"VERIFIED — claim accepted for {users.get(claimed, {}).get('name', claimed)}.")
                                if mode == "Hierarchical":
                                    st.info("A short-lived command session is active for up to 120 seconds. Protected commands still require speaker matching and role permission.")
                                else:
                                    st.info("This verification mode does not unlock commands; command access requires Hierarchical verification.")
                            else:
                                st.success(f"VERIFIED for the RAVDESS evaluation claim: {claimed}. This is not a Team authorization session.")
                        elif workflow != "Flexible factors":
                            pipeline.revoke(result.get("token"))
                            failure_status = verdict.get("status") or "NOT VERIFIED"
                            failure_reason = verdict.get("rejection_reason") or failure_status
                            st.error(
                                f"{failure_status} — rejected at the "
                                f"{(verdict.get('rejected_at') or 'verification').upper()} stage. "
                                f"Reason: {failure_reason}."
                            )
                        if workflow != "Flexible factors":
                            stage_acceptance = {item["stage"]: item["accepted"]
                                                for item in verdict.get("stages", [])}
                            st.write(f"Claimed identity: **{claimed}**")
                            st.write(f"Verified identity: **{claimed if verdict['verified'] else 'REJECTED'}**")
                            st.write("Face: **{}** · Voice: **{}** · Fingerprint: **{}**".format(
                                "VERIFIED" if stage_acceptance.get("face") else
                                ("REJECTED" if "face" in stage_acceptance else "NOT REQUIRED"),
                                "VERIFIED" if stage_acceptance.get("voice") else
                                ("REJECTED" if "voice" in stage_acceptance else "NOT REQUIRED"),
                                result["fingerprint_status"],
                            ))
                            st.dataframe(pd.DataFrame(verdict["stages"]), width="stretch", hide_index=True)
                            st.caption("Scores from small-dataset models are NOT calibrated security assurances.")
                    except Exception as e:
                        st.error(
                            f"{getattr(e, 'status', 'NOT VERIFIED')} — "
                            f"verification could not complete: {e}"
                        )
                        st.write(f"Claimed identity: **{claimed}** · Verified identity: **NOT VERIFIED**")
                        st.write("Face: **NOT VERIFIED** · Voice: **NOT VERIFIED** · Fingerprint: **{}**".format(
                            "NOT VERIFIED" if check_fingerprint else "NOT REQUIRED"
                        ))
                if dataset_source == "Team Custom Dataset" and workflow == "Academic methods":
                    with st.expander("Optional Before Correction / After Correction diagnostic"):
                        st.caption(
                            "Compares the current production model with a staged corrected candidate "
                            "using the same face image and voice recording above. This diagnostic is "
                            "ephemeral and does not authenticate or authorize commands."
                        )
                        active_team_dir = latest_team_artifacts()
                        active_team_bundle = load_models(active_team_dir) or {}
                        active_classes = set(active_team_bundle.get("classes", []))
                        corrected_candidates = []
                        for candidate_dir in team_candidate_dirs():
                            candidate_metrics = load_metrics(candidate_dir) or {}
                            candidate_bundle = load_models(candidate_dir) or {}
                            if is_dynamic_candidate_comparable(
                                candidate_metrics, candidate_bundle, active_team_bundle,
                                minimum_identities=max(1, len(active_classes)),
                            ):
                                corrected_candidates.append(candidate_dir)

                        candidate_bundle = {}
                        candidate_metrics = {}
                        if corrected_candidates:
                            candidate_dir = st.selectbox(
                                "Staged corrected candidate (remains inactive)",
                                corrected_candidates,
                                format_func=lambda path: path.name,
                                key="verify_correction_candidate",
                            )
                            candidate_metrics = load_metrics(candidate_dir) or {}
                            candidate_bundle = load_models(candidate_dir) or {}
                            st.write(
                                f"Before correction: `{active_team_dir.name}` · "
                                f"After correction: `{candidate_dir.name}` · "
                                f"Candidate status: **{candidate_metrics.get('evaluation_status', 'UNKNOWN')}**"
                            )
                            if candidate_metrics.get("evaluation_status") == "INSUFFICIENT_EVALUATION":
                                st.warning(
                                    "The candidate evaluation remains INSUFFICIENT_EVALUATION. "
                                    "This diagnostic is exploratory and does not satisfy the activation gate."
                                )
                        else:
                            st.warning(
                                "No staged corrected candidate compatible with all active Team identities was found."
                            )

                        diagnostic_consent = st.checkbox(
                            "The recorded person consents to temporary local face/voice comparison.",
                            key="verify_correction_consent",
                        )
                        has_existing_token = bool(st.session_state.get("verified_session_token"))
                        if has_existing_token:
                            st.warning(
                                "This browser session already has a verification token. Use a fresh "
                                "browser session before running this diagnostic."
                            )
                        compare_disabled = bool(
                            not corrected_candidates or not active_team_bundle or not candidate_bundle
                            or not diagnostic_consent or not face_bytes or not voice_bytes
                            or has_existing_token
                        )
                        if st.button(
                            "Compare Before Correction / After Correction",
                            disabled=compare_disabled,
                            key="verify_correction_compare_button",
                        ):
                            try:
                                comparison = compare_live_inputs(
                                    active_team_bundle, candidate_bundle, claimed,
                                    face_bytes, voice_bytes, consent_confirmed=diagnostic_consent,
                                )
                                if not isinstance(comparison, dict) or not comparison.get("models"):
                                    raise ValueError("The comparison returned no model results.")
                                st.session_state["verify_correction_comparison"] = {
                                    "candidate_path": str(candidate_dir.resolve()),
                                    "candidate_name": candidate_dir.name,
                                    "claimed_identity": claimed,
                                    "result": comparison,
                                }
                            except Exception as exc:
                                st.session_state.pop("verify_correction_comparison", None)
                                st.error(
                                    "Comparison failed. Confirm the consent checkbox and provide a "
                                    "fresh, readable face image and WAV recording, then try again. "
                                    f"Details: {exc}"
                                )

                        saved_comparison = st.session_state.get("verify_correction_comparison")
                        selected_candidate_path = (
                            str(candidate_dir.resolve()) if corrected_candidates else None
                        )
                        if saved_comparison and (
                            saved_comparison.get("candidate_path") != selected_candidate_path
                            or saved_comparison.get("claimed_identity") != claimed
                        ):
                            st.session_state.pop("verify_correction_comparison", None)
                            saved_comparison = None

                        if saved_comparison:
                            comparison = saved_comparison["result"]
                            st.caption(
                                f"Last comparison for `{saved_comparison['claimed_identity']}` · "
                                f"candidate `{saved_comparison['candidate_name']}` remains staged. "
                                "The comparison snapshot contains scores only; it does not copy the "
                                "captured bytes or create a session, permission, or report. "
                                "Run it again after changing either capture."
                            )
                            for model_key, label in (
                                ("production", "Before Correction — current production model"),
                                ("corrected_candidate", "After Correction — staged corrected candidate"),
                            ):
                                st.markdown(f"#### {label}")
                                rows = []
                                for mode_name, mode_result in comparison["models"].get(
                                    model_key, {}
                                ).get("modes", {}).items():
                                    stage_rows = mode_result.get("stages") or [{}]
                                    for stage in stage_rows:
                                        rows.append({
                                            "Mode": mode_name,
                                            "Outcome": "ACCEPTED" if mode_result.get("verified") else "REJECTED",
                                            "Stage": stage.get("stage"),
                                            "Execution": stage.get("execution_status"),
                                            "Claimed identity": stage.get("claimed_identity", claimed),
                                            "Predicted identity": stage.get("predicted_identity"),
                                            "Score": stage.get("score"),
                                            "Threshold": stage.get("threshold"),
                                            "Accepted": stage.get("accepted"),
                                            "Status": stage.get("status") or mode_result.get("status"),
                                            "Reason": stage.get("rejection_reason")
                                            or mode_result.get("rejection_reason"),
                                        })
                                if rows:
                                    st.dataframe(pd.DataFrame(rows), width="stretch",
                                                 hide_index=True)
                                else:
                                    st.error(
                                        f"No {label.split(' — ')[0].lower()} results were returned. "
                                        "Run the comparison again; if this repeats, review the model artifacts."
                                    )
            except Exception as e:
                st.error(f"Cannot load trained models: {e}")

with fingerprint_tab:
    st.subheader("7. Bonus 4 — Fingerprint verification")
    fp_mode = st.radio(
        "Fingerprint source", ["SOCOFing demonstration", "Enrolled Team identity"],
        horizontal=True, key="fingerprint_source_mode",
    )
    if fp_mode == "Enrolled Team identity":
        st.markdown("#### Verify a claimed Team identity")
        team_artifacts = latest_team_artifacts()
        team_fingerprint_bundle = load_models(team_artifacts)
        team_fp_sessions = [row for row in records if row.get("fingerprint")]
        st.caption(f"Real Team fingerprint sessions saved: {len(team_fp_sessions)} / {len(records)}")
        if not team_fingerprint_bundle or not team_fingerprint_bundle.get("has_fingerprints", False):
            st.warning("Fingerprint model: NOT ENROLLED. No identity-linked Team fingerprint branch is available.")
        st.info("Enrollment uses a real fingerprint image from the same Team person. In tab 01, add it to paired sessions and keep using that same finger. Four valid print sessions per Team identity are needed; older sessions without prints remain untouched and are excluded from fingerprint-branch fitting.")
        if users:
            team_claim = st.selectbox("Claimed Team identity", list(team_fingerprint_bundle["classes"]
                                      if team_fingerprint_bundle else users),
                                      key="team_fingerprint_claim")
            team_print = st.file_uploader("Upload the claimed person's fingerprint image",
                                          type=["bmp", "png", "jpg", "jpeg"],
                                          key="team_fingerprint_upload")
            if st.button("Verify Team fingerprint", type="primary",
                         disabled=team_print is None, key="team_fingerprint_verify_button"):
                try:
                    result = verify_fingerprint_claim(
                        team_fingerprint_bundle, team_claim, team_print.getvalue()
                    )
                    first_stage = result["stages"][0]
                    st.metric("Fingerprint match score", f"{first_stage['score']:.1%}",
                              help="Classifier score for the claimed Team identity.")
                    st.caption(f"Model threshold: {first_stage['threshold']:.4f}")
                    if result["verified"]:
                        st.success(f"ACCEPTED — top prediction matched {team_claim} and passed threshold.")
                    else:
                        st.error(
                            f"{result['status']} — predicted {first_stage['predicted_identity']}; "
                            f"claimed {team_claim}. Reason: {result['rejection_reason']}."
                        )
                except Exception as exc:
                    st.error(f"Fingerprint verification could not complete: {exc}")
            st.caption("The same fingerprint model can be required as the final stage in tab 03 · VERIFY → Hierarchical, when the model is ready.")
        else:
            st.info("Create a consented Team identity before enrolling its fingerprint.")
    else:
        st.markdown("#### SOCOFing demonstration — separate from Team and RAVDESS")
        try:
            if st.button("Rescan SOCOFing folders", key="socofing_rescan_button"):
                cached_socofing_index.clear()
            soco_index = cached_socofing_index()
        except Exception as exc:
            st.error(f"SOCOFing index is not ready: {exc}")
            soco_index = None
        if soco_index:
            stat_cols = st.columns(4)
            stat_cols[0].metric("Real originals", soco_index.summary["real_images"])
            stat_cols[1].metric("Altered variations", soco_index.summary["altered_images"])
            stat_cols[2].metric("Subjects", soco_index.summary["subjects"])
            stat_cols[3].metric("Fingerprint identities", soco_index.summary["fingerprint_identities"])
            st.caption(f"Altered difficulty counts: {soco_index.summary['difficulty_counts']} · all {soco_index.summary['unmatched_altered']} unmatched variations.")
            st.warning("Easy/Medium/Hard Altered files are synthetic variations of their Real source fingerprints, not independent captures or scanner sessions. The model is only a SOCOFing demonstration and never assigns these labels to Team or RAVDESS people.")

            full_run = latest_socofing_artifacts()
            full_bundle = load_socofing_bundle(full_run)
            full_report = load_socofing_metrics(full_run)
            if full_bundle and full_report:
                st.success(f"Full SOCOFing model loaded · {full_report['subject_count']} subjects · subject-disjoint splits.")
                metric_rows = []
                matrix_cols = st.columns(2)
                for column, algorithm in zip(matrix_cols, ("SVM", "Random Forest")):
                    result = full_report["metrics"][algorithm]
                    metric_rows.append({"Model": algorithm, **{key: result[key] for key in
                                       ("accuracy", "precision", "recall", "f1", "far", "frr", "tar", "tnr")}})
                    with column:
                        st.markdown(f"**{algorithm} confusion matrix**")
                        matrix = pd.DataFrame(result["confusion_matrix"],
                                              columns=["Predicted impostor", "Predicted genuine"],
                                              index=["Actual impostor", "Actual genuine"])
                        st.dataframe(matrix, width="stretch")
                st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
                st.caption(f"Pair counts — train {full_report['pair_counts']['train']:,}, validation {full_report['pair_counts']['validation']:,}, test {full_report['pair_counts']['test']:,}. Thresholds come from validation pairs only.")
                with st.expander("Verify a fingerprint claim against the SOCOFing original template"):
                    identity_keys = list(soco_index.identities)
                    format_identity = lambda key: (
                        f"Subject {soco_index.identities[key].subject_id} · "
                        f"{soco_index.identities[key].gender} · "
                        f"{soco_index.identities[key].hand} {soco_index.identities[key].finger}"
                    )
                    claim_key = st.selectbox("Claimed SOCOFing fingerprint identity",
                                             identity_keys, format_func=format_identity,
                                             key="socofing_claim_identity")
                    algorithm = st.selectbox("Comparison model", ["SVM", "Random Forest"],
                                             key="socofing_compare_model")
                    sample_source = st.radio("Verification image source",
                                             ["Upload image", "Select Altered dataset example"],
                                             horizontal=True, key="socofing_sample_source")
                    query_bytes = None
                    sample_description = "uploaded fingerprint"
                    if sample_source == "Upload image":
                        uploaded_print = st.file_uploader(
                            "Fingerprint to verify", type=["bmp", "png", "jpg", "jpeg"],
                            key="socofing_query_upload",
                        )
                        if uploaded_print:
                            query_bytes = uploaded_print.getvalue()
                    else:
                        sample_key = st.selectbox("Altered sample identity (can differ from claim)",
                                                  identity_keys, format_func=format_identity,
                                                  index=identity_keys.index(claim_key),
                                                  key="socofing_sample_identity")
                        variants = list(soco_index.identities[sample_key].altered)
                        variant = st.selectbox(
                            "Alteration and difficulty", variants,
                            format_func=lambda item: f"{item.severity} · {item.operation}",
                            key="socofing_sample_variant",
                        )
                        query_bytes = variant.path.read_bytes()
                        sample_description = f"SOCOFing {variant.severity} · {variant.operation} synthetic variation"
                    st.caption(f"Template enrolled for this demo claim: {soco_index.identities[claim_key].real.path.name}")
                    if st.button("Verify SOCOFing fingerprint claim", type="primary",
                                 disabled=query_bytes is None, key="socofing_verify_button"):
                        try:
                            verdict = verify_socofing_upload(
                                full_bundle, soco_index, claim_key, query_bytes,
                                algorithm=algorithm,
                            )
                            score_col, threshold_col = st.columns(2)
                            score_col.metric("Matching score", f"{verdict['score']:.2f}%")
                            threshold_col.metric("Validation threshold", f"{verdict['threshold']:.2f}%")
                            st.caption(f"Compared using {algorithm} · {sample_description}.")
                            if verdict["accepted"]:
                                st.success(f"ACCEPTED — sample matches claimed SOCOFing fingerprint {format_identity(claim_key)}.")
                            else:
                                st.error(f"REJECTED — sample did not match claimed SOCOFing fingerprint {format_identity(claim_key)}.")
                        except Exception as exc:
                            st.error(f"SOCOFing verification could not complete: {exc}")
            else:
                st.warning("The full SOCOFing model is not trained yet. The tab 02 buttons below run a small smoke test and a separate full training version.")

        smoke_col, full_col = st.columns(2)
        with smoke_col:
            if st.button("Run SOCOFing smoke test · 12 subjects", key="socofing_smoke_button"):
                with st.spinner("Extracting local SOCOFing features and evaluating a small subject-disjoint split…"):
                    try:
                        _, report = run_socofing_experiment(max_subjects=12, smoke=True)
                        st.success(f"Smoke run saved · {report['pair_counts']['test']:,} test pairs · see artifacts/fingerprint/smoke_runs.")
                    except Exception as exc:
                        st.error(f"SOCOFing smoke test could not complete: {exc}")
        with full_col:
            if st.button("Train full SOCOFing model", type="primary", key="socofing_full_button"):
                with st.spinner("Processing all SOCOFing Real/Altered files; this can take several minutes…"):
                    try:
                        _, report = run_socofing_experiment()
                        st.success(f"Full run saved · {report['subject_count']} subjects · {report['pair_counts']['test']:,} test pairs.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"SOCOFing training could not complete: {exc}")

with commands_tab:
    st.markdown("#### Three-modality academic verification and command demo")

    # This academic page loads only artifacts from the separate academic_demo
    # directory. It never selects the historical active model or Team candidates.
    academic_team_model = latest_academic_demo_artifacts()
    academic_command_artifacts = latest_academic_command_artifacts()
    academic_command_report = {}
    if academic_command_artifacts is not None:
        try:
            academic_command_report = json.loads(
                (academic_command_artifacts / "academic_command_metrics.json").read_text(
                    encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            academic_command_report = {}
    academic_command_ready = bool(
        academic_command_artifacts is not None
        and academic_command_report.get("academic_demo_only") is True
        and set(academic_command_report.get("identity_scope", []))
        == set(OFFICIAL_TEAM_IDENTITIES)
    )

    academic_assignment_path = DATA / "fingerprint_simulation_assignments.json"
    academic_fingerprint_context = None
    try:
        assignment_manifest = json.loads(
            academic_assignment_path.read_text(encoding="utf-8")
        )
        assignments = assignment_manifest.get("assignments", {})
        required_subjects = {"person_a_01": "3", "person_b_04": "25", "person_c_03": "12"}
        assignments_match = all(
            isinstance(assignments.get(identity), dict)
            and assignments[identity].get("label") == SIMULATION_LABEL
            and str(assignments[identity].get("source_subject_id")) == subject
            and assignments[identity].get("identityguard_identity_id") == identity
            for identity, subject in required_subjects.items()
        )
        calibration_path = ARTIFACTS / "academic_demo" / "fingerprint_calibration_v2.json"
        matcher_run = latest_socofing_artifacts()
        fingerprint_calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        assignment_digest = sha256(academic_assignment_path.read_bytes()).hexdigest()
        calibration_valid = (
            fingerprint_calibration.get("academic_format") == "identityguard-academic-socofing-calibration-v1"
            and fingerprint_calibration.get("academic_demo_only") is True
            and fingerprint_calibration.get("assignment_label") == SIMULATION_LABEL
            and fingerprint_calibration.get("hypothetical_identity_mapping") is True
            and fingerprint_calibration.get("assignment_manifest_sha256") == assignment_digest
            and fingerprint_calibration.get("assignment_count") == len(assignments)
            and set(fingerprint_calibration.get("identity_scope", []))
            == set(OFFICIAL_TEAM_IDENTITIES)
            and assignments_match and matcher_run is not None
            and assignment_manifest.get("matcher_run_id") == matcher_run.name
            and fingerprint_calibration_matches_gallery(
                fingerprint_calibration, assignments, matcher_run.name)
        )
        if calibration_valid:
            academic_fingerprint_context = {
                "manifest": assignment_manifest,
                "matcher_run": matcher_run,
                "calibration": fingerprint_calibration,
            }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        academic_fingerprint_context = None

    def academic_fingerprint_options(identity):
        if academic_fingerprint_context is None:
            return {}
        assignment = academic_fingerprint_context["manifest"].get("assignments", {}).get(identity, {})
        index = cached_socofing_index()
        options = {}
        for row in assignment.get("fingerprints", []):
            key = row.get("identity_key")
            item = index.identities.get(key)
            if item is None:
                continue
            for variant in item.altered:
                label = (f"Subject {item.subject_id} · {item.hand} {item.finger} · "
                         f"{variant.severity} {variant.operation} · hypothetical")
                options[label] = variant.path
        return options

    def run_academic_pipeline(**inputs):
        if academic_team_model is None or academic_fingerprint_context is None:
            raise RuntimeError("Separate exact-scope academic biometric model and matching academic SOCOFing calibration are required.")
        biometric_bundle = load_academic_demo_bundle(academic_team_model)
        command_bundle = (load_academic_command_bundle(academic_command_artifacts)
                          if academic_command_ready else None)
        command_bundle_valid = (
            command_bundle is None
            or (isinstance(command_bundle, dict)
                and command_bundle.get("academic_demo_only") is True
                and command_bundle.get("dataset_source") == "Team Isolated Commands"
                and set(command_bundle.get("identities", {})) == set(OFFICIAL_TEAM_IDENTITIES))
        )
        if (not isinstance(biometric_bundle, dict)
                or set(biometric_bundle.get("classes", [])) != set(OFFICIAL_TEAM_IDENTITIES)
                or not command_bundle_valid):
            raise RuntimeError("Loaded academic model identity scope is not exactly the official team.")
        selected_path = academic_fingerprint_options(inputs["claimed_identity"]).get(
            inputs["fingerprint_key"]
        )
        if selected_path is None:
            raise RuntimeError("Selected fingerprint sample is no longer available.")
        registry = FingerprintSimulationRegistry(
            index=cached_socofing_index(), users=users,
            matcher_run_dir=academic_fingerprint_context["matcher_run"],
            manifest_path=academic_assignment_path,
        )
        return run_three_factor_command_demo(
            claimed_identity=inputs["claimed_identity"],
            biometric_bundle=biometric_bundle,
            face_bytes=inputs["face_bytes"], voice_bytes=inputs["voice_bytes"],
            fingerprint_bytes=selected_path.read_bytes(),
            fingerprint_registry=registry,
            fingerprint_calibration=academic_fingerprint_context["calibration"],
            command_bundle=command_bundle, command_audio=inputs["command_audio"],
            users=users,
        )

    render_academic_pipeline_demo(
        biometric_model_available=academic_team_model is not None,
        command_model_available=academic_command_ready,
        fingerprint_model_available=academic_fingerprint_context is not None,
        fingerprint_options_provider=academic_fingerprint_options,
        run_pipeline=run_academic_pipeline,
    )
    st.divider()

    if SIMPLE_DEMO_MODE:
        render_simple_demo_commands(dataset_source, registered_identity_display)
        render_linked_classroom_preview()
    else:
        st.subheader("4. Bonus — isolated-word commands with identity-based permissions")
        st.markdown("Workflow: Hierarchical face+voice identity → command-speaker voice check → isolated-word ML recognition → role permission → local demo action.")
        if dataset_source != "Team Custom Dataset":
            st.warning("Speech-command authorization is unavailable for RAVDESS: actor IDs have no Team roles or permissions. Switch to Team Custom Dataset.")
        pipeline = shared_verification_pipeline()
        revision = model_revision(source_artifacts)
        token = st.session_state.get("verified_session_token")
        current_session = pipeline.get_session(
            token, dataset_source=dataset_source, model_revision=revision,
        )
        if token and current_session is None:
            pipeline.revoke(token)
            st.session_state.pop("verified_session_token", None)
            token = None
        command_session = bool(
            current_session and current_session["mode"] == "Hierarchical"
            and dataset_source == "Team Custom Dataset"
        )
        command_bundle = (load_isolated_command_bundle(isolated_command_artifacts)
                          if command_ready else None)
        cmd_left, cmd_right = st.columns(2, gap="large")
        with cmd_left:
            st.markdown("#### Isolated-word recording and enrollment")
            if command_session:
                st.success(f"Verified identity: {current_session['person']} · session expires in {max(0, int(current_session['expires_at'] - time.time()))}s")
            else:
                st.warning("NOT VERIFIED — run Hierarchical verification first. A speaker identity cannot be selected here.")
            st.write(f"Fingerprint status: **{current_session['fingerprint_status'] if current_session else 'NOT VERIFIED'}**")
            admin_enrollment = bool(command_session and
                                    users.get(current_session["person"], {}).get("role") == "Admin")
            st.caption("Selecting a destination identity only labels the enrollment request; it is not proof. The active Admin session, playback review, and target voice-model match are all required.")
            if not admin_enrollment:
                st.info("Admin enrollment is available only after Hierarchical biometric verification as the registered Admin.")
            else:
                target_identity = st.selectbox("Registered identity being enrolled", list(users),
                                               format_func=lambda key: registered_identity_display(key, users[key]),
                                               key="admin_command_target_identity")
                cmd_word = st.selectbox(
                    "Record exactly one isolated word", list(ISOLATED_COMMAND_WORDS),
                    format_func=lambda c: f'{ISOLATED_COMMAND_WORDS[c]} · {c}', key="isolated_cmd_label",
                )
                if "command_collection_session_id" not in st.session_state:
                    st.session_state["command_collection_session_id"] = uuid4().hex
                session_col, _ = st.columns([1, 2])
                if session_col.button("Start separate recording session", key="new_command_collection_session"):
                    st.session_state["command_collection_session_id"] = uuid4().hex
                    st.rerun()
                collection_session_id = st.session_state["command_collection_session_id"]
                st.caption(f"Collection session ID: `{collection_session_id}`. Start a new session for recordings made at a different time/device.")
                st.write(f"Instruction: say only **{ISOLATED_COMMAND_WORDS[cmd_word]}** once, in 0.30–4 seconds. No sentence or command label.")
                admin_consent = st.checkbox(
                    f"The speaker ({registered_identity_display(target_identity, users.get(target_identity))}) explicitly consents to local command recording.",
                    key="admin_command_recording_consent",
                )
                cmd_audio = st.audio_input("Record with microphone", sample_rate=16000,
                                           key="isolated_command_train_audio",
                                           disabled=not admin_consent)
                admin_audio_quality = None
                if cmd_audio is not None:
                    st.audio(cmd_audio.getvalue(), format="audio/wav")
                    try:
                        admin_audio_quality = validate_isolated_word_audio(cmd_audio.getvalue())
                        st.caption(
                            f"Audio check passed · {admin_audio_quality['duration_seconds']:.2f}s · "
                            f"{admin_audio_quality['sample_rate']} Hz · RMS {admin_audio_quality['rms']:.4f}"
                        )
                    except ValueError as exc:
                        st.error(f"Recording rejected: {exc}")
                admin_review_key = ("admin_command_word_reviewed_" +
                                    sha256((target_identity + cmd_word).encode() +
                                           cmd_audio.getvalue()).hexdigest()[:16]
                                    if cmd_audio is not None else "admin_command_word_reviewed_none")
                word_reviewed = st.checkbox("I played this back and confirm it contains only the selected word.",
                                            key=admin_review_key)
                if st.button("Save after Admin review and speaker match", type="primary",
                             disabled=not (cmd_audio is not None and word_reviewed
                                           and admin_consent and admin_audio_quality),
                             key="save_isolated_command_button"):
                    try:
                        team_bundle = load_models(latest_team_artifacts())
                        saved = pipeline.enroll_isolated_command_admin(
                            token, target_identity, cmd_word, cmd_audio.getvalue(),
                            bundle=team_bundle, dataset_source=dataset_source,
                            model_revision=revision,
                            collection_session_id=collection_session_id,
                            word_reviewed=word_reviewed,
                            consent_confirmed=admin_consent,
                        )
                        st.success(f"Saved reviewed **{saved['spoken_word']}** for voice-verified {registered_identity_display(saved['identity'], users.get(saved['identity']))}.")
                        st.json(saved["audio_quality"])
                    except Exception as exc:
                        st.error(f"Command recording rejected: {exc}")

                st.markdown("#### Remote/offline teammate collection")
                st.caption("No public hosting is started. The owner issues a 30-day, one-time word invitation after Admin verification. The teammate needs only a modern browser; the self-contained page records/converts WAV locally and exports a private ZIP.")
                if st.button("Prepare offline package for selected identity",
                             disabled=not admin_enrollment, key="create_offline_command_pack"):
                    try:
                        pack, pack_info = pipeline.create_offline_command_package(
                            token, target_identity, dataset_source=dataset_source,
                            model_revision=revision,
                        )
                        st.session_state["offline_command_pack"] = pack
                        st.session_state["offline_command_pack_name"] = target_identity
                        st.success(f"Created 15 one-time recording invitations for {target_identity}, over 5 distinct sessions. Keep the package private.")
                    except Exception as exc:
                        st.error(f"Could not create offline package: {exc}")
                if st.session_state.get("offline_command_pack"):
                    st.download_button("Download private offline recorder package",
                                       data=st.session_state["offline_command_pack"],
                                       file_name=f"identityguard_enrollment_{st.session_state.get('offline_command_pack_name','team')}.zip",
                                       mime="application/zip", key="download_offline_command_pack")
                offline_zip = st.file_uploader("Import teammate recording ZIP", type=["zip"],
                                               key="offline_command_submission_zip")
                if offline_zip is not None and admin_enrollment:
                    submission_digest = sha256(offline_zip.getvalue()).hexdigest()
                    if st.session_state.get("last_imported_command_zip_digest") == submission_digest:
                        st.success("This recording ZIP was already imported successfully. Upload a different package to continue.")
                    else:
                        try:
                            rows = pipeline.inspect_offline_command_submission(
                                token, offline_zip.getvalue(), dataset_source=dataset_source,
                                model_revision=revision,
                            )
                            st.write(f"Submission contains {len(rows)} WAV clips. Listen and confirm each label before import.")
                            reviewed_ids = set()
                            for row in rows:
                                st.markdown(f"**{row['identity_id']} · {ISOLATED_COMMAND_WORDS[row['command']]} · session {row['sample_index']}**")
                                st.audio(row["audio_bytes"], format="audio/wav")
                                review_key = (f"review_{row['invitation_id']}_" + row["sha256"][:16])
                                if st.checkbox("Reviewed: exact isolated word only", key=review_key):
                                    reviewed_ids.add(row["invitation_id"])
                            if st.button("Verify speakers and import reviewed recordings",
                                          disabled=len(reviewed_ids) != len(rows),
                                          key="import_offline_command_submission"):
                                imported = pipeline.import_offline_command_submission(
                                    token, rows, reviewed_ids=reviewed_ids,
                                    bundle=load_models(latest_team_artifacts()),
                                    dataset_source=dataset_source, model_revision=revision,
                                )
                                st.session_state["last_imported_command_zip_digest"] = submission_digest
                                st.success(f"Imported {len(imported)} voice-matched clips; invitation tokens are now spent.")
                                st.rerun()
                        except Exception as exc:
                            st.error(f"Offline package not imported: {exc}")

            st.markdown("#### Verified-speaker self-enrollment")
            st.caption("An active identity may still save its own clip. The selected claim does not substitute for the biometric session or voice recheck.")
            if "command_collection_session_id" not in st.session_state:
                st.session_state["command_collection_session_id"] = uuid4().hex
            if st.button("Start a different self-recording session", key="new_self_command_session"):
                st.session_state["command_collection_session_id"] = uuid4().hex
                st.rerun()
            st.caption(f"Recording session ID: `{st.session_state['command_collection_session_id']}`")
            cmd_word_self = st.selectbox(
                "Self-enrollment word", list(ISOLATED_COMMAND_WORDS),
                format_func=lambda c: f'{ISOLATED_COMMAND_WORDS[c]} · {c}', key="self_isolated_cmd_label",
            )
            self_consent = st.checkbox(
                "I explicitly consent to recording this voice sample for local command testing.",
                key="self_command_recording_consent",
            )
            cmd_audio_self = st.audio_input("Record the isolated word", sample_rate=16000,
                                            key="self_isolated_command_audio",
                                            disabled=not (command_session and self_consent))
            self_audio_quality = None
            if cmd_audio_self is not None:
                st.audio(cmd_audio_self.getvalue(), format="audio/wav")
                try:
                    self_audio_quality = validate_isolated_word_audio(cmd_audio_self.getvalue())
                    st.caption(
                        f"Audio check passed · {self_audio_quality['duration_seconds']:.2f}s · "
                        f"{self_audio_quality['sample_rate']} Hz · RMS {self_audio_quality['rms']:.4f}"
                    )
                except ValueError as exc:
                    st.error(f"Recording rejected: {exc}")
            self_review_key = ("self_word_reviewed_" +
                               sha256(((current_session or {}).get("person", "") + cmd_word_self).encode() +
                                      cmd_audio_self.getvalue()).hexdigest()[:16]
                               if cmd_audio_self is not None else "self_word_reviewed_none")
            self_reviewed = st.checkbox("I played it back and confirmed one word only.", key=self_review_key)
            if st.button("Save verified self-enrollment", type="primary",
                         disabled=not (command_session and cmd_audio_self is not None
                                       and self_reviewed and self_consent and self_audio_quality),
                         key="save_self_isolated_command_button"):
                try:
                    team_bundle = load_models(latest_team_artifacts())
                    saved = pipeline.enroll_isolated_command(
                        token, cmd_word_self, cmd_audio_self.getvalue(), bundle=team_bundle,
                        dataset_source=dataset_source, model_revision=revision,
                        word_reviewed=self_reviewed,
                        consent_confirmed=self_consent,
                        collection_session_id=st.session_state.get("command_collection_session_id"),
                    )
                    st.success(f"Saved **{saved['spoken_word']}** for verified identity {registered_identity_display(saved['identity'], users.get(saved['identity']))}.")
                except Exception as exc:
                    st.error(f"Command recording rejected: {exc}")

            st.markdown("#### Collection progress")
            isolated_counts = Counter((path.parent.name, label)
                                      for label, path in isolated_command_samples()
                                      if isolated_command_sample_approved(label, path))
            approved_total = sum(isolated_counts.values())
            st.metric("Reviewed recordings", f"{approved_total} / 45")
            count_rows = [{"Registered identity": registered_identity_display(person, users.get(person)),
                           **{f"{ISOLATED_COMMAND_WORDS[command]} samples": isolated_counts[(person, command)]
                              for command in ISOLATED_COMMAND_WORDS},
                           **{f"{ISOLATED_COMMAND_WORDS[command]} missing": max(0, 5 - isolated_counts[(person, command)])
                              for command in ISOLATED_COMMAND_WORDS}}
                          for person in users]
            st.dataframe(pd.DataFrame(count_rows), width="stretch", hide_index=True)
            st.caption("Only new, consented, reviewed, voice-matched isolated-word clips count here. The legacy phrase recordings are excluded.")
            st.markdown("#### Demonstration permission matrix (current registered roles)")
            permission_rows = []
            for person, profile in users.items():
                row = {"Identity": person, "Role": profile.get("role", "Unknown")}
                for command, word in ISOLATED_COMMAND_WORDS.items():
                    row[word] = "AUTHORIZED" if command in PERMISSIONS.get(profile.get("role"), set()) else "UNAUTHORIZED"
                permission_rows.append(row)
            st.dataframe(pd.DataFrame(permission_rows), width="stretch", hide_index=True)
            readiness = isolated_command_training_readiness(users=users)
            trainable = readiness["ready"]
            if not trainable:
                st.info("Training stays NOT TRAINED until each person has 5 reviewed clips per word and a valid group-disjoint train/validation/test split across separate recording sessions. The recommended collection pack distributes all words across 5 sessions per person.")
                if readiness["missing"]:
                    st.write("Missing reviewed clips per identity/word:", readiness["missing"])
                if readiness["split_errors"]:
                    st.warning(f"Collection sessions cannot yet form a valid leakage-free split: {readiness['split_errors']}")
            with st.expander("Collection and integration diagnostics"):
                unapproved = [(label, path) for label, path in isolated_command_samples()
                              if not isolated_command_sample_approved(label, path)]
                diagnostic_bundle = load_models(latest_team_artifacts()) or {}
                st.write(f"Registered identities: **{len(users)}** · biometric sessions: **{sum(session_counts().values())}**")
                st.write(f"Reviewed speaker-matched isolated clips: **{sum(isolated_counts.values())}** · clips excluded from training: **{len(unapproved)}**")
                st.write(f"Command model: **{'READY' if command_ready else 'NOT TRAINED'}** · target: 45 reviewed clips across at least 3 disjoint recording sessions per command/identity")
                st.write(f"Team fingerprint branch: **{'ENROLLED' if diagnostic_bundle.get('has_fingerprints') else 'NOT ENROLLED'}**")
                st.caption("Browser microphone availability is determined by the device/browser when recording starts. No webcam, microphone, or fingerprint hardware validation was performed in this code audit.")
            if st.button("Train isolated-word SVM + Random Forest", type="primary",
                         disabled=not trainable, key="train_isolated_commands_button"):
                try:
                    command_report = train_isolated_commands()
                    st.success("New isolated-word models and evaluation were saved in a separate artifact version.")
                    comparison = [
                        {"Identity": person, "Model": row["model"],
                         "Validation accuracy": row["validation_accuracy"],
                         "Test accuracy": row["test_accuracy"],
                         "Test precision (macro)": row["test_precision_macro"],
                         "Test recall (macro)": row["test_recall_macro"],
                         "Test F1 (macro)": row["test_f1_macro"],
                         "Test samples": row["test_samples"]}
                        for person, metrics in command_report["per_identity"].items()
                        for row in metrics["results"]
                    ]
                    st.dataframe(pd.DataFrame(comparison), width="stretch", hide_index=True)
                    for person, metrics in command_report["per_identity"].items():
                        with st.expander(f"{person} · per-word test results ({metrics['selected']})"):
                            st.write(f"Split sessions: {metrics['split_sessions']} · test recordings per model: {metrics['results'][0]['test_samples']}")
                            st.dataframe(pd.DataFrame([
                                {"Command": word, **values}
                                for word, values in metrics["results"][0]["per_command"].items()
                            ]), width="stretch", hide_index=True)
                            st.write("Confusion matrix (class order):", metrics["results"][0]["test_confusion_matrix"])
                            st.caption("Small identity-specific evaluation. The fixed 0.55 recognition threshold is experimental, not calibrated.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Isolated-word training could not complete: {exc}")

            with st.expander("Legacy multiword phrases — preserved, not used for protected actions"):
                legacy_counts = Counter(label for label, _ in command_samples())
                legacy_owners = Counter(path.parent.name for _, path in command_samples())
                st.warning("The older phrase recordings and model remain stored separately. They are not isolated words and cannot authorize any action.")
                st.caption("Legacy-only recording form; the selected folder owner is an unverified tag and never creates an authenticated session.")
                if users:
                    legacy_person = st.selectbox("Legacy phrase folder tag (not verified)",
                                                 list(users), key="legacy_phrase_owner")
                    legacy_command = st.selectbox(
                        "Multiword phrase label", list(COMMAND_WORDS),
                        format_func=lambda c: f'{COMMAND_WORDS[c]} · {c}',
                        key="legacy_phrase_label",
                    )
                    legacy_audio = st.audio_input("Record the legacy phrase", sample_rate=16000,
                                                  key="legacy_phrase_audio")
                    if st.button("Save legacy phrase for evaluation only",
                                 disabled=legacy_audio is None, key="save_legacy_phrase_button"):
                        try:
                            add_command_audio(legacy_person, legacy_command,
                                              legacy_audio.getvalue())
                            st.success("Legacy phrase saved with an unverified folder tag; it is not used for actions.")
                        except Exception as exc:
                            st.error(str(exc))
                st.dataframe(pd.DataFrame([
                    {"Phrase label": label, "Phrase": phrase,
                     "Recordings": legacy_counts.get(label, 0)}
                    for label, phrase in COMMAND_WORDS.items()
                ]), width="stretch", hide_index=True)
                st.caption(f"Existing legacy clips: {sum(legacy_counts.values())} · tagged speaker folders: {dict(legacy_owners)}. Folder labels are not proof of speaker identity.")
                if legacy_command_artifacts:
                    legacy_report_path = legacy_command_artifacts / "command_metrics.json"
                    if legacy_report_path.is_file():
                        legacy_report = json.loads(legacy_report_path.read_text(encoding="utf-8"))
                        st.caption("Legacy phrase evaluation only; not used for protected actions.")
                        st.dataframe(pd.DataFrame(legacy_report.get("results", [])),
                                     width="stretch", hide_index=True)
                if st.button("Train legacy phrase model for evaluation only",
                             key="train_legacy_phrase_button"):
                    try:
                        legacy_report = train_commands()
                        st.success("Legacy phrase model saved in a new version; it remains disabled for protected actions.")
                        st.dataframe(pd.DataFrame(legacy_report.get("results", [])),
                                     width="stretch", hide_index=True)
                    except Exception as exc:
                        st.error(f"Legacy phrase evaluation could not complete: {exc}")
                st.caption("New one-word clips use data/commands_isolated/ and a separate artifact family.")

        with cmd_right:
            st.markdown("#### Protected demo actions")
            if not command_session:
                st.warning("NOT VERIFIED — only an active Hierarchical Team session can request a protected command.")
            else:
                st.success(f"VERIFIED identity: {current_session['person']} · Fingerprint: {current_session['fingerprint_status']} · {max(0, int(current_session['expires_at'] - time.time()))}s remaining")
            if not command_ready:
                st.info("NOT VERIFIED — no isolated-word model is trained. Legacy phrase models are not eligible for authorization.")
            request_audio = st.audio_input("Speak one command word", sample_rate=16000,
                                           key="command_request_audio")
            if st.button("Recognize, authorize, and run demo action", type="primary",
                         disabled=not (command_session and command_ready and request_audio is not None),
                         key="execute_protected_command_button"):
                result = pipeline.execute_command(
                    token, bundle=load_models(source_artifacts),
                    model_revision=revision, dataset_source=dataset_source,
                    command_bundle=command_bundle,
                    audio_bytes=request_audio.getvalue(), users=list_users(),
                )
                st.write(f"Verified identity: **{result['verified_identity'] or 'REJECTED'}**")
                st.write(f"Fingerprint status: **{result.get('fingerprint_status', current_session['fingerprint_status'] if current_session else 'NOT VERIFIED')}**")
                st.write(f"Recognized command: **{result['recognized_command'] or 'NONE'}**")
                st.write(f"Permission: **{result['permission_status']}**")
                st.write(f"Final action: **{result['action_status']}** — {result['reason']}")
                if result["action_status"] == "EXECUTED":
                    st.success(result["action_result"])
                    if result["recognized_command"] == "VIEW_REPORT":
                        current = load_metrics(source_artifacts)
                        if current:
                            st.dataframe(pd.DataFrame(current["metrics"])[
                                ["mode", "algorithm", "accuracy", "far", "frr"]
                            ], width="stretch", hide_index=True)
                    elif result["recognized_command"] == "OPEN_DASHBOARD":
                        st.metric("Registered Team identities", len(list_users()))
                    elif result["recognized_command"] == "LOCK_SESSION":
                        shared_verification_pipeline().revoke(token)
                        st.session_state.pop("verified_session_token", None)
                else:
                    st.error(f"UNAUTHORIZED / DENIED: {result['reason']}")
        st.info("Commands are isolated one-word samples. Each request rechecks the speaker against the verified identity, recognizes only that identity's model, checks the registered role, and then runs a local demo action. No OS or external system action is performed.")

with results:
    st.subheader("5. Holdout evaluation — classification vs identity verification")
    report = load_metrics(source_artifacts)
    if not report:
        st.warning("No evaluated models yet. Train from tab 02.")
    else:
        st.markdown(f"**Evaluation:** {report['number_sessions']} sessions · {report['number_identities']} identities · "
                    f"Train {report['split']['train']} / Val {report['split']['validation']} / Test {report['split']['test']}")
        if dataset_source == "RAVDESS":
            st.warning("The original RAVDESS table counts two video-modality rows that share each WAV. Use the supplementary unique-WAV speaker report below for voice metrics with one recording per actor/utterance.")
        rows = pd.DataFrame(report["metrics"])
        columns = ["mode", "algorithm", "accuracy", "precision", "recall", "f1", "far", "frr", "threshold"]
        st.dataframe(rows[columns], width="stretch", hide_index=True)
        st.markdown("#### Compare FAR, FRR and accuracy")
        chart_labels = rows["mode"] + " · " + rows["algorithm"]
        chart_data = rows.assign(model_label=chart_labels).set_index("model_label")
        chart_cols = st.columns(3)
        for column, metric_name, metric_label in zip(
            chart_cols, ("accuracy", "far", "frr"), ("Accuracy", "FAR", "FRR")
        ):
            with column:
                st.caption(metric_label)
                st.bar_chart(chart_data[[metric_name]])
        choice = st.selectbox("Confusion matrix for", range(len(rows)),
                              format_func=lambda i: f"{rows.iloc[i]['mode']} / {rows.iloc[i]['algorithm']}")
        cm = rows.iloc[choice]["confusion_matrix"]
        matrix = pd.DataFrame(cm, columns=["Predicted impostor (0)", "Predicted genuine (1)"],
                              index=["Actual impostor (0)", "Actual genuine (1)"])
        st.dataframe(matrix, width="stretch")
        st.caption("Binary verification confusion matrix: rows = true claim, columns = accepted/rejected claim. "
                   "FAR = FP/(FP+TN); FRR = FN/(FN+TP).")
        st.download_button("⬇️ Download metrics CSV", data=rows.to_csv(index=False).encode("utf-8"),
                           file_name="biometric_verification_metrics.csv", mime="text/csv")
        st.download_button("⬇️ Download evaluation JSON", data=json.dumps(report, indent=2).encode("utf-8"),
                           file_name=f"{dataset_source.lower().replace(' ', '_')}_evaluation.json", mime="application/json")
        if dataset_source == "Team Custom Dataset" and report.get("fingerprint_enabled") and report.get("fingerprint_complete_sessions"):
            st.success("Fingerprint model evaluated as a fourth stage in the extended hierarchy.")
        elif dataset_source == "Team Custom Dataset" and report.get("fingerprint_enabled"):
            st.info(f"Fingerprint branch trained on {report['fingerprint_samples']} labeled Team sessions. Standalone verification is ready; this run did not score extended hierarchy trials because some paired sessions lack fingerprint images.")
        elif dataset_source == "Team Custom Dataset":
            st.warning("Fingerprint bonus: NOT ENROLLED — at least four identity-linked fingerprint sessions per Team identity are required.")
        else:
            st.caption("RAVDESS identity is actor number. Emotion labels are descriptive metadata and are not used as identity targets.")

    team_report = load_metrics(latest_team_artifacts())
    ravdess_artifacts = latest_ravdess_artifacts()
    ravdess_report = load_metrics(ravdess_artifacts) if ravdess_artifacts else None
    if team_report and ravdess_report:
        st.markdown("#### Team Dataset vs RAVDESS (descriptive comparison)")
        st.warning("These results are not directly equivalent: the Team set has 3 enrolled people and 22 paired sessions; RAVDESS has 4 paired video actors and repeated scripted utterances. Each RAVDESS utterance has two video modality rows linked to one WAV; group splitting prevents cross-split leakage, but those voice trials are correlated. Collection conditions and split units differ.")
        comparison_rows = []
        for source_name, source_report in (("Team Custom Dataset", team_report), ("RAVDESS", ravdess_report)):
            source_rows = {row["mode"]: row for row in source_report.get("metrics", [])}
            for mode in ("face", "voice", "fusion", "hierarchical"):
                row = source_rows.get(mode)
                if row:
                    comparison_rows.append({
                        "dataset": source_name,
                        "mode": mode,
                        "identities": source_report.get("number_identities"),
                        "samples": source_report.get("number_sessions"),
                        "utterance_groups": source_report.get("unique_utterance_groups"),
                        "accuracy": row.get("accuracy"), "far": row.get("far"), "frr": row.get("frr"),
                    })
        if comparison_rows:
            st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)
    if dataset_source == "RAVDESS":
        st.markdown("#### Speaker verification with unique WAV recordings")
        st.caption("The original multimodal report includes two video rows per utterance. This supplementary Voice-Only evaluation uses one WAV per actor/utterance group and sets its threshold on validation groups only.")
        if st.button("Evaluate saved voice model on unique WAVs", key="unique_voice_eval_button"):
            try:
                evaluate_unique_ravdess_voice(artifact_dir=source_artifacts)
                st.success("Unique-WAV voice evaluation saved as a new report. Existing model and reports were preserved.")
            except Exception as exc:
                st.error(f"Unique-WAV evaluation could not complete: {exc}")
        unique_voice_dir = latest_unique_voice_evaluation()
        if unique_voice_dir:
            unique_report = json.loads((unique_voice_dir / "voice_metrics.json").read_text(encoding="utf-8"))
            st.markdown(f"**Unique test WAVs:** {unique_report['partition_unique_wav_groups']['test']} · **Threshold:** {unique_report['threshold']:.4f} · **Model:** {unique_report['model']}")
            st.dataframe(pd.DataFrame([unique_report["metrics"]]), width="stretch", hide_index=True)
            st.warning(unique_report["caution"])
        else:
            st.info("No unique-WAV speaker evaluation report exists yet. Run the evaluation above to create a separate, non-overwriting report.")
    command_path = legacy_command_artifacts / "command_metrics.json" if legacy_command_artifacts else None
    if command_path is not None and command_path.exists():
        st.markdown("#### Bonus command recognition")
        cmd_metrics = json.loads(command_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(cmd_metrics["results"])[["model", "holdout_accuracy"]],
                     width="stretch", hide_index=True)
        for rec in cmd_metrics["results"]:
            st.markdown(f"**{rec['model']} command confusion matrix**")
            st.dataframe(pd.DataFrame(rec["confusion_matrix"],
                                      index=rec["classes"], columns=rec["classes"]),
                         width="stretch")

with guide:
    render_guide()

with live_eval_tab:
    st.subheader("8. Isolated live evaluation — production vs corrected candidate")
    st.warning(
        "DIAGNOSTIC ONLY — this tab never creates an authenticated session, never authorizes commands, "
        "and never saves or enrolls the captured face/audio. The corrected candidate stays inactive."
    )
    st.caption(
        "The same fresh camera image and microphone recording are passed directly to both model bundles. "
        "Only verification outputs are displayed; no pipeline/session/permission API is called."
    )

    active_team_dir = latest_team_artifacts()
    active_team_bundle = load_models(active_team_dir) or {}
    corrected_candidates = []
    for candidate_dir in team_candidate_dirs():
        candidate_metrics = load_metrics(candidate_dir) or {}
        candidate_bundle = load_models(candidate_dir) or {}
        if is_dynamic_candidate_comparable(
                candidate_metrics, candidate_bundle, active_team_bundle, minimum_identities=4):
            corrected_candidates.append(candidate_dir)

    active_team_metrics = load_metrics(active_team_dir) or {}
    if not corrected_candidates:
        st.error("No staged corrected candidate with at least four identities and all current production identities was found. No test was run.")
        st.button("Compare the same live inputs against both models", disabled=True,
                  width="stretch", key="live_candidate_compare_button")
    elif not active_team_bundle:
        st.error("The current production Team model is unavailable. No test was run.")
        st.button("Compare the same live inputs against both models", disabled=True,
                  width="stretch", key="live_candidate_compare_button")
    else:
        candidate_dir = st.selectbox(
            "Corrected candidate (staged only)", corrected_candidates,
            format_func=lambda path: path.name, key="live_candidate_choice",
        )
        candidate_metrics = load_metrics(candidate_dir) or {}
        candidate_bundle = load_models(candidate_dir) or {}
        st.write(
            f"Production: `{active_team_dir.name}` · Candidate: `{candidate_dir.name}` · "
            f"Candidate status: **{candidate_metrics.get('evaluation_status', 'UNKNOWN')}**"
        )
        if candidate_metrics.get("evaluation_status") == "INSUFFICIENT_EVALUATION":
            st.warning(
                "Candidate evaluation remains INSUFFICIENT_EVALUATION. Live checks below are exploratory "
                "and do not satisfy the activation gate."
            )
        comparison_compatible = is_dynamic_candidate_comparable(
            candidate_metrics, candidate_bundle, active_team_bundle, minimum_identities=4,
        )
        if comparison_compatible and set(candidate_bundle.get("classes", [])) - set(active_team_bundle.get("classes", [])):
            st.info("New candidate-only identities can be tested. Production will report IDENTITY_NOT_ENROLLED for those claims; no result will be inferred from another identity.")

        has_existing_token = bool(st.session_state.get("verified_session_token"))
        if has_existing_token:
            st.warning(
                "This browser session contains a verification token. For isolation, use a fresh browser "
                "session with no verified command session before running this diagnostic."
            )

        if "live_eval_capture_generation" not in st.session_state:
            st.session_state["live_eval_capture_generation"] = 0
        capture_generation = int(st.session_state["live_eval_capture_generation"])
        if st.button("Discard capture and start a fresh live test", key="live_eval_clear_capture"):
            for key in (f"live_eval_face_{capture_generation}", f"live_eval_voice_{capture_generation}"):
                st.session_state.pop(key, None)
            st.session_state["live_eval_capture_generation"] = capture_generation + 1
            st.rerun()

        claim_choices = sorted(set(candidate_bundle.get("classes", [])))
        claim = st.selectbox("Claimed identity for this test", claim_choices, key="live_eval_claim")
        consent = st.checkbox(
            "The recorded person consents to temporary local face/voice evaluation and claim testing.",
            key="live_eval_consent",
        )
        capture_col, audio_col = st.columns(2, gap="large")
        with capture_col:
            face_upload = st.camera_input(
                "Capture a fresh face image", key=f"live_eval_face_{capture_generation}",
                disabled=not consent,
            )
            face_bytes = face_upload.getvalue() if face_upload is not None else None
            if face_bytes:
                st.image(face_bytes, caption="Temporary face input for both model bundles", width=260)
        with audio_col:
            voice_upload = st.audio_input(
                "Record fresh natural speech (about 2–5 seconds)", sample_rate=16000,
                key=f"live_eval_voice_{capture_generation}", disabled=not consent,
            )
            voice_bytes = voice_upload.getvalue() if voice_upload is not None else None
            if voice_bytes:
                st.audio(voice_bytes, format="audio/wav")
        st.caption(
            "These inputs remain only in this Streamlit browser session until cleared or the session ends. "
            "They are never copied into data/sessions, commands, or model artifacts."
        )
        inputs_ready = bool(consent and face_bytes and voice_bytes and candidate_bundle)
        run_disabled = (
            not inputs_ready or has_existing_token
            or not comparison_compatible
        )
        live_report = None
        if st.button(
            "Compare the same live inputs against both models",
            type="primary", width="stretch",
            key="live_candidate_compare_button", disabled=run_disabled,
        ):
            try:
                live_report = compare_live_inputs(
                    active_team_bundle, candidate_bundle, claim,
                    face_bytes, voice_bytes, consent_confirmed=consent,
                )
                live_report["evaluation_run_id"] = uuid4().hex[:12]
            except (PermissionError, ValueError) as exc:
                st.error(f"Diagnostic did not run: {exc}")

        if live_report and live_report.get("claimed_identity") == claim and consent:
            st.caption(f"Ephemeral evaluation run: `{live_report['evaluation_run_id']}` · no report file was written.")
            st.markdown(f"**Claimed identity:** `{claim}`")
            for model_name, display_name in (
                ("production", "Current production model"),
                ("corrected_candidate", "Corrected staged candidate"),
            ):
                st.markdown(f"#### {display_name}")
                model_result = live_report["models"].get(model_name, {})
                for mode in ("Face Only", "Voice Only", "Early Fusion", "Hierarchical"):
                    mode_result = model_result.get("modes", {}).get(mode, {})
                    if mode_result.get("verified"):
                        st.success(f"{mode}: ACCEPTED for claim `{claim}`")
                    else:
                        st.error(
                            f"{mode}: REJECTED · {mode_result.get('status', 'UNKNOWN')} · "
                            f"Reason: {mode_result.get('rejection_reason') or 'verification did not accept the claim'}"
                        )
                    stage_rows = mode_result.get("stages", [])
                    if stage_rows:
                        st.dataframe(pd.DataFrame(stage_rows)[[
                            "stage", "execution_status", "claimed_identity", "predicted_identity",
                            "model", "score", "threshold", "accepted", "status", "rejection_reason",
                        ]], width="stretch", hide_index=True)
            st.info(
                "Isolation check: authenticated session created = NO · protected commands enabled = NO · "
                "samples persisted = NO. A different claimed identity can be selected to test rejection "
                "using the same captured inputs."
            )
    st.markdown("#### Collecting additional independent evaluation sessions")
    st.markdown(
        "- Get each participant’s explicit consent and collect fresh paired camera/microphone samples: "
        "Person_A (`person_a_01`), Person_D (`person_d_02`), and Person_E/Person_E (`person_e_01`).\n"
        "- Spread sessions across at least three separate days and vary normal room lighting, camera distance, "
        "microphone position, and speaking content. Avoid repeated frames or copies of one recording.\n"
        "- Keep a separately controlled holdout set that is never used for fitting, preprocessing, fusion fitting, "
        "or threshold selection. Record session IDs and conditions without saving samples into `data/sessions/`.\n"
        "- Aim for at least 20–30 new paired sessions per person for a stronger classroom comparison; this is still "
        "not enough to claim security-grade FAR or generalization. Keep false accepts and false rejects visible."
    )
