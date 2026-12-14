"""Fail-closed orchestration for verified sessions and protected demo commands."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time
from uuid import uuid4

from .admin_recovery import AdminRecoveryAuthenticator
from .commands import authorize_command, recognize_isolated_command
from .store import (DATA, ISOLATED_COMMAND_WORDS, add_isolated_command_audio,
                    add_evaluation_quarantine_sample, add_session, isolated_command_metadata,
                    isolated_command_samples, list_users, save_user)
from .verify import verify, verify_selected_factors
from .command_enrollment import (
    inspect_submission, issue_offline_package, redeem_submission,
    validate_isolated_word_audio,
)
from .training_intake import (
    collect_training_intake_sample, list_training_intake_samples,
    load_pending_training_intake_media, record_training_intake_review,
)
from .remote_registration import (
    issue_remote_registration_invitation,
    load_pending_remote_submission,
    mark_remote_invitation_redeemed,
    pending_remote_registration_submissions,
    purge_expired_remote_submission,
    revoke_remote_registration_invitation,
    _read_registry as read_remote_invite_registry,
    save_remote_registration_submission,
    _write_json_atomic as write_remote_json_atomic,
)


class VerifiedSessionStore:
    """Server-side opaque tokens; Streamlit stores only the random token string."""

    def __init__(self, *, ttl_seconds: int = 120, clock=time.time):
        self.ttl_seconds = int(ttl_seconds)
        self.clock = clock
        self._records: dict[str, dict] = {}
        self._lock = threading.RLock()

    def issue(self, *, person: str, mode: str, dataset_source: str,
              model_revision: str, fingerprint_status: str) -> str:
        if not person or not model_revision:
            raise ValueError("A verified identity and model revision are required for a session.")
        now = float(self.clock())
        token = secrets.token_urlsafe(32)
        record = {
            "session_ref": uuid4().hex[:12],
            "person": person,
            "mode": mode,
            "dataset_source": dataset_source,
            "model_revision": model_revision,
            "fingerprint_status": fingerprint_status,
            "issued_at": now,
            "expires_at": now + self.ttl_seconds,
        }
        with self._lock:
            self._records[token] = record
        return token

    def get_valid(self, token: str | None, *, dataset_source: str,
                  model_revision: str, require_hierarchical: bool = False) -> dict | None:
        if not token:
            return None
        now = float(self.clock())
        with self._lock:
            record = self._records.get(token)
            if record is None:
                return None
            if record["expires_at"] <= now:
                self._records.pop(token, None)
                return None
            if (record["dataset_source"] != dataset_source
                    or record["model_revision"] != model_revision):
                self._records.pop(token, None)
                return None
            if require_hierarchical and record["mode"] != "Hierarchical":
                return None
            return dict(record)

    def revoke(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._records.pop(token, None)


def ensure_flexible_verification_api(pipeline, rebuild):
    """Replace a stale cached pipeline that predates flexible verification."""
    if callable(getattr(pipeline, "verify_factors", None)):
        return pipeline
    refreshed = rebuild()
    if not callable(getattr(refreshed, "verify_factors", None)):
        raise RuntimeError(
            "The cached biometric pipeline lacks flexible verification support. "
            "Restart the Streamlit application after updating the project files."
        )
    return refreshed


def model_revision(artifact_dir: str | Path) -> str:
    """Return a stable fingerprint for the exact current model artifact file."""
    root = Path(artifact_dir).resolve()
    model_file = root / "models.joblib"
    if not model_file.is_file():
        return f"{root}:missing"
    digest = hashlib.sha256()
    with model_file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{root}:{digest.hexdigest()}"


class BiometricCommandPipeline:
    """Connect biometric claims, short-lived auth, isolated commands, and policy."""

    def __init__(self, *, session_store: VerifiedSessionStore | None = None,
                 clock=time.time, audit_path: str | Path | None = None,
                 admin_recovery: AdminRecoveryAuthenticator | None = None):
        self.clock = clock
        self.sessions = session_store or VerifiedSessionStore(clock=clock)
        self.admin_recovery = admin_recovery or AdminRecoveryAuthenticator(clock=clock)
        self.audit_path = Path(audit_path) if audit_path else DATA / "pipeline_decisions.jsonl"

    def _log(self, **event):
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def verify_identity(self, bundle: dict, claimed_identity: str, *,
                        dataset_source: str, model_revision: str, mode: str,
                        face_bytes=None, voice_bytes=None, fingerprint_bytes=None,
                        require_fingerprint: bool = False) -> dict:
        """Verify captured bytes first, then issue a token only for an accepted claim."""
        try:
            verdict = verify(
                bundle, claimed_identity, face_bytes=face_bytes,
                voice_bytes=voice_bytes, fingerprint_bytes=fingerprint_bytes,
                mode=mode, require_fingerprint=require_fingerprint,
            )
        except Exception as exc:
            self._log(event="identity_verification", identity=claimed_identity,
                      dataset_source=dataset_source, mode=mode,
                      decision="REJECTED",
                      status=getattr(exc, "status", "INVALID_INPUT"),
                      reason=str(exc), session_ref=None)
            raise

        fingerprint_stage = next(
            (stage for stage in verdict.get("stages", [])
             if stage.get("stage") == "fingerprint"), None
        )
        if require_fingerprint:
            fingerprint_status = (
                "VERIFIED" if fingerprint_stage and fingerprint_stage.get("accepted")
                else "REJECTED"
            )
            if not fingerprint_stage or not fingerprint_stage.get("accepted"):
                verdict = {**verdict, "verified": False,
                           "rejected_at": "fingerprint"}
        elif not bundle.get("has_fingerprints", False):
            fingerprint_status = "NOT ENROLLED"
        else:
            fingerprint_status = "NOT REQUIRED"

        token = None
        session = None
        if verdict.get("verified"):
            token = self.sessions.issue(
                person=claimed_identity, mode=mode,
                dataset_source=dataset_source, model_revision=model_revision,
                fingerprint_status=fingerprint_status,
            )
            session = self.sessions.get_valid(
                token, dataset_source=dataset_source,
                model_revision=model_revision,
            )
        self._log(
            event="identity_verification", identity=claimed_identity,
            dataset_source=dataset_source, mode=mode,
            decision="VERIFIED" if token else "REJECTED",
            status=verdict.get("status"),
            reason=("all requested verification stages accepted" if token
                    else verdict.get("rejection_reason")
                    or f"rejected at {verdict.get('rejected_at') or 'verification'}"),
            fingerprint_status=fingerprint_status,
            session_ref=session.get("session_ref") if session else None,
        )
        return {"verdict": verdict, "token": token, "session": session,
                "fingerprint_status": fingerprint_status}

    def verify_factors(self, bundle: dict, claimed_identity: str, *,
                       selected_factors, dataset_source: str,
                       model_revision: str, face_bytes=None,
                       voice_bytes=None, fingerprint_bytes=None,
                       invalidate_token: str | None = None) -> dict:
        """Run flexible factor checks without issuing any authenticated session."""
        self.sessions.revoke(invalidate_token)
        try:
            verdict = verify_selected_factors(
                bundle, claimed_identity, selected_factors=selected_factors,
                face_bytes=face_bytes, voice_bytes=voice_bytes,
                fingerprint_bytes=fingerprint_bytes,
            )
        except Exception as exc:
            self._log(
                event="flexible_biometric_verification", identity=claimed_identity,
                dataset_source=dataset_source, mode="Flexible Factors",
                decision="REJECTED", status=getattr(exc, "status", "INVALID_INPUT"),
                reason=str(exc), session_ref=None, session_issued=False,
            )
            raise
        self._log(
            event="flexible_biometric_verification", identity=claimed_identity,
            dataset_source=dataset_source, mode="Flexible Factors",
            decision="VERIFIED" if verdict["accepted"] else "REJECTED",
            status=verdict["status"],
            reason=verdict["rejection_reason"] or "all selected factors accepted",
            selected_factors=verdict["selected_factors"],
            session_ref=None, session_issued=False,
        )
        return {
            "verdict": verdict,
            "token": None,
            "session": None,
            "fingerprint_status": next(
                (row["status"] for row in verdict["factors"]
                 if row["factor"] == "fingerprint"), "NOT REQUIRED"
            ),
        }

    def get_session(self, token: str | None, *, dataset_source: str,
                    model_revision: str, require_hierarchical: bool = False) -> dict | None:
        return self.sessions.get_valid(
            token, dataset_source=dataset_source,
            model_revision=model_revision,
            require_hierarchical=require_hierarchical,
        )

    def authenticate_admin_recovery(self, admin_identity: str, code: str, *,
                                    dataset_source: str = "Team Custom Dataset") -> str | None:
        if dataset_source != "Team Custom Dataset":
            return None
        token = self.admin_recovery.authenticate(
            admin_identity, code, registered_users=list_users(),
        )
        self._log(
            event="admin_recovery_authentication", identity=admin_identity,
            decision="AUTHENTICATED" if token else "DENIED",
            reason=("one-time local recovery code accepted" if token
                    else "recovery credential invalid, expired, spent, or locked"),
            session_ref=None, biometric_session_issued=False,
            permissions_granted=False, commands_authorized=False,
        )
        return token

    def get_admin_session(self, token: str | None, *, dataset_source: str,
                          model_revision: str) -> dict | None:
        if dataset_source != "Team Custom Dataset":
            return None
        biometric_session = self.sessions.get_valid(
            token, dataset_source=dataset_source, model_revision=model_revision,
            require_hierarchical=True,
        )
        if (biometric_session
                and list_users().get(biometric_session["person"], {}).get("role") == "Admin"):
            return biometric_session
        return self.admin_recovery.get_valid(token, registered_users=list_users())

    def revoke(self, token: str | None) -> None:
        self.sessions.revoke(token)
        self.admin_recovery.revoke(token)

    def register_identity(self, token: str | None, identifier: str,
                          display_name: str, role: str, *,
                          dataset_source: str, model_revision: str,
                          consent_confirmed: bool) -> dict:
        """Register a new Team identity only from a live verified Admin session."""
        if dataset_source != "Team Custom Dataset":
            raise ValueError("Identity enrollment is available only in the Team Custom Dataset.")
        if not consent_confirmed:
            raise ValueError("The new member's consent is required before registration.")
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        users = list_users()
        if identifier in users:
            raise ValueError("This identity ID is already registered; existing profile data cannot be overwritten.")
        save_user(identifier, display_name, role)
        self._log(event="identity_registration", identity=identifier,
                  enrollment_admin=admin["person"], decision="REGISTERED",
                  reason="new identity registered by verified Admin with consent",
                  session_ref=admin["session_ref"])
        return {"identity": identifier, "authorized_by": admin["person"]}

    def assign_identity_fingerprint_simulation(
            self, token: str | None, identity_id: str, *, dataset_source: str,
            model_revision: str, explicit_confirmation: bool,
            registry=None) -> dict:
        """Assign one persistent SOCOFing simulation subject under a live Admin session."""
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        if identity_id not in list_users():
            raise ValueError("Fingerprint simulation can only be assigned to a registered identity.")
        if explicit_confirmation is not True:
            raise ValueError("Explicit Admin confirmation is required for simulated assignment.")
        if registry is None:
            from .fingerprint_simulation import FingerprintSimulationRegistry
            registry = FingerprintSimulationRegistry()
        try:
            assignment = registry.assign_next_registered_identity(
                identity_id, administrator_id=admin["person"],
                explicit_confirmation=True,
            )
        except (OSError, ValueError) as exc:
            self._log(
                event="fingerprint_simulation_assignment", identity=identity_id,
                authorized_by=admin["person"], decision="PENDING",
                reason=str(exc), session_ref=admin["session_ref"],
                session_issued=False, permissions_granted=False,
            )
            raise ValueError(f"Academic fingerprint simulation assignment is unavailable: {exc}") from exc
        self._log(
            event="fingerprint_simulation_assignment", identity=identity_id,
            authorized_by=admin["person"], decision="ASSIGNED",
            source_subject_id=assignment.get("source_subject_id"),
            reason="unique held-out SOCOFing subject assigned for simulation only",
            session_ref=admin["session_ref"], session_issued=False,
            permissions_granted=False,
        )
        return assignment

    def issue_remote_identity_invitation(
            self, token: str | None, identity_id: str, display_name: str, *,
            role: str, partition: str, dataset_source: str, model_revision: str,
            ttl_seconds: int = 7 * 24 * 60 * 60) -> tuple[bytes, dict]:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        package, details = issue_remote_registration_invitation(
            identity_id, display_name, role=role, partition=partition,
            administrator_id=admin["person"], registered_users=list_users(),
            ttl_seconds=ttl_seconds,
        )
        self._log(
            event="remote_identity_invitation", identity=identity_id,
            authorized_by=admin["person"], invitation_id=details["invitation_id"],
            partition=partition, decision="ISSUED",
            reason="single-purpose, expiring offline registration package",
            session_ref=admin["session_ref"], session_issued=False,
            permissions_granted=False,
        )
        return package, details

    def revoke_remote_identity_invitation(
            self, token: str | None, invitation_id: str, *,
            dataset_source: str, model_revision: str) -> None:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        revoke_remote_registration_invitation(
            invitation_id, administrator_id=admin["person"],
        )
        self._log(
            event="remote_identity_invitation", invitation_id=invitation_id,
            authorized_by=admin["person"], decision="REVOKED",
            reason="Admin revoked the single-purpose invitation",
            session_ref=admin["session_ref"], session_issued=False,
            permissions_granted=False,
        )

    def quarantine_remote_identity_response(
            self, token: str | None, payload: bytes, *,
            dataset_source: str, model_revision: str) -> dict:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        row = save_remote_registration_submission(
            payload, registered_users=list_users(),
        )
        self._log(
            event="remote_identity_submission", identity=row["identity_id"],
            submission_id=row["submission_id"], authorized_by=admin["person"],
            decision="PENDING_REVIEW",
            reason="consented remote sample pair quarantined; no identity or access created",
            session_ref=admin["session_ref"], session_issued=False,
            permissions_granted=False, commands_authorized=False,
        )
        return row

    def list_remote_identity_submissions(
            self, token: str | None, *, dataset_source: str, model_revision: str) -> list[dict]:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        rows = pending_remote_registration_submissions()
        self._log(
            event="remote_identity_review", identity=admin["person"],
            decision="LISTED", reason="Admin viewed remote quarantine metadata only",
            session_ref=admin["session_ref"], media_loaded=False,
        )
        return rows

    def purge_expired_remote_identity_submission(
            self, token: str | None, submission_id: str, *,
            dataset_source: str, model_revision: str) -> dict:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        result = purge_expired_remote_submission(
            submission_id, administrator_id=admin["person"],
        )
        self._log(
            event="remote_identity_retention", identity=result["identity_id"],
            submission_id=submission_id, decision="DELETED",
            reason="remote quarantine retention period elapsed",
            session_ref=admin["session_ref"], biometric_bytes_deleted=True,
        )
        return result

    def finalize_remote_identity_registration(
            self, token: str | None, submission_id: str, *,
            dataset_source: str, model_revision: str,
            identity_decision: str, quality_decision: str,
            identity_reviewer_id: str, quality_reviewer_id: str,
            identity_evidence_reference: str, quality_review_notes: str,
            identity_authorization_reference: str) -> dict:
        """Register only after Admin authorization and independent remote sample reviews."""
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        folder, submission = load_pending_remote_submission(submission_id)
        if submission.get("identity_review_status") != "PENDING_REVIEW":
            raise ValueError("Remote submission is no longer pending review.")
        identity_reviewer = str(identity_reviewer_id or "").strip()
        quality_reviewer = str(quality_reviewer_id or "").strip()
        collector = str(submission.get("collector_id", "")).strip()
        if (not identity_reviewer or not quality_reviewer
                or identity_reviewer == quality_reviewer
                or collector in {identity_reviewer, quality_reviewer}):
            raise ValueError("Identity and quality reviewers must be distinct and independent from the submitter.")
        if identity_decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("Identity review decision must be APPROVED or REJECTED.")
        if quality_decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("Quality review decision must be APPROVED or REJECTED.")
        identity_evidence = str(identity_evidence_reference or "").strip()
        authorization_evidence = str(identity_authorization_reference or "").strip()
        quality_notes = str(quality_review_notes or "").strip()
        if len(identity_evidence) < 3 or len(authorization_evidence) < 3 or len(quality_notes) < 8:
            raise ValueError("Provide real identity-proof and authorization references and concrete quality notes.")
        registry = read_remote_invite_registry()
        matches = [row for row in registry["invitations"]
                   if row.get("invitation_id") == submission.get("invitation_id")
                   and row.get("submission_id") == submission_id
                   and row.get("status") == "PENDING_REVIEW"]
        if len(matches) != 1:
            raise ValueError("Remote invitation does not match this pending submission.")
        invite = matches[0]

        if identity_decision == "REJECTED" or quality_decision == "REJECTED":
            submission.update({
                "identity_review_status": identity_decision,
                "quality_review_status": quality_decision,
                "reviewed_by_admin": admin["person"],
                "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
                "identity_reviewer_id": identity_reviewer,
                "quality_reviewer_id": quality_reviewer,
                "identity_evidence_reference": identity_evidence,
                "quality_review_notes": quality_notes,
                "authenticated_session_created": False,
                "permissions_granted": False,
                "commands_authorized": False,
            })
            write_remote_json_atomic(folder / "submission.json", submission)
            mark_remote_invitation_redeemed(
                submission["invitation_id"], submission_id,
                administrator_id=admin["person"], outcome="REJECTED",
            )
            return {"identity": submission["identity_id"], "status": "REJECTED",
                    "registered": False, "training_eligible": False,
                    "session": None, "token": None}

        identity_id = str(submission["identity_id"])
        if identity_id in list_users():
            raise ValueError("This identity was registered while the invitation was pending; duplicate creation is blocked.")
        registered = self.register_identity(
            token, identity_id, str(submission["display_name"]), str(submission["role"]),
            dataset_source=dataset_source, model_revision=model_revision,
            consent_confirmed=submission.get("consent_confirmed") is True,
        )
        fingerprint_assignment = None
        try:
            fingerprint_assignment = self.assign_identity_fingerprint_simulation(
                token, identity_id, dataset_source=dataset_source,
                model_revision=model_revision, explicit_confirmation=True,
            )
        except ValueError as exc:
            # The identity remains a least-privilege Guest/Staff and cannot authenticate
            # until model preparation; assignment can be retried later by an Admin.
            self._log(
                event="fingerprint_simulation_assignment", identity=identity_id,
                authorized_by=admin["person"], decision="PENDING",
                reason=str(exc), session_ref=admin["session_ref"],
                session_issued=False, permissions_granted=False,
            )
        sample_id = collect_training_intake_sample(
            identity_id,
            face_bytes=(folder / "face.png").read_bytes(),
            voice_bytes=(folder / "voice.wav").read_bytes(),
            partition=submission["partition"],
            consent_confirmed=True,
            consent_evidence_reference=(
                f"remote-invitation:{submission['invitation_id']}:"
                f"consent:{submission['consent_timestamp_utc']}"
            ),
            owner_present_confirmed=False,
            identity_authorization_method="documented_institution_authorization",
            identity_authorization_reference=authorization_evidence,
            collector_id=collector,
            remote_invitation_id=submission["invitation_id"],
            remote_consent_timestamp_utc=submission["consent_timestamp_utc"],
        )
        record_training_intake_review(
            sample_id, identity_decision="APPROVED", quality_decision="APPROVED",
            identity_reviewer_id=identity_reviewer,
            quality_reviewer_id=quality_reviewer,
            identity_evidence_reference=identity_evidence,
            quality_review_notes=quality_notes,
        )
        submission.update({
            "identity_review_status": "APPROVED",
            "quality_review_status": "APPROVED",
            "reviewed_by_admin": admin["person"],
            "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
            "identity_reviewer_id": identity_reviewer,
            "quality_reviewer_id": quality_reviewer,
            "identity_evidence_reference": identity_evidence,
            "identity_authorization_reference": authorization_evidence,
            "quality_review_notes": quality_notes,
            "training_sample_id": sample_id,
            "authenticated_session_created": False,
            "permissions_granted": False,
            "commands_authorized": False,
        })
        write_remote_json_atomic(folder / "submission.json", submission)
        mark_remote_invitation_redeemed(
            submission["invitation_id"], submission_id,
            administrator_id=admin["person"],
        )
        self._log(
            event="remote_identity_registration", identity=identity_id,
            sample_id=sample_id, authorized_by=admin["person"],
            decision="REGISTERED_PENDING_MODEL_EVALUATION",
            reason="explicit consent and independent identity/quality reviews recorded; no session issued",
            session_ref=admin["session_ref"], session_issued=False,
            permissions_granted=False, commands_authorized=False,
        )
        return {"identity": identity_id, "authorized_by": registered["authorized_by"],
                "sample_id": sample_id, "partition": submission["partition"],
                "fingerprint_simulation_subject": (
                    fingerprint_assignment.get("source_subject_id")
                    if fingerprint_assignment else None
                ),
                "status": "REGISTERED_PENDING_MODEL_EVALUATION",
                "training_eligible": True, "token": None, "session": None}

    def enroll_paired_session(self, token: str | None, target_identity: str, *,
                              face_bytes: bytes | None, voice_bytes: bytes | None,
                              bundle: dict | None, dataset_source: str,
                              model_revision: str, consent_confirmed: bool,
                              owner_present_confirmed: bool = False,
                              fingerprint_bytes: bytes | None = None,
                              fingerprint_label: str | None = None) -> dict:
        """Save a paired sample only after consent and identity-bound authorization."""
        if dataset_source != "Team Custom Dataset":
            raise ValueError("Biometric enrollment is available only for the Team Custom Dataset.")
        if not consent_confirmed:
            raise ValueError("The participant's explicit consent is required before saving samples.")
        session = self.sessions.get_valid(
            token, dataset_source=dataset_source,
            model_revision=model_revision, require_hierarchical=True,
        )
        if session is None:
            raise ValueError("A current hierarchical Team verification is required for enrollment.")
        if not face_bytes or not voice_bytes:
            raise ValueError("A paired face image and voice recording are both required.")
        users = list_users()
        if target_identity not in users:
            raise ValueError("Register the new identity through the verified Admin workflow first.")

        target_is_modeled = bool(bundle and target_identity in bundle.get("classes", []))
        active_user_is_admin = users.get(session["person"], {}).get("role") == "Admin"
        if session["person"] != target_identity:
            if not active_user_is_admin or not owner_present_confirmed:
                raise ValueError("A different identity requires a verified Admin session and confirmation that the owner is present.")

        verdict = None
        if target_is_modeled:
            try:
                verdict = verify(
                    bundle, target_identity, mode="Hierarchical",
                    face_bytes=face_bytes, voice_bytes=voice_bytes,
                )
            except Exception as exc:
                self._log(event="paired_enrollment", identity=target_identity,
                          enrollment_admin=session["person"], decision="DENIED",
                          reason=f"face/voice verification could not complete: {exc}",
                          session_ref=session["session_ref"])
                raise ValueError("Face/voice could not verify the selected registered identity.") from exc
            if not verdict.get("verified"):
                self._log(event="paired_enrollment", identity=target_identity,
                          enrollment_admin=session["person"], decision="DENIED",
                          reason=f"face/voice sample rejected at {verdict.get('rejected_at') or 'verification'}",
                          session_ref=session["session_ref"])
                raise ValueError("Face and voice did not verify the selected identity; nothing was saved.")
            enrollment_type = "verified_existing_identity"
            verification_state = "VERIFIED_FACE_AND_VOICE"
        else:
            admin = self._active_admin_session(
                token, dataset_source=dataset_source,
                model_revision=model_revision,
            )
            if not owner_present_confirmed:
                raise ValueError("The new owner must be present during Admin-supervised initial enrollment.")
            if fingerprint_bytes:
                raise ValueError("Fingerprint image enrollment requires an existing face/voice model for the target identity.")
            enrollment_type = "admin_supervised_initial"
            verification_state = "PENDING_MODEL_TRAINING"
            session = admin

        saved_id = add_session(
            target_identity, face_bytes, voice_bytes,
            fingerprint_bytes, fingerprint_label,
            metadata={
                "enrollment_type": enrollment_type,
                "authorized_by": session["person"],
                "consent_confirmed": True,
                "face_voice_verification": verification_state,
            },
        )
        self._log(event="paired_enrollment", identity=target_identity,
                  enrollment_admin=session["person"], decision="SAVED",
                  reason=("new sample matched enrolled target face and voice"
                          if target_is_modeled else "verified Admin supervised initial capture with owner consent"),
                  session_ref=session["session_ref"], session_id=saved_id)
        return {"identity": target_identity, "saved_session_id": saved_id,
                "enrollment_type": enrollment_type,
                "face_voice_verification": verification_state,
                "verification": verdict}

    def collect_evaluation_sample(self, target_identity: str, *,
                                  face_bytes: bytes | None,
                                  voice_bytes: bytes | None,
                                  dataset_source: str,
                                  consent_confirmed: bool,
                                  owner_present_confirmed: bool,
                                  collector_id: str) -> dict:
        """Quarantine a consented pair for review without authenticating or enrolling it."""
        if dataset_source != "Team Custom Dataset":
            raise ValueError("Evaluation collection is available only for the Team Custom Dataset.")
        if consent_confirmed is not True:
            raise ValueError("Explicit evaluation-only consent is required before collection.")
        if owner_present_confirmed is not True:
            raise ValueError("The sample owner must be present during evaluation collection.")
        if not str(collector_id or "").strip():
            raise ValueError("Enter the local collector identity for provenance.")
        if not face_bytes or not voice_bytes:
            raise ValueError("A paired face image and voice recording are both required.")
        users = list_users()
        if target_identity not in users:
            raise ValueError("Choose an already registered identity for the review claim.")

        sample_id = add_evaluation_quarantine_sample(
            target_identity, face_bytes, voice_bytes,
            metadata={
                "consent_confirmed": True,
                "consent_scope": "evaluation_only",
                "owner_present_confirmed": True,
                "collector_id": collector_id,
            },
        )
        self._log(
            event="evaluation_sample_quarantined", identity=target_identity,
            dataset_source=dataset_source, sample_id=sample_id,
            decision="PENDING_REVIEW",
            reason="consented evaluation-only sample quarantined; no authentication or enrollment",
            session_ref=None, session_issued=False, permissions_granted=False,
            commands_authorized=False,
        )
        return {
            "identity": target_identity,
            "sample_id": sample_id,
            "status": "PENDING_REVIEW",
            "training_eligible": False,
            "token": None,
            "session": None,
        }

    def collect_training_sample(self, target_identity: str, *,
                                admin_token: str | None,
                                model_revision: str,
                                face_bytes: bytes | None,
                                voice_bytes: bytes | None,
                                dataset_source: str,
                                partition: str,
                                consent_confirmed: bool,
                                consent_evidence_reference: str,
                                owner_present_confirmed: bool,
                                identity_authorization_method: str,
                                identity_authorization_reference: str,
                                collector_id: str) -> dict:
        """Quarantine a witnessed, consented training pair without issuing access."""
        if dataset_source != "Team Custom Dataset":
            raise ValueError("Training intake is available only for the Team Custom Dataset.")
        admin = self._active_admin_session(
            admin_token, dataset_source=dataset_source, model_revision=model_revision,
        )
        if not face_bytes or not voice_bytes:
            raise ValueError("A paired face image and voice recording are both required.")
        sample_id = collect_training_intake_sample(
            target_identity, face_bytes=face_bytes, voice_bytes=voice_bytes,
            partition=partition, consent_confirmed=consent_confirmed,
            consent_evidence_reference=consent_evidence_reference,
            owner_present_confirmed=owner_present_confirmed,
            identity_authorization_method=identity_authorization_method,
            identity_authorization_reference=identity_authorization_reference,
            collector_id=collector_id,
        )
        self._log(
            event="training_sample_quarantined", identity=target_identity,
            dataset_source=dataset_source, sample_id=sample_id,
            partition=partition, decision="PENDING_REVIEW",
            reason="consented, witnessed sample quarantined pending independent reviews",
            authorized_by=admin["person"], session_ref=admin["session_ref"],
            session_issued=False, permissions_granted=False,
            commands_authorized=False,
        )
        return {
            "identity": target_identity, "sample_id": sample_id,
            "partition": partition, "status": "PENDING_REVIEW",
            "training_eligible": False, "token": None, "session": None,
        }

    def collect_training_sample_unprivileged(self, target_identity: str, *,
                                             face_bytes: bytes | None,
                                             voice_bytes: bytes | None,
                                             dataset_source: str,
                                             partition: str,
                                             consent_confirmed: bool,
                                             consent_evidence_reference: str,
                                             owner_present_confirmed: bool,
                                             identity_authorization_method: str,
                                             identity_authorization_reference: str,
                                             collector_id: str) -> dict:
        """Collect only into pending quarantine; this method cannot approve or authenticate."""
        if dataset_source != "Team Custom Dataset":
            raise ValueError("Training intake is available only for the Team Custom Dataset.")
        if target_identity not in list_users():
            raise ValueError("Training intake requires an existing registered identity.")
        sample_id = collect_training_intake_sample(
            target_identity, face_bytes=face_bytes, voice_bytes=voice_bytes,
            partition=partition, consent_confirmed=consent_confirmed,
            consent_evidence_reference=consent_evidence_reference,
            owner_present_confirmed=owner_present_confirmed,
            identity_authorization_method=identity_authorization_method,
            identity_authorization_reference=identity_authorization_reference,
            collector_id=collector_id,
        )
        self._log(
            event="training_sample_quarantined", identity=target_identity,
            dataset_source=dataset_source, sample_id=sample_id, partition=partition,
            decision="PENDING_REVIEW",
            reason="owner-consented sample quarantined without Admin authority or access",
            collector_id=collector_id, session_ref=None,
            session_issued=False, permissions_granted=False, commands_authorized=False,
        )
        return {
            "identity": target_identity, "sample_id": sample_id,
            "partition": partition, "status": "PENDING_REVIEW",
            "training_eligible": False, "token": None, "session": None,
        }

    def list_training_intake_for_admin(self, token: str | None, *,
                                       dataset_source: str, model_revision: str) -> list[dict]:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        rows = list_training_intake_samples()
        self._log(
            event="training_intake_review", identity=admin["person"],
            decision="LISTED", session_ref=admin["session_ref"], media_loaded=False,
        )
        return rows

    def preview_training_intake_for_admin(self, token: str | None, sample_id: str, *,
                                          dataset_source: str,
                                          model_revision: str) -> dict:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        face_bytes, voice_bytes = load_pending_training_intake_media(sample_id)
        self._log(
            event="training_intake_review", identity=admin["person"],
            sample_id=sample_id, decision="MEDIA_PREVIEWED",
            session_ref=admin["session_ref"], media_loaded=True,
        )
        return {"face_bytes": face_bytes, "voice_bytes": voice_bytes}

    def review_training_intake_sample(self, token: str | None, sample_id: str, *,
                                      dataset_source: str, model_revision: str,
                                      identity_decision: str, quality_decision: str,
                                      identity_reviewer_id: str, quality_reviewer_id: str,
                                      identity_evidence_reference: str,
                                      quality_review_notes: str) -> dict:
        admin = self._active_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        record_training_intake_review(
            sample_id, identity_decision=identity_decision,
            quality_decision=quality_decision,
            identity_reviewer_id=identity_reviewer_id,
            quality_reviewer_id=quality_reviewer_id,
            identity_evidence_reference=identity_evidence_reference,
            quality_review_notes=quality_review_notes,
        )
        eligible = identity_decision == "APPROVED" and quality_decision == "APPROVED"
        self._log(
            event="training_intake_review", identity=admin["person"],
            sample_id=sample_id, identity_decision=identity_decision,
            quality_decision=quality_decision,
            decision="APPROVED" if eligible else "REJECTED",
            reason="independent identity and quality review recorded",
            session_ref=admin["session_ref"],
            session_issued=False, permissions_granted=False, commands_authorized=False,
        )
        return {"sample_id": sample_id, "training_eligible": eligible,
                "identity_decision": identity_decision,
                "quality_decision": quality_decision}

    def enroll_isolated_command(self, token: str | None, command: str,
                                audio_bytes: bytes | None, *, bundle: dict,
                                dataset_source: str, model_revision: str,
                                word_reviewed: bool = False,
                                consent_confirmed: bool = False,
                                collection_session_id: str | None = None) -> dict:
        """Bind a new one-word sample to the active verified owner, never a UI choice."""
        session = self.sessions.get_valid(
            token, dataset_source=dataset_source,
            model_revision=model_revision, require_hierarchical=True,
        )
        if dataset_source != "Team Custom Dataset" or session is None:
            self._log(event="command_enrollment", identity=None, command=command,
                      decision="DENIED", reason="active hierarchical Team verification required",
                      session_ref=None)
            raise ValueError("A current hierarchical Team verification is required to record commands.")
        if command not in ISOLATED_COMMAND_WORDS:
            raise ValueError("Choose a supported single-word command.")
        if consent_confirmed is not True:
            raise ValueError("The verified speaker's explicit recording consent is required.")
        if not audio_bytes:
            raise ValueError("Record the selected single word before saving it.")
        if not word_reviewed:
            raise ValueError("Play back the recording and confirm it contains the selected isolated word.")
        quality = validate_isolated_word_audio(audio_bytes)
        speaker_verdict = verify(bundle, session["person"], mode="Voice Only",
                                 voice_bytes=audio_bytes)
        if not speaker_verdict.get("verified"):
            self._log(event="command_enrollment", identity=session["person"],
                      command=command, decision="DENIED",
                      reason="recording did not match the verified identity's voice",
                      session_ref=session["session_ref"])
            raise ValueError("Recording rejected: its speaker did not match the verified identity.")
        saved_path = add_isolated_command_audio(
            session["person"], command, audio_bytes,
            metadata={
                "collection_session_id": collection_session_id or uuid4().hex,
                "provenance": "verified_owner_local_capture",
                "speaker_verification": "passed against target Team voice model",
                "word_reviewed_by_verified_speaker": True,
                "consent_confirmed": True,
                "audio_quality": quality,
            },
        )
        self._log(event="command_enrollment", identity=session["person"],
                  command=command, spoken_word=ISOLATED_COMMAND_WORDS[command],
                  decision="SAVED", reason="voice claim matched active verified identity",
                  session_ref=session["session_ref"])
        return {"identity": session["person"], "command": command,
                "spoken_word": ISOLATED_COMMAND_WORDS[command],
                "saved_path": saved_path, "voice_verification": speaker_verdict}

    def _active_biometric_admin_session(self, token: str | None, *,
                                        dataset_source: str,
                                        model_revision: str) -> dict:
        session = self.sessions.get_valid(
            token, dataset_source=dataset_source,
            model_revision=model_revision, require_hierarchical=True,
        )
        users = list_users()
        if (dataset_source != "Team Custom Dataset" or session is None
                or users.get(session["person"], {}).get("role") != "Admin"):
            raise ValueError(
                "A registered Admin must have a current biometric Admin session "
                "for Speech Commands management."
            )
        return session

    def _active_admin_session(self, token: str | None, *,
                              dataset_source: str, model_revision: str) -> dict:
        session = self.get_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        if session is None:
            raise ValueError(
                "A registered Admin must have a current biometric Admin session "
                "or a valid Admin recovery session."
            )
        return session

    def enroll_isolated_command_admin(self, token: str | None, target_identity: str,
                                      command: str, audio_bytes: bytes | None, *,
                                      bundle: dict, dataset_source: str,
                                      model_revision: str,
                                      collection_session_id: str | None = None,
                                      word_reviewed: bool = False,
                                      consent_confirmed: bool = False) -> dict:
        """Admin-authorized enrollment; target selection is not identity proof."""
        admin_session = self._active_biometric_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        if target_identity not in list_users():
            raise ValueError("Choose an identity that is already registered in the Team dataset.")
        if consent_confirmed is not True:
            raise ValueError("The target speaker's explicit recording consent is required.")
        if command not in ISOLATED_COMMAND_WORDS or not audio_bytes:
            raise ValueError("Choose a supported command and record its single word.")
        if not word_reviewed:
            raise ValueError("The Admin must play back and confirm the recording contains only the selected word.")
        quality = validate_isolated_word_audio(audio_bytes)
        speaker_verdict = verify(bundle, target_identity, mode="Voice Only",
                                 voice_bytes=audio_bytes)
        if not speaker_verdict.get("verified"):
            self._log(event="command_enrollment", identity=target_identity,
                      enrollment_admin=admin_session["person"], command=command,
                      decision="DENIED", reason="recorded speaker did not match target Team voice",
                      session_ref=admin_session["session_ref"])
            raise ValueError("Recording rejected: voice did not match the target registered identity.")
        saved_path = add_isolated_command_audio(
            target_identity, command, audio_bytes,
            metadata={
                "collection_session_id": collection_session_id or uuid4().hex,
                "provenance": "admin_verified_local_capture",
                "speaker_verification": "passed against the target Team voice model",
                "admin_identity": admin_session["person"],
                "word_reviewed_by_admin": True,
                "consent_confirmed": True,
                "audio_quality": quality,
            },
        )
        self._log(event="command_enrollment", identity=target_identity,
                  enrollment_admin=admin_session["person"], command=command,
                  decision="SAVED", reason="Admin session, word review, and target voice match passed",
                  session_ref=admin_session["session_ref"])
        return {"identity": target_identity, "enrollment_admin": admin_session["person"],
                "command": command, "spoken_word": ISOLATED_COMMAND_WORDS[command],
                "saved_path": saved_path, "audio_quality": quality,
                "voice_verification": speaker_verdict}

    def create_offline_command_package(self, token: str | None,
                                       target_identity: str, *,
                                       dataset_source: str,
                                       model_revision: str) -> tuple[bytes, dict]:
        admin_session = self._active_biometric_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        package, summary = issue_offline_package(
            admin_session["person"], target_identity,
        )
        self._log(event="offline_command_package", identity=target_identity,
                  enrollment_admin=admin_session["person"], decision="ISSUED",
                  reason="one-time word-scoped invitations; expire within 30 days",
                  session_ref=admin_session["session_ref"], package_id=summary["package_id"])
        return package, summary

    def inspect_offline_command_submission(self, token: str | None,
                                           package_bytes: bytes, *,
                                           dataset_source: str,
                                           model_revision: str) -> list[dict]:
        self._active_biometric_admin_session(token, dataset_source=dataset_source,
                                   model_revision=model_revision)
        return inspect_submission(package_bytes)

    def import_offline_command_submission(self, token: str | None,
                                          rows: list[dict], *,
                                          reviewed_ids: set[str], bundle: dict,
                                          dataset_source: str,
                                          model_revision: str) -> list[dict]:
        admin_session = self._active_biometric_admin_session(
            token, dataset_source=dataset_source, model_revision=model_revision,
        )
        expected = {row["invitation_id"] for row in rows}
        if not expected or set(reviewed_ids) != expected:
            raise ValueError("Review every clip and confirm that it contains its exact isolated word.")
        if any(row.get("consent_confirmed") is not True for row in rows):
            raise ValueError("Every imported recording must include explicit speaker consent.")
        redeem_submission(rows, reviewed_ids=reviewed_ids, mark_redeemed=False)
        users = list_users()
        verified = []
        existing_hashes = {
            isolated_command_metadata(path).get("audio_sha256")
            for _, path in isolated_command_samples()
        }
        incoming_hashes = set()
        for row in rows:
            identity = row["identity_id"]
            if identity not in users:
                raise ValueError("An invitation targets an identity that is no longer registered.")
            quality = validate_isolated_word_audio(row["audio_bytes"])
            if row["sha256"] in existing_hashes or row["sha256"] in incoming_hashes:
                raise ValueError("Duplicate audio bytes cannot be enrolled as independent command recordings.")
            incoming_hashes.add(row["sha256"])
            speaker_verdict = verify(bundle, identity, mode="Voice Only",
                                     voice_bytes=row["audio_bytes"])
            if not speaker_verdict.get("verified"):
                raise ValueError(
                    f"Voice check failed for invitation {row['invitation_id']}; no imported clips were saved."
                )
            verified.append((row, quality, speaker_verdict))

        saved = []
        try:
            for row, quality, _ in verified:
                saved_path = add_isolated_command_audio(
                    row["identity_id"], row["command"], row["audio_bytes"],
                    metadata={
                        "collection_session_id": row["recording_session_id"],
                        "provenance": "offline_one_time_admin_invitation",
                        "speaker_verification": "passed against target Team voice model",
                        "admin_identity": admin_session["person"],
                        "invitation_id": row["invitation_id"],
                        "word_reviewed_by_admin": True,
                        "consent_confirmed": True,
                        "audio_sha256": row["sha256"],
                        "audio_quality": quality,
                    },
                )
                saved.append({"identity": row["identity_id"], "command": row["command"],
                              "session_id": row["recording_session_id"],
                              "saved_path": saved_path})
            redeem_submission(rows, reviewed_ids=reviewed_ids)
        except Exception:
            # Never delete files or roll back unrelated user data; surface partial local I/O clearly.
            self._log(event="offline_command_import", identity=admin_session["person"],
                      decision="FAILED", reason="local import did not complete", saved_count=len(saved),
                      session_ref=admin_session["session_ref"])
            raise
        self._log(event="offline_command_import", identity=admin_session["person"],
                  decision="IMPORTED", reason="Admin review, invitation, and target voice checks passed",
                  imported_count=len(saved), session_ref=admin_session["session_ref"])
        return saved

    def _denied(self, *, reason: str, session: dict | None = None,
                command: str | None = None, confidence: float | None = None,
                identity_status: str = "NOT VERIFIED",
                permission_status: str = "NOT CHECKED") -> dict:
        identity = session.get("person") if session else None
        session_ref = session.get("session_ref") if session else None
        self._log(event="protected_command", identity=identity,
                  command=command, confidence=confidence,
                  identity_status=identity_status,
                  permission_status=permission_status,
                  action_status="DENIED", reason=reason,
                  session_ref=session_ref)
        return {
            "verified_identity": identity,
            "identity_status": identity_status,
            "fingerprint_status": (session.get("fingerprint_status", "NOT VERIFIED")
                                   if session else "NOT VERIFIED"),
            "recognized_command": command,
            "permission_status": permission_status,
            "action_status": "DENIED",
            "action_result": None,
            "reason": reason,
            "session_ref": session_ref,
        }

    def execute_command(self, token: str | None, *, bundle: dict,
                        model_revision: str, dataset_source: str,
                        command_bundle: dict | None, audio_bytes: bytes | None,
                        users: dict) -> dict:
        """Enforce identity → command speaker → isolated word → permission → demo action."""
        session = self.sessions.get_valid(
            token, dataset_source=dataset_source,
            model_revision=model_revision, require_hierarchical=True,
        )
        if dataset_source != "Team Custom Dataset" or session is None:
            return self._denied(
                reason="active unexpired hierarchical Team verification is required",
            )
        identity = session["person"]
        if identity not in users:
            self.sessions.revoke(token)
            return self._denied(reason="verified identity is no longer registered", session=session)
        if not command_bundle or identity not in command_bundle.get("identities", {}):
            return self._denied(
                reason="no isolated-word command model is trained for this verified identity",
                session=session, identity_status="VERIFIED",
            )
        if not audio_bytes:
            return self._denied(reason="a spoken isolated command recording is required",
                                session=session, identity_status="VERIFIED")

        try:
            speaker_verdict = verify(bundle, identity, mode="Voice Only",
                                     voice_bytes=audio_bytes)
        except Exception as exc:
            return self._denied(reason=f"command speaker verification failed: {exc}",
                                session=session, identity_status="REJECTED")
        if not speaker_verdict.get("verified"):
            return self._denied(
                reason="command recording voice did not match the verified identity",
                session=session, identity_status="REJECTED",
            )

        try:
            prediction = recognize_isolated_command(
                audio_bytes, identity, bundle=command_bundle,
            )
        except Exception as exc:
            return self._denied(
                reason=f"isolated command recognition failed: {exc}",
                session=session, identity_status="VERIFIED",
            )
        command = prediction.get("command")
        confidence = float(prediction.get("confidence", 0.0))
        if not prediction.get("accepted") or command not in ISOLATED_COMMAND_WORDS:
            return self._denied(
                reason="command was unknown or below the recognition confidence threshold",
                session=session, command=command, confidence=confidence,
                identity_status="VERIFIED",
            )

        role = users[identity].get("role")
        permission = authorize_command(command, role, identity_verified=True)
        if not permission["accepted"]:
            return self._denied(
                reason=permission["reason"], session=session,
                command=command, confidence=confidence,
                identity_status="VERIFIED", permission_status="UNAUTHORIZED",
            )

        # These are local demo actions only; no OS, account, or external service is touched.
        action_results = {
            "OPEN_DASHBOARD": "Demo dashboard opened.",
            "VIEW_REPORT": "Demo evaluation report opened.",
            "LOCK_SESSION": "Demo verification session locked.",
        }
        result = {
            "verified_identity": identity,
            "identity_status": "VERIFIED",
            "recognized_command": command,
            "spoken_word": prediction.get("spoken_word"),
            "confidence": confidence,
            "permission_status": "AUTHORIZED",
            "permission_reason": permission["reason"],
            "action_status": "EXECUTED",
            "action_result": action_results[command],
            "reason": "identity, command speaker, recognition, and role checks passed",
            "fingerprint_status": session["fingerprint_status"],
            "session_ref": session["session_ref"],
        }
        if command == "LOCK_SESSION":
            self.sessions.revoke(token)
        try:
            self._log(event="protected_command", identity=identity,
                      command=command, spoken_word=prediction.get("spoken_word"),
                      confidence=confidence, identity_status="VERIFIED",
                      permission_status="AUTHORIZED", action_status="EXECUTED",
                      reason=result["reason"], fingerprint_status=session["fingerprint_status"],
                      session_ref=session["session_ref"])
        except OSError:
            result.update({"permission_status": "AUTHORIZED",
                           "action_status": "DENIED", "action_result": None,
                           "reason": "decision could not be logged; demo action was not run"})
        return result
