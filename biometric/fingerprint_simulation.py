"""Hypothetical SOCOFing identity gallery, isolated from real enrollment and auth."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import time
import hashlib, json, os, tempfile
from pathlib import Path
from typing import Any, Callable
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from .features import fingerprint_signature
from .socofing import (ARTIFACTS, SOCOFING_ROOT, index_socofing, latest_socofing_artifacts,
                       load_socofing_bundle, load_socofing_metrics, matching_score, matching_scores, pairwise_features)
from .store import DATA, list_users

SIMULATION_LABEL = "HYPOTHETICAL_ACADEMIC_SIMULATION"
MANIFEST_FORMAT = "identityguard-socofing-simulated-assignments-v1"
CALIBRATION_FORMAT = "identityguard-socofing-gallery-calibration-v1"
MANIFEST_PATH = DATA / "fingerprint_simulation_assignments.json"

class FingerprintSimulationError(ValueError):
    """A simulated assignment or evaluation is invalid."""

@dataclass(frozen=True)
class GalleryTemplate:
    identity_key: str
    source_subject_id: str
    hand: str
    finger: str
    path: Path
    sha256: str

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _emit_progress(callback, stage: str, completed: int, total: int) -> None:
    if callback is not None:
        callback(stage,completed,total)


def _score_name(algorithm: str) -> str:
    names = {"SVM": "uncalibrated pairwise SVM decision margin; not an identity probability",
             "Random Forest": "uncalibrated pairwise RF positive-class probability; not an identity probability"}
    if algorithm not in names:
        raise FingerprintSimulationError("Choose saved SVM or Random Forest matcher.")
    return names[algorithm]

def _splits(report: dict) -> dict[str, set[str]]:
    raw = report.get("split_subject_ids")
    if not isinstance(raw, dict):
        raise FingerprintSimulationError("SOCOFing report lacks subject split metadata.")
    result = {name: {str(int(v)) for v in raw.get(name, [])}
              for name in ("train", "validation", "test")}
    if any(not result[n] for n in result):
        raise FingerprintSimulationError("Train, validation, and test partitions must be nonempty.")
    if any(result[a] & result[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
        raise FingerprintSimulationError("SOCOFing subjects overlap between partitions.")
    return result

def _claim_metrics(y: np.ndarray, accepted: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, accepted, labels=[0,1]).ravel()
    return {"accuracy": round(float(accuracy_score(y, accepted)),4),
            "precision": round(float(precision_score(y, accepted, zero_division=0)),4),
            "recall": round(float(recall_score(y, accepted, zero_division=0)),4),
            "f1": round(float(f1_score(y, accepted, zero_division=0)),4),
            "far": round(float(fp/max(fp+tn,1)),4), "frr": round(float(fn/max(fn+tp,1)),4),
            "tar": round(float(tp/max(tp+fn,1)),4), "tnr": round(float(tn/max(tn+fp,1)),4),
            "confusion_matrix": [[int(tn),int(fp)],[int(fn),int(tp)]],
            "genuine_claims": int(tp+fn), "impostor_claims": int(tn+fp), "claims": int(len(y))}

def _threshold(y: np.ndarray, scores: np.ndarray, top: np.ndarray) -> tuple[float,float]:
    if len(y)==0 or len(y)!=len(scores) or len(y)!=len(top) or set(np.unique(y))!={0,1} or not np.isfinite(scores).all():
        raise FingerprintSimulationError("Validation gallery trials are empty or invalid.")
    edges=np.unique(np.r_[scores, np.min(scores)-1e-9, np.max(scores)+1e-9])
    options=np.unique(np.r_[edges,(edges[:-1]+edges[1:])/2])
    best_t,best=-float("inf"),-1.0
    for t in options:
        pred=top & (scores>=t); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        tar=tp/max(tp+fn,1); tnr=tn/max(tn+fp,1); far=fp/max(fp+tn,1)
        obj=.5*(tar+tnr)-.03*far
        if obj>best+1e-10 or (abs(obj-best)<=1e-10 and t>best_t): best_t,best=float(t),float(obj)
    return best_t,best

class FingerprintSimulationRegistry:
    """Persistent hypothetical mapping and pairwise identity gallery; never issues sessions."""
    def __init__(self, *, index=None, users: dict|None=None, report: dict|None=None,
                 bundle: dict|None=None, matcher_run_dir: str|Path|None=None,
                 matcher_run_id: str|None=None, matcher_model_sha256: str|None=None,
                 manifest_path: str|Path|None=None):
        self.index=index if index is not None else index_socofing(SOCOFING_ROOT)
        self.users=users
        self.matcher_run_dir=Path(matcher_run_dir) if matcher_run_dir else latest_socofing_artifacts()
        self.matcher_run_id=matcher_run_id or (self.matcher_run_dir.name if self.matcher_run_dir else None)
        if not self.matcher_run_id: raise FingerprintSimulationError("Saved SOCOFing matcher run required.")
        self.report=report if report is not None else load_socofing_metrics(self.matcher_run_dir)
        self.bundle=bundle if bundle is not None else load_socofing_bundle(self.matcher_run_dir)
        if not isinstance(self.report,dict) or not isinstance(self.bundle,dict): raise FingerprintSimulationError("Saved SOCOFing metrics and models required.")
        if self.bundle.get("dataset_source")!="SOCOFing" or self.bundle.get("feature_version")!="hog_lbp_quality_pair_v1":
            raise FingerprintSimulationError("Only the supported saved SOCOFing pairwise bundle is accepted.")
        if not {"SVM","Random Forest"}.issubset(self.bundle.get("models",{})):
            raise FingerprintSimulationError("Both saved SVM and Random Forest models are required.")
        self.partitions=_splits(self.report)
        model_file=self.matcher_run_dir/"models.joblib" if self.matcher_run_dir else None
        self.matcher_model_sha256=matcher_model_sha256 or (_sha256(model_file) if model_file and model_file.is_file() else None)
        self.manifest_path=Path(manifest_path) if manifest_path else MANIFEST_PATH
        self._signature_cache={}; self._gallery_cache=None

    def _users(self): return self.users if self.users is not None else list_users()

    def _read_manifest(self, *, for_use=False):
        if not self.manifest_path.is_file():
            return {"format":MANIFEST_FORMAT,"label":SIMULATION_LABEL,"dataset_source":"SOCOFing",
                    "dataset_root":str(self.index.root.resolve()),"matcher_run_id":self.matcher_run_id,
                    "matcher_model_sha256":self.matcher_model_sha256,
                    "assignment_policy":"explicit Admin assignment; sources restricted to this matcher run's test subjects",
                    "synthetic_variations_are_independent_captures":False,"assignments":{}}
        try: data=json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc: raise FingerprintSimulationError(f"Unreadable assignment manifest: {exc}") from exc
        if not isinstance(data,dict) or data.get("format")!=MANIFEST_FORMAT or data.get("label")!=SIMULATION_LABEL or not isinstance(data.get("assignments"),dict):
            raise FingerprintSimulationError("Unsupported fingerprint simulation manifest.")
        if data.get("matcher_run_id")!=self.matcher_run_id: raise FingerprintSimulationError("Assignments belong to a different matcher split.")
        ids=[str(row.get("source_subject_id")) for row in data["assignments"].values()]
        if len(ids)!=len(set(ids)): raise FingerprintSimulationError("A SOCOFing subject is assigned more than once.")
        for identity,row in data["assignments"].items():
            if not isinstance(row,dict) or row.get("label")!=SIMULATION_LABEL or str(row.get("source_subject_id")) not in self.partitions["test"]:
                raise FingerprintSimulationError("Invalid or non-test subject assignment in manifest.")
        status=data.get("setup_status")
        if status not in (None,"PREPARED","INCOMPLETE","COMPLETE"):
            raise FingerprintSimulationError("Unsupported simulation setup status.")
        if for_use:
            if status in ("PREPARED","INCOMPLETE"):
                raise FingerprintSimulationError(f"Simulation setup is {status}; gallery use is blocked until COMPLETE.")
            if self.manifest_path.resolve()==MANIFEST_PATH.resolve() and status!="COMPLETE":
                raise FingerprintSimulationError("Production simulation manifest must be COMPLETE before identity use.")
        return data

    def assignments(self): return json.loads(json.dumps(self._read_manifest()["assignments"]))
    def unassigned_identities(self): return sorted(set(self._users())-set(self._read_manifest()["assignments"]))

    def _admin_check(self, administrator_id, explicit_confirmation):
        if self._users().get(administrator_id,{}).get("role")!="Admin": raise PermissionError("A registered Admin must assign simulated subjects.")
        if explicit_confirmation is not True: raise PermissionError("Explicit hypothetical-assignment confirmation is required.")

    def _fingerprint_rows(self, subject_id):
        rows=sorted((x for x in self.index.identities.values() if x.subject_id==subject_id),key=lambda x:(x.hand,x.finger,x.identity_key))
        if len(rows)!=10: raise FingerprintSimulationError(f"Subject {subject_id} must contain ten distinct original fingers.")
        out=[]
        for x in rows:
            path=x.real.path.resolve()
            if not path.is_relative_to(self.index.root.resolve()) or not path.is_file(): raise FingerprintSimulationError("Template path missing or outside SOCOFing.")
            out.append({"fingerprint_id":x.identity_key,"identity_key":x.identity_key,"subject_id":x.subject_id,
                        "hand":x.hand,"finger":x.finger,"relative_path":x.real.path.relative_to(self.index.root).as_posix(),"sha256":_sha256(path)})
        return out

    def assign(self, identity_id, source_subject_id, *, administrator_id, explicit_confirmation):
        self._admin_check(administrator_id,explicit_confirmation)
        if identity_id not in self._users(): raise FingerprintSimulationError("IdentityGuard identity is not registered.")
        try: source_subject_id=str(int(source_subject_id))
        except (TypeError,ValueError) as exc: raise FingerprintSimulationError("SOCOFing subject ID must be numeric.") from exc
        if source_subject_id not in self.index.subjects: raise FingerprintSimulationError("SOCOFing subject is missing.")
        if source_subject_id not in self.partitions["test"]: raise FingerprintSimulationError("Only held-out test subjects can be assigned.")
        data=self._read_manifest(); assigned=data["assignments"]
        if identity_id in assigned: raise FingerprintSimulationError("Existing assignment is immutable; remapping refused.")
        if any(str(row.get("source_subject_id"))==source_subject_id for row in assigned.values()): raise FingerprintSimulationError("SOCOFing subject is already assigned.")
        row={"label":SIMULATION_LABEL,"identityguard_identity_id":identity_id,"source_subject_id":source_subject_id,
             "assigned_by_admin":administrator_id,"assigned_at_utc":datetime.now(timezone.utc).isoformat(),
             "fingerprints":self._fingerprint_rows(source_subject_id)}
        assigned[identity_id]=row; self._write_manifest(data); self._gallery_cache=None
        return json.loads(json.dumps(row))

    def assign_initial_registered(self, *, administrator_id, explicit_confirmation):
        self._admin_check(administrator_id,explicit_confirmation)
        assigned=self.assignments(); available=sorted(self.partitions["test"]-{str(x["source_subject_id"]) for x in assigned.values()},key=int)
        identities=self.unassigned_identities()
        if len(available)<len(identities): raise FingerprintSimulationError("Not enough unassigned test subjects remain.")
        result={}
        for identity,subject in zip(identities,available):
            self.assign(identity,subject,administrator_id=administrator_id,explicit_confirmation=True); result[identity]=subject
        return result

    def assign_next_registered_identity(self, identity_id, *, administrator_id,
                                        explicit_confirmation):
        """Persist the next unique held-out subject for a newly registered identity.

        This is an academic dataset assignment, not a claim about the person's
        physical finger. Existing assignments are immutable and returned as-is.
        """
        self._admin_check(administrator_id, explicit_confirmation)
        if identity_id not in self._users():
            raise FingerprintSimulationError("IdentityGuard identity is not registered.")
        assigned = self.assignments()
        if identity_id in assigned:
            return assigned[identity_id]
        used_subjects = {str(row.get("source_subject_id")) for row in assigned.values()}
        available = sorted(self.partitions["test"] - used_subjects, key=int)
        if not available:
            raise FingerprintSimulationError("No unassigned held-out SOCOFing subjects remain.")
        return self.assign(
            identity_id, available[0], administrator_id=administrator_id,
            explicit_confirmation=True,
        )

    def _write_manifest(self,data):
        self.manifest_path.parent.mkdir(parents=True,exist_ok=True); temp=None
        try:
            with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=self.manifest_path.parent,prefix=self.manifest_path.name+".",suffix=".tmp",delete=False) as f:
                temp=Path(f.name); f.write(json.dumps(data,ensure_ascii=False,indent=2)); f.flush(); os.fsync(f.fileno())
            os.replace(temp,self.manifest_path)
        finally:
            if temp and temp.exists(): temp.unlink()

    def _validate_assignment_rows(self, assignments):
        if not isinstance(assignments,dict) or set(assignments)!=set(self._users()):
            raise FingerprintSimulationError("Every registered identity needs exactly one explicit simulated assignment.")
        seen=set(); result={}
        for identity,row in assignments.items():
            if not isinstance(row,dict) or row.get("label")!=SIMULATION_LABEL or row.get("identityguard_identity_id")!=identity:
                raise FingerprintSimulationError("Invalid hypothetical assignment identity or provenance.")
            subject=str(row.get("source_subject_id"))
            if subject not in self.partitions["test"] or subject not in self.index.subjects or subject in seen:
                raise FingerprintSimulationError("Assignment subject is missing, duplicated, or outside the test partition.")
            seen.add(subject); sources=row.get("fingerprints")
            if not isinstance(sources,list) or len(sources)!=10 or len({x.get("identity_key") for x in sources if isinstance(x,dict)})!=10:
                raise FingerprintSimulationError("Each source subject must contain ten distinct original fingers.")
            hand_fingers=set()
            for source in sources:
                if not isinstance(source,dict): raise FingerprintSimulationError("Malformed fingerprint provenance.")
                key=source.get("identity_key"); item=self.index.identities.get(key)
                if item is None or item.subject_id!=subject: raise FingerprintSimulationError("Fingerprint key conflicts with assigned subject.")
                path=(self.index.root/Path(source.get("relative_path",""))).resolve()
                if path!=item.real.path.resolve() or not path.is_relative_to(self.index.root.resolve()) or not path.is_file():
                    raise FingerprintSimulationError("Fingerprint path does not match the indexed Real source.")
                if source.get("fingerprint_id")!=key or source.get("subject_id")!=subject or source.get("hand")!=item.hand or source.get("finger")!=item.finger:
                    raise FingerprintSimulationError("Fingerprint hand/finger provenance mismatch.")
                if _sha256(path)!=source.get("sha256"): raise FingerprintSimulationError("Fingerprint source hash changed.")
                hand_fingers.add((item.hand,item.finger))
            if len(hand_fingers)!=10: raise FingerprintSimulationError("Gallery must preserve ten separate hand/finger identities.")
            result[identity]=row
        return result

    def _build_gallery_from_assignments(self, assignments):
        assignments=self._validate_assignment_rows(assignments); gallery={}
        for identity,row in sorted(assignments.items()):
            templates=[]
            for source in row["fingerprints"]:
                item=self.index.identities[source["identity_key"]]
                templates.append(GalleryTemplate(item.identity_key,item.subject_id,item.hand,item.finger,item.real.path,source["sha256"]))
            gallery[identity]=templates
        return gallery

    def build_gallery(self):
        data=self._read_manifest(for_use=True)
        if self._gallery_cache is not None: return self._gallery_cache
        self._gallery_cache=self._build_gallery_from_assignments(data["assignments"])
        return self._gallery_cache

    def _signature_for(self,source):
        path=Path(source).resolve()
        if path not in self._signature_cache: self._signature_cache[path]=fingerprint_signature(path)
        return self._signature_cache[path]

    def _scores_for_gallery(self, query, gallery, algorithm):
        if algorithm not in self.bundle.get("models",{}): raise FingerprintSimulationError(f"Saved {algorithm} matcher unavailable.")
        pairs=[]; owners=[]
        for identity,templates in sorted(gallery.items()):
            for template in templates:
                pairs.append(pairwise_features(query,self._signature_for(template.path)))
                owners.append((identity,template.identity_key))
        raw_scores=matching_scores(self.bundle,np.stack(pairs),algorithm)
        scores={}; keys={}
        for (identity,key),value in zip(owners,raw_scores):
            score=float(value)
            if not np.isfinite(score): raise FingerprintSimulationError("Matcher returned a non-finite score.")
            if score>scores.get(identity,-float("inf")): scores[identity],keys[identity]=score,key
        return scores,keys

    def _check_calibration(self, calibration, algorithm, gallery_size=None):
        if not isinstance(calibration,dict) or calibration.get("format")!=CALIBRATION_FORMAT or calibration.get("partition")!="validation":
            raise FingerprintSimulationError("A validation-calibrated gallery threshold is required.")
        if calibration.get("algorithm")!=algorithm or calibration.get("matcher_run_id")!=self.matcher_run_id:
            raise FingerprintSimulationError("Calibration does not match this algorithm and saved model.")
        expected_size=len(self.assignments()) if gallery_size is None else int(gallery_size)
        if calibration.get("gallery_size")!=expected_size:
            raise FingerprintSimulationError("Gallery size changed; recalibrate on validation subjects.")
        threshold=float(calibration.get("threshold"))
        if not np.isfinite(threshold): raise FingerprintSimulationError("Gallery threshold is not finite.")
        return threshold

    def identify_signature(self, query_signature, *, algorithm, calibration, claimed_identity=None):
        """Return identity/gallery results only; this method cannot issue a session."""
        threshold=self._check_calibration(calibration,algorithm); gallery=self.build_gallery()
        scores,keys=self._scores_for_gallery(query_signature,gallery,algorithm)
        predicted,best=sorted(scores.items(),key=lambda x:(-x[1],x[0]))[0]
        if best<threshold: status,accepted,result_identity="UNKNOWN_REJECTED",False,None
        elif claimed_identity is not None and claimed_identity not in gallery: status,accepted,result_identity="UNKNOWN_IDENTITY_REJECTED",False,predicted
        elif claimed_identity is not None and claimed_identity!=predicted: status,accepted,result_identity="IDENTITY_MISMATCH",False,predicted
        else: status,accepted,result_identity=("CLAIM_VERIFIED",True,predicted) if claimed_identity else ("IDENTITY_RECOGNIZED",True,predicted)
        score=scores.get(claimed_identity,best) if claimed_identity else best
        key=keys.get(claimed_identity,keys[predicted]) if claimed_identity else keys[predicted]
        return {"mode":"SOCOFing simulated identity gallery","assignment_label":SIMULATION_LABEL,
                "claimed_identity":claimed_identity,"predicted_identity":result_identity,
                "score":round(float(score),8),"score_interpretation":_score_name(algorithm),
                "threshold":threshold,"threshold_source":"validation gallery trials only","algorithm":algorithm,
                "matched_fingerprint_id":key,"accepted":bool(accepted),"status":status,
                "identity_mismatch":status=="IDENTITY_MISMATCH","session_issued":False}

    def identify_image(self, image_source, *, algorithm, calibration, claimed_identity=None):
        return self.identify_signature(fingerprint_signature(image_source),algorithm=algorithm,
                                       calibration=calibration,claimed_identity=claimed_identity)

    def _gallery_for_subjects(self, subjects):
        gallery={}
        for subject in subjects:
            rows=sorted((x for x in self.index.identities.values() if x.subject_id==subject),key=lambda x:(x.hand,x.finger,x.identity_key))
            if len(rows)!=10: raise FingerprintSimulationError(f"Subject {subject} lacks ten distinct templates.")
            gallery[subject]=[GalleryTemplate(x.identity_key,subject,x.hand,x.finger,x.real.path,"") for x in rows]
        return gallery

    def _one_query_per_finger(self, subject):
        rows=sorted((x for x in self.index.identities.values() if x.subject_id==subject),key=lambda x:(x.hand,x.finger,x.identity_key))
        result=[]
        for row in rows:
            if not row.altered: raise FingerprintSimulationError(f"No altered query for {row.identity_key}.")
            q=sorted(row.altered,key=lambda x:({"Easy":0,"Medium":1,"Hard":2}.get(x.severity,9),x.operation or "",str(x.path)))[0]
            result.append((row,q.path))
        return result

    def calibrate_gallery_threshold(self, algorithm, *, progress_callback: Callable[[str,int,int],None] | None = None):
        self._read_manifest(for_use=True)
        return self._calibrate_core(algorithm,len(self.assignments()),progress_callback)

    def calibrate_staged_gallery_threshold(self, assignments, algorithm, *, progress_callback=None):
        """Validation-only academic calibration from explicitly validated in-memory assignments."""
        rows=self._validate_assignment_rows(assignments)
        return self._calibrate_core(algorithm,len(rows),progress_callback)

    def _calibrate_core(self,algorithm,size,progress_callback=None):
        score_name=_score_name(algorithm)
        if size<2: raise FingerprintSimulationError("At least two assignments are needed for gallery calibration.")
        subjects=sorted(self.partitions["validation"],key=int); usable=len(subjects)//size*size; subjects=subjects[:usable]
        if len(subjects)<size: raise FingerprintSimulationError("Too few validation subjects for a complete gallery.")
        labels=[]; values=[]; tops=[]; query_count=0; total=len(subjects)*10
        _emit_progress(progress_callback,"validation",0,total)
        for start in range(0,len(subjects),size):
            cohort=subjects[start:start+size]; gallery=self._gallery_for_subjects(cohort)
            for subject in cohort:
                for _,path in self._one_query_per_finger(subject):
                    scores,_=self._scores_for_gallery(self._signature_for(path),gallery,algorithm)
                    top=sorted(scores.items(),key=lambda x:(-x[1],x[0]))[0][0]
                    for claim,score in sorted(scores.items()): labels.append(int(claim==subject)); values.append(score); tops.append(claim==top)
                    query_count+=1; _emit_progress(progress_callback,"validation",query_count,total)
        y=np.asarray(labels,dtype=np.int32); raw=np.asarray(values,dtype=np.float64); top=np.asarray(tops,dtype=bool)
        threshold,objective=_threshold(y,raw,top)
        return {"format":CALIBRATION_FORMAT,"partition":"validation","algorithm":algorithm,
          "gallery_size":size,"matcher_run_id":self.matcher_run_id,"threshold":float(threshold),
          "objective":round(float(objective),6),"validation_subject_count":len(subjects),
          "validation_query_count":query_count,"validation_claim_count":len(y),
          "validation_metrics":_claim_metrics(y,top&(raw>=threshold)),"score_interpretation":score_name,
          "selection_protocol":"One deterministic Altered query per subject+hand+finger; ten Real templates per source subject; fixed-size validation galleries; test subjects excluded."}

    def evaluate_test_gallery(self, calibration, *, progress_callback: Callable[[str,int,int],None] | None = None):
        data=self._read_manifest(for_use=True)
        return self._evaluate_core(calibration,data["assignments"],self.build_gallery(),progress_callback)

    def evaluate_staged_test_gallery(self, calibration, assignments, *, progress_callback=None):
        """Held-out academic metrics only; this path never verifies a live identity or issues a session."""
        rows=self._validate_assignment_rows(assignments)
        return self._evaluate_core(calibration,rows,self._build_gallery_from_assignments(rows),progress_callback)

    def _evaluate_core(self,calibration,assignments,gallery,progress_callback=None):
        algorithm=calibration.get("algorithm") if isinstance(calibration,dict) else None
        threshold=self._check_calibration(calibration,algorithm,gallery_size=len(assignments))
        assigned={str(row["source_subject_id"]):identity for identity,row in assignments.items()}
        if not set(assigned)<=self.partitions["test"]: raise FingerprintSimulationError("Gallery assignment overlaps train or validation.")
        subjects=sorted(self.partitions["test"],key=int); ids=sorted(gallery); labels=[*ids,"UNKNOWN"]
        actuals=[]; predictions=[]; cy=[]; cp=[]; total=len(subjects)*10; completed=0
        _emit_progress(progress_callback,"test",0,total)
        for subject in subjects:
            actual=assigned.get(subject,"UNKNOWN")
            for _,path in self._one_query_per_finger(subject):
                scores,_=self._scores_for_gallery(self._signature_for(path),gallery,algorithm)
                top=sorted(scores.items(),key=lambda x:(-x[1],x[0]))[0][0]
                predicted=top if scores[top]>=threshold else "UNKNOWN"
                actuals.append(actual); predictions.append(predicted)
                for claim in ids: cy.append(int(actual==claim)); cp.append(int(predicted==claim))
                completed+=1; _emit_progress(progress_callback,"test",completed,total)
        matrix=confusion_matrix(actuals,predictions,labels=labels)
        identities={"accuracy":round(float(accuracy_score(actuals,predictions)),4),
          "macro_precision":round(float(precision_score(actuals,predictions,labels=labels,average="macro",zero_division=0)),4),
          "macro_recall":round(float(recall_score(actuals,predictions,labels=labels,average="macro",zero_division=0)),4),
          "macro_f1":round(float(f1_score(actuals,predictions,labels=labels,average="macro",zero_division=0)),4),
          "labels":labels,"confusion_matrix":matrix.astype(int).tolist(),"queries":len(actuals),
          "queries_per_mapped_identity":dict(Counter(x for x in actuals if x!="UNKNOWN")),
          "unknown_queries":sum(x=="UNKNOWN" for x in actuals)}
        return {"dataset_source":"SOCOFing","evaluation_label":SIMULATION_LABEL,"algorithm":algorithm,
          "matcher_run_id":self.matcher_run_id,"gallery_threshold":threshold,"threshold_partition":"validation",
          "test_partition":"test","test_subject_count":len(subjects),"mapped_test_subjects":assigned,
          "unknown_test_subjects":len(set(subjects)-set(assigned)),
          "gallery_templates_per_identity":{identity:len(rows) for identity,rows in gallery.items()},
          "query_protocol":"One deterministic Altered file per exact source subject+hand+finger; Real originals form gallery; all source subjects and derivatives stay in test.",
          "identity_recognition":identities,
          "claimed_identity_verification":_claim_metrics(np.asarray(cy,dtype=np.int32),np.asarray(cp,dtype=np.int32)),
          "score_interpretation":_score_name(algorithm),
          "caution":"Hypothetical SOCOFing-to-IdentityGuard labels only. Altered files are synthetic derivatives, not independent captures. Not genuine team fingerprints, live sensor tests, or production security metrics."}


def save_simulation_report(report, *, parent=None):
    """Write a new versioned evaluation report without touching fingerprint artifacts."""
    parent=Path(parent) if parent is not None else ARTIFACTS/"fingerprint_simulation"/"evaluations"
    parent.mkdir(parents=True,exist_ok=True); stamp=datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
    target=parent/stamp; i=1
    while target.exists(): target=parent/f"{stamp}_{i:02d}"; i+=1
    target.mkdir(); (target/"metrics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    return target

PRODUCTION_SIMULATED_MAPPING={"person_a_01":"3","person_e_01":"7","person_d_02":"11"}


def initial_mapping_for_registered_users(users, heldout_subjects):
    """Preserve the original three subject assignments; add future users deterministically.

    This is only the initial setup path (before any assignment manifest exists).
    Subsequent registrations use assign_next_registered_identity without remapping.
    """
    registered = set(users)
    subjects = {str(subject) for subject in heldout_subjects}
    result = {
        identity: subject
        for identity, subject in PRODUCTION_SIMULATED_MAPPING.items()
        if identity in registered
    }
    unavailable = set(result.values()) - subjects
    if unavailable:
        raise FingerprintSimulationError(
            f"Required original simulated subjects are missing from the held-out split: {sorted(unavailable, key=int)}."
        )
    free = sorted(subjects - set(result.values()), key=int)
    future = sorted(registered - set(result))
    if len(free) < len(future):
        raise FingerprintSimulationError(
            "Not enough unused held-out SOCOFing subjects to assign every registered identity."
        )
    result.update(zip(future, free))
    return result


class FingerprintSimulationProgressLogger:
    """Console progress and append-only private JSONL stage log; no biometric samples are logged."""
    def __init__(self,log_path=None,*,project_root=None):
        self.project_root=Path(project_root or DATA.parent).resolve()
        if log_path is None:
            folder=self.project_root/"artifacts"/"fingerprint_simulation"/"logs"
            path=folder/("run_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".jsonl")
        else: path=Path(log_path).resolve()
        if not path.is_relative_to(self.project_root): raise FingerprintSimulationError("Log path must stay inside the development copy.")
        path.parent.mkdir(parents=True,exist_ok=True); self.log_path=path
        self.started=time.monotonic(); self._last_stage=None; self._handle=path.open("x",encoding="utf-8")
        self.event("run_started",stage="preflight")
    def event(self,name,**fields):
        record={"utc":datetime.now(timezone.utc).isoformat(),"event":name,
                "elapsed_seconds":round(time.monotonic()-self.started,3),**fields}
        self._handle.write(json.dumps(record,ensure_ascii=False)+"\n"); self._handle.flush()
        return record
    def progress(self,stage,processed,total,**fields):
        processed=int(processed); total=int(total)
        if processed<0 or total<0 or processed>total: raise ValueError("Invalid progress counters.")
        step=max(1,(total+99)//100)
        if self._last_stage!=stage or processed==0 or processed==total or processed%step==0:
            self._last_stage=stage; elapsed=time.monotonic()-self.started
            self.event("progress",stage=stage,processed=processed,total=total,**fields)
            print(f"[fingerprint-simulation] {stage}: {processed}/{total}; {elapsed:.1f}s elapsed",flush=True)
    def __call__(self,stage,processed,total): self.progress(stage,processed,total)
    def finish(self,status,**fields):
        if not self._handle.closed: self.event("run_finished",status=status,**fields); self._handle.close()


def snapshot_tree_sha256(base,*,logger,stage,exclude=()):
    base=Path(base).resolve(); excluded=[Path(x).resolve() for x in exclude]
    if not base.is_dir(): raise FingerprintSimulationError(f"Integrity tree missing: {base}")
    paths=[]
    for path in base.rglob("*"):
        if path.is_file():
            resolved=path.resolve()
            if not any(resolved==item or item in resolved.parents for item in excluded): paths.append(path)
    paths.sort(key=lambda path:str(path).casefold()); total=len(paths)
    logger.event("hash_stage_started",stage=stage,total_files=total); logger.progress(stage,0,total)
    hashes={}
    for number,path in enumerate(paths,1):
        hashes[path.relative_to(base).as_posix()]=(path.stat().st_size,_sha256(path))
        logger.progress(stage,number,total)
    logger.event("hash_stage_finished",stage=stage,processed=total,total=total)
    return hashes


def _atomic_json(path,payload,*,create_only=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temporary=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path.parent,prefix=path.name+".",suffix=".tmp",delete=False) as out:
            temporary=Path(out.name); json.dump(payload,out,ensure_ascii=False,indent=2); out.flush(); os.fsync(out.fileno())
        if create_only:
            if path.exists(): raise FileExistsError(f"Refusing to overwrite {path}")
            os.link(temporary,path); temporary.unlink()
        else:
            if not path.is_file(): raise FileNotFoundError(f"Refusing to replace missing file {path}")
            os.replace(temporary,path)
    finally:
        if temporary and temporary.exists(): temporary.unlink()


def run_initial_guarded_fingerprint_evaluation(registry,*,administrator_id,explicit_confirmation,
                                               expected_mapping=None,project_root=None,log_path=None,report_parent=None):
    """Initial academic-only evaluation; staged data never enters live recognition or authorization."""
    root=Path(project_root or DATA.parent).resolve(); manifest_path=Path(registry.manifest_path).resolve()
    dataset=Path(registry.index.root).resolve()
    parent=Path(report_parent or root/"artifacts"/"fingerprint_simulation"/"evaluations").resolve()
    if any(not p.is_relative_to(root) for p in (manifest_path,dataset,parent)):
        raise FingerprintSimulationError("Manifest, dataset, and report paths must remain inside the development project.")
    if manifest_path!= (root/"data"/"fingerprint_simulation_assignments.json").resolve():
        raise FingerprintSimulationError("Initial assignment manifest must use the development data path.")
    if manifest_path.exists(): raise FingerprintSimulationError("Initial setup refuses to overwrite an existing manifest.")
    if not manifest_path.parent.is_dir() or not (root/"artifacts").is_dir() or not dataset.is_dir():
        raise FingerprintSimulationError("Required development data, artifacts, or SOCOFing path is missing.")
    model_dir=(Path(registry.matcher_run_dir).resolve()
               if registry.matcher_run_dir is not None else None)
    fixture_mode=expected_mapping is not None and root!=Path.cwd().resolve()
    if not fixture_mode and (model_dir is None or not model_dir.is_relative_to(root)
                             or not (model_dir/"models.joblib").is_file()):
        raise FingerprintSimulationError("Saved matcher model path is invalid.")
    registry._admin_check(administrator_id,explicit_confirmation)
    users=registry._users()
    mapping=(initial_mapping_for_registered_users(users, registry.partitions["test"])
             if expected_mapping is None else {str(k):str(v) for k,v in expected_mapping.items()})
    if set(mapping)!=set(users) or len(set(mapping.values()))!=len(mapping):
        raise FingerprintSimulationError("Every registered identity needs an explicit unique source subject mapping.")
    if any(str(subject) not in registry.partitions["test"] for subject in mapping.values()):
        raise FingerprintSimulationError("Every simulated source subject must be in the saved held-out test partition.")
    if not parent.exists():
        ancestor=parent
        while not ancestor.exists(): ancestor=ancestor.parent
        if not ancestor.is_dir(): raise FingerprintSimulationError("Evaluation output parent is invalid.")
    logger=FingerprintSimulationProgressLogger(log_path,project_root=root)
    report_dir=None; report_file=None; manifest_written=False; manifest={}
    results={"format":"identityguard-socofing-simulation-evaluation-v1","label":SIMULATION_LABEL,
             "setup_status":"PREPARED","simulation_only":True,"matcher_run_id":registry.matcher_run_id,
             "assignments":{},"algorithms":{}}
    try:
        if not {"SVM","Random Forest"}.issubset(registry.bundle.get("models",{})):
            raise FingerprintSimulationError("Both saved SVM and Random Forest models are required.")
        if not {"SVM","Random Forest"}.issubset(registry.bundle.get("thresholds",{})):
            raise FingerprintSimulationError("Saved SVM and Random Forest thresholds are required.")
        test_ids=set(registry.index.subjects)
        if any(str(v) not in test_ids for v in mapping.values()): raise FingerprintSimulationError("Mapped source subject is absent from SOCOFing.")
        stamp=datetime.now(timezone.utc).isoformat()
        manifest={"format":MANIFEST_FORMAT,"label":SIMULATION_LABEL,"dataset_source":"SOCOFing",
          "dataset_root":str(dataset),"matcher_run_id":registry.matcher_run_id,"matcher_model_sha256":registry.matcher_model_sha256,
          "assignment_policy":"Explicit Admin assignment; production IDs use the approved fixed mapping; new IDs require an explicit unused test subject.",
          "synthetic_variations_are_independent_captures":False,"setup_status":"PREPARED","assignments":{}}
        for identity,subject in mapping.items():
            manifest["assignments"][identity]={"label":SIMULATION_LABEL,"identityguard_identity_id":identity,
              "source_subject_id":str(subject),"assigned_by_admin":administrator_id,"assigned_at_utc":stamp,
              "fingerprints":registry._fingerprint_rows(str(subject))}
        manifest["assignments"]=registry._validate_assignment_rows(manifest["assignments"])
        results["assignments"]={k:{"source_subject_id":v["source_subject_id"],"fingerprint_count":len(v["fingerprints"])}
                                for k,v in manifest["assignments"].items()}
        logger.event("preflight_passed",mapping=mapping,matcher_run_id=registry.matcher_run_id)
        before={}
        for label,tree in (("data",manifest_path.parent),("artifacts",root/"artifacts"),("SOCOFing",dataset)):
            before[label]=snapshot_tree_sha256(tree,logger=logger,stage=f"sha256_before:{label}",exclude=(logger.log_path,))
        for algorithm in ("SVM","Random Forest"):
            callback=lambda stage,done,total,a=algorithm: logger.progress(f"{a}:{stage}",done,total)
            logger.event("validation_started",algorithm=algorithm)
            calibration=registry.calibrate_staged_gallery_threshold(manifest["assignments"],algorithm,progress_callback=callback)
            if calibration.get("partition")!="validation" or calibration.get("validation_query_count",0)<=0:
                raise FingerprintSimulationError(f"{algorithm} validation calibration incomplete.")
            evaluation=registry.evaluate_staged_test_gallery(calibration,manifest["assignments"],progress_callback=callback)
            if evaluation.get("test_partition")!="test" or evaluation.get("identity_recognition",{}).get("queries",0)<=0:
                raise FingerprintSimulationError(f"{algorithm} held-out test evaluation incomplete.")
            results["algorithms"][algorithm]={"calibration":calibration,"evaluation":evaluation}
            logger.event("algorithm_finished",algorithm=algorithm,validation_queries=calibration["validation_query_count"],
                         test_queries=evaluation["identity_recognition"]["queries"])
        report_dir=Path(save_simulation_report(results,parent=parent)).resolve(); report_file=report_dir/"metrics.json"
        if not report_file.is_file(): raise FingerprintSimulationError("Prepared evaluation report missing.")
        manifest["evaluation_report_path"]=report_dir.relative_to(root).as_posix()
        _atomic_json(manifest_path,manifest,create_only=True); manifest_written=True
        after={}
        for label,tree in (("data",manifest_path.parent),("artifacts",root/"artifacts"),("SOCOFing",dataset)):
            excluded=[logger.log_path]
            if label=="data": excluded.append(manifest_path)
            if label=="artifacts": excluded.append(report_dir)
            after[label]=snapshot_tree_sha256(tree,logger=logger,stage=f"sha256_after:{label}",exclude=excluded)
        if before!=after: raise FingerprintSimulationError("Before/after SHA-256 integrity comparison failed.")
        logger.event("integrity_verified",trees=list(before))
        results["setup_status"]="COMPLETE"; _atomic_json(report_file,results)
        manifest["setup_status"]="COMPLETE"; _atomic_json(manifest_path,manifest)
        logger.finish("COMPLETE",manifest_path=manifest_path.relative_to(root).as_posix(),
                      report_path=report_dir.relative_to(root).as_posix())
        return {"results":results,"manifest_path":manifest_path,"report_dir":report_dir,"log_path":logger.log_path}
    except Exception as exc:
        results["setup_status"]="INCOMPLETE"
        if report_file is not None and report_file.is_file():
            try: _atomic_json(report_file,results)
            except Exception: pass
        if manifest_written and manifest_path.is_file():
            try:
                saved=json.loads(manifest_path.read_text(encoding="utf-8"))
                saved["setup_status"]="INCOMPLETE"; _atomic_json(manifest_path,saved)
            except Exception: pass
        try: logger.finish("FAILED",error_type=type(exc).__name__,error_message=str(exc))
        except Exception: pass
        raise

