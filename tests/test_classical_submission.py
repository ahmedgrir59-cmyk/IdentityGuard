"""Guard the submitted recognition path to the required handcrafted ML stack."""
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from biometric.trainer import build_classifier


ROOT = Path(__file__).resolve().parents[1]


def test_submission_runtime_does_not_import_deep_biometric_dependencies():
    submission_files = (
        ROOT / "app.py",
        ROOT / "biometric" / "features.py",
        ROOT / "biometric" / "trainer.py",
        ROOT / "biometric" / "verify.py",
        ROOT / "biometric" / "pipeline.py",
        ROOT / "requirements.txt",
    )
    forbidden_imports = ("import torch", "from torch", "torchaudio", "speechbrain",
                         "SFaceEncoder", "EcapaSpeakerEncoder")
    for path in submission_files:
        source = path.read_text(encoding="utf-8").lower()
        assert not any(term.lower() in source for term in forbidden_imports), path


def test_face_voice_and_fusion_keep_both_required_classical_models():
    for modality in ("face", "voice", "fusion"):
        svm = build_classifier("SVM", modality, n_train=8, n_features=30)
        forest = build_classifier("Random Forest", modality, n_train=8, n_features=30)
        assert any(isinstance(step, SVC) for step in svm.named_steps.values())
        assert any(isinstance(step, RandomForestClassifier)
                   for step in forest.named_steps.values())

