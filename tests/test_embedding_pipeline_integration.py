"""Experimental embedding code must stay outside the submission pipeline."""
from biometric.pipeline import BiometricCommandPipeline


def test_embedding_candidate_builder_is_not_exposed_by_submission_pipeline():
    assert not hasattr(BiometricCommandPipeline, "build_embedding_template_candidate_admin")
