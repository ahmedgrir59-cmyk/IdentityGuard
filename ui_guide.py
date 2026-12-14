"""Presentation content for the GUIDE tab."""

import streamlit as st

def render_guide() -> None:
    st.subheader("How the project works — presentation cheat sheet")
    st.markdown("""
    **What is biometric verification?** The user CLAIMS to be a particular registered person;
    the model tests that claim. This is different from simply identifying the closest class.

    **Face:** OpenCV Haar detects one face; HOG captures edge/orientation structure,
    while LBP measures local texture. The features are concatenated.

    **Voice:** 13 MFCC coefficients describe spectral shape/timbre, ZCR measures sign changes,
    and RMS quantifies signal energy. Mean and standard deviation aggregate variable-length recordings.

    **Traditional models:** SVM (RBF) and Random Forest are each trained for Face, Voice and Fusion.
    The fingerprint image bonus also uses SVM and Random Forest when enough data exists.

    **Early fusion:** FACE descriptors are standardized and compressed by PCA on training samples;
    VOICE features are standardized, then the vectors are concatenated with equal-block weighting
    and classified using traditional ML. PCA is unsupervised dimensionality reduction, not deep learning.

    **Hierarchy:** first validate face; if passed, validate voice; if passed, validate early fusion;
    optionally validate fingerprint; otherwise reject immediately.

    **Verification evaluation:** create genuine and impostor CLAIM trials on a held-out test set.
    A model accepts a claim when the probability for that claimed person exceeds a validation-set threshold.
    Report confusion matrices, accuracy, precision, recall, F1, FAR and FRR.

    **Real-time bonus:** Streamlit's `st.camera_input` and `st.audio_input` capture snapshots/clips
    from the browser on demand. This is live CAPTURE, not continuous video tracking.

    **Speech-command bonus:** after FULL hierarchical authentication, MFCC-based isolated-word
    SVM recognizes one of three command phrases. A role table governs simulated actions.

    **Fingerprint bonus:** requires separate physical fingerprint image samples, not ordinary face photos.
    Without a scanner, externally captured fingerprint images can be uploaded for the demo.
    No fabricated fingerprint samples or unearned performance statistics.
    """)
    st.warning("Important limitations: no challenge-response/liveness checking, no replay protection, "
               "no encrypted storage, no calibrated real-world security performance, and no permission-secured enrollment.")
    st.caption("Detailed Arabic instructions and evaluation explanations: open QUICK_START_AR.md and REPORT_AR.md.")

