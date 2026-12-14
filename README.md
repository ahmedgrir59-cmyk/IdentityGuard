# IdentityGuard — Multimodal Biometric Verification

An academic Python and Streamlit prototype exploring classical machine learning for biometric identity verification. The application combines face and voice features, early feature fusion, hierarchical verification, and optional fingerprint-image experiments and isolated-word command workflows.

> Public source review edition. Original team biometrics, trained bundles, private reports, audit records and owner-specific training scripts are not included. Historical participant identifiers and record references are replaced with placeholders. Historical owner-approved workflows cannot be reproduced from this snapshot; they must remain unavailable without the original approved evidence. This is not a security-grade authentication system.

## Architecture

| Component | Method |
| --- | --- |
| Face | Haar detection, HOG and LBP |
| Voice | MFCC, ZCR and RMS |
| Models | RBF-SVM and Random Forest |
| Fusion | Training-only preprocessing and PCA, followed by feature concatenation |
| Verification | Claimed-identity scoring and hierarchical decisions |
| Fingerprint | Image-based research and clearly labeled dataset simulation |
| Commands | Isolated-word classification and experimental role-gated workflows |

## Run on Windows

Python 3.11 recommended. In CMD, from the project directory:

```cmd
call Setup.cmd
call Check.cmd
call Start.cmd
```

The launcher explicitly selects the local classroom interface (`IDENTITYGUARD_LOCAL_DEMO=1`), binds to localhost, and picks an available port. The public edition starts without enrolled people or trained models. Do not use it to protect real resources. For a local experiment, use your own consented data and the general enrollment/training workflow; the team-specific historical experiment is intentionally not reproducible here.

## Screenshots

Generate real screenshots from this source using `Capture-Screenshots.cmd` (requires Playwright and Microsoft Edge). Capture uses a separate temporary source-only copy, with no original biometric data or trained models. Only publish screenshots after checking for private information. No performance results are invented or pre-populated.

## Evaluation and limitations

This project demonstrates feature engineering, supervised classification, fusion and verification workflow design. The source contains evaluation code for FAR/FRR and held-out trials; the public package does not include the private evidence necessary to verify any historical accuracy claim. The local classroom mode is not an authentication boundary. It lacks production-grade liveness, anti-replay, encrypted biometric storage and access controls. Fingerprint simulation must not be confused with real hardware verification. Never expose the app publicly or commit biometric records, templates, model artifacts or personal information.

## Technologies

Python · Streamlit · OpenCV · scikit-image · librosa · scikit-learn · NumPy · pandas

<!-- SCREENSHOTS-BEGIN -->
## Interface gallery (clean local run)

![Enroll](docs/screenshots/01-enroll.png)

![Train](docs/screenshots/02-train.png)

![Verify](docs/screenshots/03-verify.png)

![Commands](docs/screenshots/04-commands.png)

![Results](docs/screenshots/05-results.png)

![Guide](docs/screenshots/06-guide.png)

![Fingerprint](docs/screenshots/07-fingerprint.png)

![Live Candidate Lab](docs/screenshots/08-live-candidate-lab.png)
<!-- SCREENSHOTS-END -->
